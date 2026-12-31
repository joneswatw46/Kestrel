"""Product gate for model.lock, model.kir, and execution.kplan."""
from __future__ import annotations

import errno
import fcntl
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from text.official import OFFICIAL, OfficialDirError, refuse_basalt
from text import nano_exl3

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
import layout as layout_id  # noqa: E402
import muse_nvfp4  # noqa: E402
import weights as weights_tool  # noqa: E402

REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REV = "8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07"
KERNEL = "kestrel-basalt/mistral5/bf16-mxfp4"
KERNELS = {
    "experts": "basalt.mistral5.mxfp4",
    "projections": "basalt.mistral5.bf16",
    "gdp": "basalt.mistral5.bf16",
    "output": "basalt.mistral5.bf16",
    "restore": "official.qscale_weight",
}
PLAN_FILES = ("model.lock", "model.kir", "execution.kplan")
HASH_RECEIPT = "hash.receipt"
MANIFEST = Path(__file__).resolve().parents[1] / "tests" / "sm120.sha256"
UNPINNED_ENV = "KESTREL_UNPINNED_WEIGHTS"
_PROCESS_VERIFY_LOCK = threading.Lock()
_PROCESS_VERIFIED: dict[tuple, dict] = {}


class PlanError(OfficialDirError):
    """The intermediate layer is missing or does not match the model directory."""


def encode(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise PlanError("duplicate JSON field")
    return fields


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_identity(path: Path) -> dict[str, int]:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise PlanError(f"not a regular file: {path.name}")
    return dict(dev=info.st_dev, ino=info.st_ino, size=info.st_size,
                mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns)


def log_plan_phase(message: str) -> None:
    print(f"kestrel-plan: {message}", file=sys.stderr)


def timestamps_are_coarse(identities: dict[str, dict[str, int]]) -> bool:
    """Second-or-worse ticks cannot prove a same-size rewrite left identity unchanged."""
    for row in identities.values():
        mtime_ns = int(row["mtime_ns"])
        ctime_ns = int(row["ctime_ns"])
        if mtime_ns % 1_000_000_000 == 0 and ctime_ns % 1_000_000_000 == 0:
            return True
    return False


def reset_process_verify_cache() -> None:
    with _PROCESS_VERIFY_LOCK:
        _PROCESS_VERIFIED.clear()


def _process_verify_key(root: Path, cache: Path | None, pin_official: bool,
                        assistant: Path | None, unpinned: bool = False) -> tuple:
    return (
        str(Path(root).resolve()),
        str(Path(cache).resolve()) if cache else "",
        bool(pin_official),
        str(Path(assistant).resolve()) if assistant else "",
        bool(unpinned),
    )


def collect_named_identities(root: Path, names: tuple[str, ...] | list[str]
                             ) -> dict[str, dict[str, int]]:
    root = Path(root)
    return {name: file_identity(root / name) for name in names}


def try_reuse_process_verify(root: Path, cache: Path | None, pin_official: bool,
                             assistant: Path | None,
                             identities: dict[str, dict[str, int]],
                             unpinned: bool = False) -> dict | None:
    key = _process_verify_key(root, cache, pin_official, assistant, unpinned)
    with _PROCESS_VERIFY_LOCK:
        cached = _PROCESS_VERIFIED.get(key)
        if cached is None:
            return None
        if cached["identities"] != identities:
            _PROCESS_VERIFIED.pop(key, None)
            return None
        # Coarse ticks cannot prove a same-size rewrite left identity unchanged.
        if timestamps_are_coarse(identities):
            return None
        return dict(cached)


def remember_process_verify(root: Path, cache: Path | None, pin_official: bool,
                            assistant: Path | None, plan_dir: Path,
                            identities: dict[str, dict[str, int]],
                            hashes: dict[str, str] | None = None,
                            assistant_hashes: dict[str, str] | None = None,
                            unpinned: bool = False) -> None:
    key = _process_verify_key(root, cache, pin_official, assistant, unpinned)
    with _PROCESS_VERIFY_LOCK:
        _PROCESS_VERIFIED[key] = dict(
            plan_dir=str(plan_dir),
            identities=dict(identities),
            hashes=dict(hashes) if hashes is not None else None,
            assistant_hashes=dict(assistant_hashes) if assistant_hashes is not None else None,
        )


def forget_process_verify(root: Path, cache: Path | None, pin_official: bool,
                          assistant: Path | None, unpinned: bool = False) -> None:
    key = _process_verify_key(root, cache, pin_official, assistant, unpinned)
    with _PROCESS_VERIFY_LOCK:
        _PROCESS_VERIFIED.pop(key, None)


def hash_official_files(root: Path) -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    """Hash the seven official files once and record source identity."""
    root = Path(root)
    identities = {name: file_identity(root / name) for name in OFFICIAL}
    hashes = {name: hash_file(root / name) for name in OFFICIAL}
    after = {name: file_identity(root / name) for name in OFFICIAL}
    if after != identities:
        raise PlanError("source changed during hash")
    return hashes, identities


def _receipt_row_matches(row, identity: dict[str, int]) -> str | None:
    if not isinstance(row, dict):
        return None
    for key, value in identity.items():
        if row.get(key) != value:
            return None
    sha = row.get("sha256")
    if not isinstance(sha, str) or len(sha) != 64:
        return None
    return sha


def read_hash_receipt(plan_dir: Path, root: Path) -> dict | None:
    path = Path(plan_dir) / HASH_RECEIPT
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
    except (OSError, ValueError, PlanError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict) or obj.get("schema") != 1:
        return None
    if obj.get("root") != str(Path(root).resolve()):
        return None
    files = obj.get("files")
    if not isinstance(files, dict) or set(files) != set(OFFICIAL):
        return None
    return files


def official_digests(root: Path, plan_dir: Path | None = None,
                     known_hashes: dict[str, str] | None = None,
                     known_identities: dict[str, dict[str, int]] | None = None
                     ) -> tuple[dict[str, str], bool, dict[str, dict[str, int]]]:
    """Reuse a same-pass digest or a later-load receipt when identity is unchanged."""
    root = Path(root)
    identities = {name: file_identity(root / name) for name in OFFICIAL}
    if (known_hashes is not None and known_identities is not None
            and identities == known_identities and set(known_hashes) == set(OFFICIAL)):
        # Same-pass reuse skips a second hash, but it is not a stored receipt.
        return dict(known_hashes), False, identities
    started = time.perf_counter()
    if plan_dir is not None and not timestamps_are_coarse(identities):
        recorded = read_hash_receipt(Path(plan_dir), root)
        if recorded is not None:
            hashes = {}
            reused = True
            for name in OFFICIAL:
                sha = _receipt_row_matches(recorded.get(name), identities[name])
                if sha is None:
                    reused = False
                    break
                hashes[name] = sha
            if reused:
                log_plan_phase(f"receipt reused {(time.perf_counter() - started) * 1000:.3f} ms")
                return hashes, True, identities
    hashes, hashed_identities = hash_official_files(root)
    log_plan_phase(f"rehashed {(time.perf_counter() - started) * 1000:.3f} ms")
    return hashes, False, hashed_identities


def require_identities(root: Path, identities: dict[str, dict[str, int]]) -> None:
    root = Path(root)
    current = {name: file_identity(root / name) for name in OFFICIAL}
    if current != identities:
        raise PlanError("source changed during hash")


def write_hash_receipt(plan_dir: Path, root: Path, hashes: dict[str, str],
                       identities: dict[str, dict[str, int]]) -> None:
    root = Path(root).resolve()
    require_identities(root, identities)
    files = {}
    for name in OFFICIAL:
        files[name] = dict(identities[name], sha256=hashes[name])
    _publish(Path(plan_dir) / HASH_RECEIPT, encode(dict(schema=1, root=str(root), files=files)))


def store_hash_receipt(plan_dir: Path, root: Path, hashes: dict[str, str],
                       identities: dict[str, dict[str, int]]) -> None:
    """Best-effort receipt write. A verified plan stays valid if the receipt cannot be stored."""
    try:
        write_hash_receipt(plan_dir, root, hashes, identities)
    except OSError as exc:
        try:
            require_identities(root, identities)
        except (OSError, PlanError) as ident_exc:
            raise PlanError("source changed during hash") from ident_exc
        return


def official_hashes() -> dict[str, str]:
    rows = {}
    for line in MANIFEST.read_text().splitlines():
        sha, name = line.split()
        rows[name] = sha
    if set(rows) != set(OFFICIAL):
        raise PlanError("unknown recipe manifest")
    return rows


def unpinned_requested(explicit: bool = False) -> bool:
    if explicit:
        return True
    value = os.environ.get(UNPINNED_ENV, "")
    return bool(value) and value != "0"


def lock_is_unpinned(lock: dict) -> bool:
    return lock.get("unpinned") is True


def hashes_match_official(locked, expected: dict[str, str]) -> bool:
    if not isinstance(locked, dict) or set(locked) != set(expected):
        return False
    return all(locked.get(name) == sha for name, sha in expected.items())


def read_lock_object(plan_dir: Path) -> dict | None:
    path = Path(plan_dir) / "model.lock"
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_bytes(), object_pairs_hook=unique_fields)
    except (OSError, ValueError, PlanError, json.JSONDecodeError):
        return None
    return obj if isinstance(obj, dict) else None


def official_cache_hashes(muse: bool) -> dict[str, str]:
    if muse:
        return dict(muse_nvfp4.MUSE_OFFICIAL_SHA256)
    return official_hashes()


def plan_lock_matches_official(directory: Path, muse: bool, exl3: bool = False) -> bool:
    lock = read_lock_object(directory)
    if lock is None:
        return False
    if exl3:
        # Nano EXL3 has no in-tree official SHA table. A lock that is not marked
        # unpinned is the default pinned EXL3 plan and must not be reused unpinned.
        return lock.get("format") == "exl3" and lock.get("unpinned") is not True
    return hashes_match_official(lock.get("sha256"), official_cache_hashes(muse))


def refuse_unpinned_official_cache(model_dir: str | Path, cache_dir: str | Path | None,
                                  *, muse: bool | None = None) -> None:
    """Unpinned launches must not reuse a cache whose lock still names official hashes."""
    root = Path(model_dir)
    if muse is None:
        muse = muse_nvfp4.looks_like_muse_dir(root)
    exl3 = (not muse) and nano_exl3.looks_like_nano_exl3_dir(root)
    cache = Path(cache_dir) if cache_dir else None
    for directory in (cache, root):
        if directory is None or not directory.is_dir():
            continue
        if plan_lock_matches_official(directory, muse, exl3):
            raise PlanError("refusing --unpinned-weights on an official weights cache")


def require_unpinned_cache_dir(cache_dir: str | Path | None) -> Path:
    if not cache_dir:
        raise PlanError("--unpinned-weights requires --cache DIR")
    return Path(cache_dir)


def require_lock_pin_state(lock: dict, *, pin_official: bool, unpinned: bool) -> None:
    marked = lock_is_unpinned(lock)
    if pin_official and marked:
        raise PlanError("unpinned plan cannot be used by a pinned launch")
    if unpinned and not marked:
        raise PlanError("pinned plan cannot be used by an unpinned launch")


def default_cache() -> Path | None:
    env = os.environ.get("KESTREL_CACHE")
    return Path(env) if env else None


def _has_plan(directory: Path) -> bool:
    return directory.is_dir() and all((directory / name).is_file() for name in PLAN_FILES)


def find_plan_dir(model_dir: Path, cache_dir: Path | None) -> Path:
    if _has_plan(model_dir):
        return model_dir
    if cache_dir is not None and _has_plan(cache_dir):
        return cache_dir
    for name in PLAN_FILES:
        in_model = (model_dir / name).is_file()
        in_cache = cache_dir is not None and (cache_dir / name).is_file()
        if not in_model and not in_cache:
            raise PlanError(f"missing {name}")
    raise PlanError("missing model.lock, model.kir, or execution.kplan")


def _plan_file_present(model_dir: Path, cache_dir: Path | None, name: str) -> bool:
    if (model_dir / name).is_file():
        return True
    return cache_dir is not None and (cache_dir / name).is_file()


def plan_complete(model_dir: Path, cache_dir: Path | None) -> bool:
    return _has_plan(model_dir) or (cache_dir is not None and _has_plan(cache_dir))


def any_plan_file(model_dir: Path, cache_dir: Path | None) -> bool:
    return any(_plan_file_present(model_dir, cache_dir, name) for name in PLAN_FILES)


def find_inspect(given: str | Path | None = None) -> Path:
    if given:
        path = Path(given)
        if path.is_file():
            return path
        raise PlanError(f"kestrel-inspect is missing: {path}")
    env = os.environ.get("KESTREL_INSPECT")
    if env:
        return find_inspect(env)
    root = Path(__file__).resolve().parents[1]
    for candidate in (root / "build" / "kestrel-inspect", root / "kestrel-inspect"):
        if candidate.is_file():
            return candidate
    which = shutil.which("kestrel-inspect")
    if which:
        return Path(which)
    raise PlanError("kestrel-inspect is missing")


def _writable_dir(path: Path) -> bool:
    return path.is_dir() and os.access(path, os.W_OK)


def plan_write_dir(model_dir: Path, cache_dir: Path | None) -> Path:
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if not _writable_dir(cache_dir):
            raise PlanError("cache directory is not writable")
        return cache_dir
    if _writable_dir(model_dir):
        return model_dir
    raise PlanError("model directory is read-only; pass --cache")


STAGING_PREFIX = ".kestrel-first-load-"
LOCK_NAME = ".kestrel-first-load.lock"


def _publish(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        os.replace(handle.name, path)
    except BaseException:
        handle.close()
        Path(handle.name).unlink(missing_ok=True)
        raise


def _remove_plan_files(directory: Path, names: tuple[str, ...] | list[str] = PLAN_FILES) -> None:
    for name in names:
        (directory / name).unlink(missing_ok=True)


def _flock(fd: int, op: int) -> None:
    while True:
        try:
            fcntl.flock(fd, op)
            return
        except OSError as exc:
            if exc.errno != errno.EINTR:
                raise


def _try_exclusive_lock(fd: int) -> bool:
    """Return True if this descriptor holds or can take the exclusive lock."""
    try:
        _flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _open_lock_file(path: Path) -> int:
    flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    if nofollow:
        flags |= nofollow
    while True:
        try:
            return os.open(os.fspath(path), flags, 0o600)
        except OSError as exc:
            if exc.errno != errno.EINTR:
                raise


def _same_lock_file(fd: int, path: Path) -> bool:
    held = os.fstat(fd)
    current = path.lstat()
    return (stat.S_ISREG(held.st_mode) and stat.S_ISREG(current.st_mode)
            and held.st_dev == current.st_dev and held.st_ino == current.st_ino
            and held.st_nlink == 1 and current.st_nlink == 1)


@contextmanager
def _plan_lock(dest: Path):
    """Serialize first-load publish with a writable lock file in dest.

    Directory flock needs a writable descriptor on NFS, and directories are
    opened read-only. A regular lock file opened for writing can take the
    exclusive lock on local and network filesystems. The file is removed
    after publish so a failed first load can leave an empty --cache.
    Cleanup unlinks only while this process holds the exclusive lock, so an
    interrupted waiter cannot remove a holder lock. If acquisition is
    interrupted after the file is opened, cleanup takes the lock when it is
    free and then removes the leftover file.
    """
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / LOCK_NAME
    fd = None
    acquired = False
    try:
        while True:
            acquired = False
            try:
                fd = _open_lock_file(path)
                _flock(fd, fcntl.LOCK_EX)
                acquired = True
            except OSError as exc:
                raise PlanError(f"cannot lock plan directory: {exc}") from exc
            try:
                matched = _same_lock_file(fd, path)
            except OSError:
                matched = False
            if matched:
                break
            acquired = False
            try:
                _flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(fd)
            fd = None
        yield
    finally:
        if fd is not None:
            if not acquired:
                acquired = _try_exclusive_lock(fd)
            if acquired:
                try:
                    if _same_lock_file(fd, path):
                        path.unlink()
                except OSError:
                    pass
                try:
                    _flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)


def _publish_plan_set(dest: Path, files: dict[str, bytes]) -> list[str]:
    """Write the three plan files to a staging directory, then rename them into dest."""
    if any((dest / name).is_file() for name in PLAN_FILES):
        raise PlanError("incomplete or existing plan files must be verified, not rewritten")
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=dest))
    published: list[str] = []
    try:
        for name in PLAN_FILES:
            _publish(staging / name, files[name])
        if any((dest / name).is_file() for name in PLAN_FILES):
            raise PlanError("incomplete or existing plan files must be verified, not rewritten")
        for name in PLAN_FILES:
            os.replace(staging / name, dest / name)
            published.append(name)
        return published
    except BaseException:
        _remove_plan_files(dest, published)
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def create_startup_plan(model_dir: str | Path, cache_dir: str | Path | None = None,
                        *, pin_official: bool = True, inspect: str | Path | None = None,
                        mode: str = "A", unpinned: bool = False,
                        require_inventory: bool | None = None) -> Path:
    """Measure the checkpoint and write model.lock / model.kir / execution.kplan."""
    root = Path(model_dir)
    refuse_basalt(root)
    if not root.is_dir():
        raise PlanError("model directory missing")
    unpinned = unpinned_requested(unpinned)
    if unpinned:
        pin_official = False
        cache_dir = require_unpinned_cache_dir(cache_dir)
        refuse_unpinned_official_cache(root, cache_dir)
    if require_inventory is None:
        require_inventory = pin_official or unpinned
    if muse_nvfp4.looks_like_muse_dir(root):
        try:
            return muse_nvfp4.create_muse_plan(root, cache_dir, pin_official=pin_official, mode=mode,
                                               assistant_dir=muse_nvfp4.assistant_dir_from(),
                                               unpinned=unpinned)
        except (muse_nvfp4.MuseError, OfficialDirError) as exc:
            raise PlanError(str(exc)) from exc
    if nano_exl3.looks_like_nano_exl3_dir(root):
        try:
            return nano_exl3.create_plan(root, cache_dir, pin_official=pin_official, unpinned=unpinned)
        except nano_exl3.NanoExl3Error as exc:
            raise PlanError(str(exc)) from exc
    for name in OFFICIAL:
        if not (root / name).is_file():
            raise PlanError(f"missing official file: {name}")
    refuse_basalt(root)

    cache = Path(cache_dir) if cache_dir else default_cache()
    dest = plan_write_dir(root, cache)
    refuse_basalt(dest)
    inspector = find_inspect(inspect)
    actual, identities = hash_official_files(root)
    if pin_official:
        expected = official_hashes()
        for name, sha in actual.items():
            if sha != expected[name]:
                raise PlanError(f"unverified copy: SHA-256 mismatch: {name}")

    try:
        with ExitStack() as stack:
            files = {name: stack.enter_context((root / name).open("rb")) for name in OFFICIAL}
            tensors = weights_tool.scan(root, str(inspector), official=require_inventory)
            layout = layout_id.measure_layout(root, tensors)
            pairing = layout["mxfp4"]["nibble_pairing"]
            for row in tensors.values():
                if row["encoding"] == "MXFP4-E2M1":
                    row["nibble_pairing"] = pairing
            layout_id.bind_tensor_formats(layout_id.read_params(root), tensors, layout)
            mapping = layout_id.select_mapping(layout)
            samples = weights_tool.deep(root, str(inspector), files, tensors)
            source = dict(schema=1, repo=REPO, revision=REV, sha256=actual)
            ir = weights_tool.model_ir(source, tensors, layout)
            lock = dict(source, ir_sha256=digest(ir), checked_shapes=samples)
            if unpinned:
                lock["unpinned"] = True
            lock_raw = encode(lock)
            plan = weights_tool.plan(lock, mode, layout)
            if plan.get("mapping") != mapping["name"]:
                raise PlanError("layout identity mismatch: no engine mapping for measured layout")
            layout_id.require_layout_identity(json.loads(ir), plan)
            layout_id.require_tensor_formats(json.loads(ir), plan)
            layout_id.read_kplan_defaults(plan)
    except PlanError:
        raise
    except layout_id.LayoutError as exc:
        raise PlanError(f"layout identity mismatch: {exc}") from exc
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise PlanError(str(exc)) from exc

    with _plan_lock(dest):
        if any((dest / name).is_file() for name in PLAN_FILES) or any_plan_file(root, cache):
            return verify_startup_plan(root, cache, pin_official=pin_official,
                                       known_hashes=actual, known_identities=identities,
                                       unpinned=unpinned)
        published: list[str] = []
        try:
            published = _publish_plan_set(dest, {
                "model.kir": ir,
                "model.lock": lock_raw,
                "execution.kplan": encode(plan),
            })
            return verify_startup_plan(root, cache, pin_official=pin_official,
                                       known_hashes=actual, known_identities=identities,
                                       unpinned=unpinned)
        except BaseException:
            _remove_plan_files(dest, published)
            (dest / HASH_RECEIPT).unlink(missing_ok=True)
            raise


def ensure_startup_plan(model_dir: str | Path, cache_dir: str | Path | None = None,
                        *, pin_official: bool = True, inspect: str | Path | None = None,
                        assistant_dir: str | Path | None = None, unpinned: bool = False,
                        require_inventory: bool | None = None) -> Path:
    """Create the intermediate layer on first load, otherwise verify only."""
    root = Path(model_dir)
    refuse_basalt(root)
    if not root.is_dir():
        raise PlanError("model directory missing")
    unpinned = unpinned_requested(unpinned)
    from text.kestrel_pack import is_kestrel_dir, prepare_kestrel_load, maybe_convert_on_first_load, KestrelPackError
    if is_kestrel_dir(root):
        try:
            pack, _manifest = prepare_kestrel_load(
                root, cache_dir, assistant_dir=assistant_dir,
                unpinned=unpinned, pin_official=pin_official and not unpinned)
            return pack
        except KestrelPackError as exc:
            raise PlanError(str(exc)) from exc
    converted = maybe_convert_on_first_load(
        root, cache_dir, assistant_dir=assistant_dir, pin_official=pin_official and not unpinned,
        unpinned=unpinned, inspect=inspect)
    if converted is not None:
        return converted
    if unpinned:
        pin_official = False
        cache_dir = require_unpinned_cache_dir(cache_dir)
        refuse_unpinned_official_cache(root, cache_dir)
    if muse_nvfp4.looks_like_muse_dir(root):
        try:
            return muse_nvfp4.ensure_muse_plan(root, cache_dir, pin_official=pin_official,
                                               assistant_dir=assistant_dir, unpinned=unpinned)
        except (muse_nvfp4.MuseError, OfficialDirError) as exc:
            raise PlanError(str(exc)) from exc
    if nano_exl3.looks_like_nano_exl3_dir(root):
        if assistant_dir:
            raise PlanError("--assistant is only valid with an official Muse directory")
        try:
            return nano_exl3.ensure_plan(root, cache_dir, pin_official=pin_official, unpinned=unpinned)
        except nano_exl3.NanoExl3Error as exc:
            raise PlanError(str(exc)) from exc
    if assistant_dir:
        raise PlanError("--assistant is only valid with an official Muse directory")
    for name in OFFICIAL:
        if not (root / name).is_file():
            raise PlanError(f"missing official file: {name}")
    refuse_basalt(root)
    cache = Path(cache_dir) if cache_dir else default_cache()
    if plan_complete(root, cache) or any_plan_file(root, cache):
        return verify_startup_plan(root, cache, pin_official=pin_official, unpinned=unpinned)
    return create_startup_plan(root, cache, pin_official=pin_official, inspect=inspect,
                               unpinned=unpinned, require_inventory=require_inventory)


def _load(path: Path) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    try:
        obj = json.loads(raw, object_pairs_hook=unique_fields)
    except PlanError:
        raise
    except json.JSONDecodeError as exc:
        raise PlanError(f"{path.name}: {exc}") from exc
    if not isinstance(obj, dict):
        raise PlanError(f"{path.name} is not an object")
    return raw, obj


def verify_startup_plan(model_dir: str | Path, cache_dir: str | Path | None = None,
                        *, pin_official: bool = True,
                        known_hashes: dict[str, str] | None = None,
                        known_identities: dict[str, dict[str, int]] | None = None,
                        assistant_dir: str | Path | None = None,
                        unpinned: bool = False
                        ) -> Path:
    started = time.perf_counter()
    root = Path(model_dir)
    refuse_basalt(root)
    if not root.is_dir():
        raise PlanError("model directory missing")
    from text.kestrel_pack import is_kestrel_dir, prepare_kestrel_load, KestrelPackError
    if is_kestrel_dir(root) or (cache_dir and is_kestrel_dir(cache_dir) and (Path(cache_dir) / "kestrel.manifest").is_file()
                                and not is_kestrel_dir(root)):
        try:
            source = None if is_kestrel_dir(root) else root
            pack, _manifest = prepare_kestrel_load(
                root if is_kestrel_dir(root) else cache_dir,
                cache_dir, source_dir=source, assistant_dir=assistant_dir,
                unpinned=unpinned_requested(unpinned),
                pin_official=pin_official and not unpinned_requested(unpinned))
            log_plan_phase(f"verify {(time.perf_counter() - started) * 1000:.3f} ms")
            return pack
        except KestrelPackError as exc:
            raise PlanError(str(exc)) from exc
    unpinned = unpinned_requested(unpinned)
    if unpinned:
        pin_official = False
        cache_dir = require_unpinned_cache_dir(cache_dir if cache_dir else None)
        refuse_unpinned_official_cache(root, cache_dir)
    if muse_nvfp4.looks_like_muse_dir(root):
        try:
            plan_dir = muse_nvfp4.verify_muse_plan(root, cache_dir, pin_official=pin_official,
                                                   assistant_dir=assistant_dir, unpinned=unpinned)
            log_plan_phase(f"verify {(time.perf_counter() - started) * 1000:.3f} ms")
            return plan_dir
        except (muse_nvfp4.MuseError, OfficialDirError) as exc:
            raise PlanError(str(exc)) from exc
    if nano_exl3.looks_like_nano_exl3_dir(root):
        if assistant_dir:
            raise PlanError("--assistant is only valid with an official Muse directory")
        try:
            plan_dir = nano_exl3.verify_plan(root, cache_dir, pin_official=pin_official, unpinned=unpinned)
            log_plan_phase(f"verify {(time.perf_counter() - started) * 1000:.3f} ms")
            return plan_dir
        except nano_exl3.NanoExl3Error as exc:
            raise PlanError(str(exc)) from exc
    if assistant_dir:
        raise PlanError("--assistant is only valid with an official Muse directory")
    for name in OFFICIAL:
        if not (root / name).is_file():
            raise PlanError(f"missing official file: {name}")
    refuse_basalt(root)

    cache = Path(cache_dir) if cache_dir else default_cache()
    identities_now = collect_named_identities(root, OFFICIAL)
    cached = try_reuse_process_verify(root, cache, pin_official, None, identities_now, unpinned)
    if cached is not None and cached.get("hashes") and known_hashes is None:
        known_hashes = cached["hashes"]
        known_identities = {name: identities_now[name] for name in OFFICIAL}
        log_plan_phase(f"process verify reused {(time.perf_counter() - started) * 1000:.3f} ms")
    plan_dir = find_plan_dir(root, cache)
    refuse_basalt(plan_dir)

    actual, reused, identities = official_digests(root, plan_dir, known_hashes, known_identities)

    lock_raw, lock = _load(plan_dir / "model.lock")
    kir_raw, kir = _load(plan_dir / "model.kir")
    plan_raw, plan = _load(plan_dir / "execution.kplan")
    require_lock_pin_state(lock, pin_official=pin_official, unpinned=unpinned)
    if pin_official:
        expected = official_hashes()
        for name, sha in actual.items():
            if sha != expected[name]:
                raise PlanError(f"unverified copy: SHA-256 mismatch: {name}")

    if lock.get("revision") != REV or ("repo" in lock and lock.get("repo") != REPO):
        raise PlanError("wrong revision")
    if lock.get("ir_sha256") != digest(kir_raw):
        raise PlanError("hash mismatch: model.kir")
    locked = lock.get("sha256")
    if not isinstance(locked, dict) or set(locked) != set(OFFICIAL):
        raise PlanError("model.lock sha256 must name the seven official files")
    for name, sha in actual.items():
        if locked.get(name) != sha:
            raise PlanError(f"hash mismatch: {name}")
        if pin_official and locked.get(name) != official_hashes()[name]:
            raise PlanError(f"unverified copy: SHA-256 mismatch: {name}")
    if kir.get("content_id") != digest(encode(actual)):
        raise PlanError("hash mismatch: model.kir content_id")

    if plan.get("revision") != REV:
        raise PlanError("wrong revision")
    if plan.get("sm") != 120:
        raise PlanError("execution.kplan is not SM120")
    if plan.get("rank") != 0:
        raise PlanError("execution.kplan rank is not 0")
    if plan.get("tp") != 1:
        raise PlanError("execution.kplan tp is not 1")
    kernel = plan.get("kernel")
    kernels = plan.get("kernels")
    if kernel != KERNEL or not isinstance(kernels, dict) or any(kernels.get(k) != v for k, v in KERNELS.items()):
        raise PlanError("execution.kplan kernel names are not the native BF16/MXFP4 path")
    if isinstance(kernel, str) and "mxfp8" in kernel:
        raise PlanError("execution.kplan kernel names refuse MXFP8 rewrite")
    if plan.get("lock_sha256") != digest(lock_raw):
        raise PlanError("hash mismatch: model.lock")
    if plan.get("mode") not in ("A", "B", "C"):
        raise PlanError("execution.kplan mode is invalid")
    if "values" in plan and plan.get("values") != "native":
        raise PlanError("execution.kplan values must stay native")
    try:
        mapping = layout_id.require_layout_identity(kir, plan)
        layout_id.require_tensor_formats(kir, plan)
        defaults = layout_id.read_kplan_defaults(plan)
    except layout_id.LayoutError as exc:
        raise PlanError(f"layout identity mismatch: {exc}") from exc
    if mapping["rewrite"] != "none" or defaults.get("rewrite") != "none":
        raise PlanError("layout identity refuses MXFP8 rewrite")
    require_identities(root, identities)
    if not reused:
        store_hash_receipt(plan_dir, root, actual, identities)
    remember_process_verify(root, cache, pin_official, None, plan_dir, identities, actual,
                            unpinned=unpinned)
    log_plan_phase(f"verify {(time.perf_counter() - started) * 1000:.3f} ms")
    return plan_dir


def write_fixture_plan(model_dir: str | Path, cache_dir: str | Path | None = None, mode: str = "A") -> Path:
    """Write lock/kir/kplan for an official-like directory. CPU tests only."""
    root = Path(model_dir)
    dest = Path(cache_dir) if cache_dir else root
    dest.mkdir(parents=True, exist_ok=True)
    hashes = {name: hash_file(root / name) for name in OFFICIAL}
    tensors = layout_id.official_fixture_tensors()
    names = list(tensors)
    layout = layout_id.official_layout_template(source_order=names, load_order=names)
    layout_id.bind_tensor_formats({}, tensors, layout)
    identity = layout_id.layout_id(layout)
    mapping = layout_id.select_mapping(layout)
    ir = encode(dict(schema=1, content_id=digest(encode(hashes)),
                     group_values=layout["group_values"], nibble_order="low-first",
                     layout=layout, layout_id=identity,
                     load_order=layout["load_order"], source_order=layout["source_order"],
                     tensors=tensors))
    lock = dict(schema=1, repo=REPO, revision=REV, sha256=hashes, ir_sha256=digest(ir))
    lock_raw = encode(lock)
    plan = dict(schema=1, lock_sha256=digest(lock_raw), sm=120, tp=1, rank=0,
                revision=REV, kernel=KERNEL, kernels=dict(KERNELS),
                mode=mode, index_cache=mode != "A", values="native",
                mx_scales="CuTe-128x4", page_cache=mode == "C",
                layout=layout, layout_id=identity, mapping=mapping["name"])
    plan["defaults"] = layout_id.make_kplan_defaults(plan)
    (dest / "model.kir").write_bytes(ir)
    (dest / "model.lock").write_bytes(lock_raw)
    (dest / "execution.kplan").write_bytes(encode(plan))
    return dest
