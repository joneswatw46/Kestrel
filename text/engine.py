"""Engines for the Kestrel text service.

MockEngine is deterministic and needs no GPU. ProcessEngine talks to the
Basalt `--serve` line protocol against an official directory.
"""
from __future__ import annotations

import json
import math
import os
import queue
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from text.muse_template import render_atem
from text.vision import concat_embeddings, decode_data_url, parse_enc_ok

# Only forward fixed-schema events. The diagnostic stream also carries paths,
# model-provided names and other text that must stay off the service log.
_STARTUP_EVENT = re.compile(
    r'kestrel-startup \{"stage":"(?:native_open|native_verify|native_parse_bind|dense_cache|expert_cache|'
    r'dense_read|expert_ram_read|expert_vram_read|parallel_read|file_reads|expert_pin|layer_drain|'
    r'w_down_permute|vram_seed|'
    r'w_down_cache|w_down_verify|w_down_repair|w_down_write|w_down_publish|w_down_readback|w_down_cleanup)",'
    r'"start_us":[0-9]+,"duration_us":[0-9]+,"detail":"(?:build|reuse|failed|direct|buffered|mixed|'
    r'nano_mxfp4|nano_unpinned|exl3_uniform|exl3_mixed|muse)?"\}'
)


def startup_us() -> int:
    return time.monotonic_ns() // 1000


def startup_stage(stage: str, start_us: int, detail: str = "") -> None:
    event = dict(stage=stage, start_us=start_us, duration_us=startup_us() - start_us, detail=detail)
    print("kestrel-startup " + json.dumps(event, separators=(",", ":")), file=sys.stderr, flush=True)


# Official NemoChonk Nano recommended sampling. Clients may override any field.
DEFAULT_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
# Official Meta Muse Glimmer 1.5 sampling. Clients may override any field.
MUSE_DEFAULT_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
MAX_SERVE_SLOTS = 64
OPTIONAL_SAMPLING = ("top_k", "seed")
SAMPLING_FLOATS = ("temperature", "top_p", "min_p")
GENERATION_CONFIG_NAME = "generation_config.json"


def default_sampling(family: str = "nano") -> dict:
    if family == "muse":
        return dict(MUSE_DEFAULT_SAMPLING)
    return dict(DEFAULT_SAMPLING)


def finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def whole_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be an integer")
    if isinstance(value, float) and (not math.isfinite(value) or not value.is_integer()):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def validate_sampling_field(name: str, value):
    """Validate one sampling field. Invalid values fail closed."""
    if name == "temperature":
        temperature = finite_number(value, "temperature")
        if temperature < 0:
            raise ValueError("temperature must be a number >= 0")
        return temperature
    if name == "top_p":
        top_p = finite_number(value, "top_p")
        if not (0.0 < top_p <= 1.0):
            raise ValueError("top_p must satisfy 0 < top_p <= 1")
        return top_p
    if name == "min_p":
        min_p = finite_number(value, "min_p")
        if not (0.0 <= min_p <= 1.0):
            raise ValueError("min_p must satisfy 0 <= min_p <= 1")
        return min_p
    if name == "top_k":
        top_k = whole_int(value, "top_k")
        if top_k < -1:
            raise ValueError("top_k must be an integer >= -1")
        return top_k
    if name == "seed":
        return whole_int(value, "seed")
    raise ValueError(f"unsupported sampling field: {name}")


def sampling_from_generation_config(config) -> dict:
    """Extract supported sampling fields from a generation_config object.

    Unrelated Hugging Face keys such as bos_token_id are ignored. Explicit
    do_sample false is greedy temperature 0.
    """
    if not isinstance(config, dict):
        raise ValueError("generation_config.json must be a JSON object")
    extracted: dict = {}
    if "do_sample" in config and config.get("do_sample") is not None:
        do_sample = config.get("do_sample")
        if not isinstance(do_sample, bool):
            raise ValueError("do_sample must be a boolean")
    for key in SAMPLING_FLOATS + OPTIONAL_SAMPLING:
        if key in config and config.get(key) is not None:
            extracted[key] = validate_sampling_field(key, config.get(key))
    if config.get("do_sample") is False:
        extracted["temperature"] = 0.0
    return extracted


def load_startup_sampling(model_dir, family: str = "nano") -> dict:
    """Family official defaults, overlaid by model_dir/generation_config.json.

    A verified .kestrel pack uses the manifest sampling section. Missing
    generation_config.json keeps the family defaults.
    """
    sampling = default_sampling(family)
    root = Path(model_dir)
    from text.kestrel_pack import is_kestrel_dir, read_manifest, sampling_defaults_from_manifest
    if is_kestrel_dir(root) and (root / "kestrel.manifest").is_file():
        manifest = read_manifest(root)
        packed_family = manifest.get("family") or ("muse-nvfp4" if family == "muse" else "nano-mxfp4")
        sampling = sampling_defaults_from_manifest(manifest, packed_family)
        section = manifest.get("sampling") or {}
        if section.get("present"):
            print("kestrel-text: sampling defaults from .kestrel "
                  + format_sampling(sampling), file=sys.stderr)
        else:
            print("kestrel-text: sampling defaults absent in .kestrel; "
                  "using family defaults " + format_sampling(sampling), file=sys.stderr)
        return sampling
    path = root / GENERATION_CONFIG_NAME
    if not path.is_file():
        return sampling
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ValueError(f"cannot read {GENERATION_CONFIG_NAME}: {e}") from e
    try:
        config = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"{GENERATION_CONFIG_NAME} is not valid JSON: {e}") from e
    sampling.update(sampling_from_generation_config(config))
    return sampling


def format_sampling(sampling: dict | None) -> str:
    """Stable banner text for the resolved startup sampling dict."""
    values = sampling or {}
    parts = []
    for key in SAMPLING_FLOATS + OPTIONAL_SAMPLING:
        if key in values and values[key] is not None:
            parts.append(f"{key}={values[key]}")
    return " ".join(parts) if parts else "none"


def normalize_sampling(sampling: dict | None, family: str = "nano") -> dict:
    """Fill omitted family sampling keys. Callers already fail closed on bad values."""
    out = default_sampling(family)
    if sampling:
        for key in SAMPLING_FLOATS:
            if key in sampling and sampling[key] is not None:
                out[key] = float(sampling[key])
        for key in OPTIONAL_SAMPLING:
            if key in sampling and sampling[key] is not None:
                out[key] = int(sampling[key])
    return out


def sampling_keys(sampling: dict | None, family: str = "nano") -> str:
    """GEN/BGEN sampling keys. Temperature 0 stays greedy; other fields still travel."""
    values = normalize_sampling(sampling, family)
    keys = f" temperature={values['temperature']!r}"
    if "top_p" in values:
        keys += f" top_p={values['top_p']!r}"
    if "min_p" in values:
        keys += f" min_p={values['min_p']!r}"
    if "top_k" in values:
        keys += f" top_k={int(values['top_k'])}"
    if "seed" in values:
        keys += f" seed={int(values['seed'])}"
    if sampling and sampling.get("logprobs") is not None:
        keys += f" logprobs={int(sampling['logprobs'])}"
    return keys


class EngineError(RuntimeError):
    """The engine failed or refused a request."""


class EngineCleanupError(EngineError):
    """The engine process could not be confirmed dead after shutdown."""


# Trial close waits for a READY engine to honour QUIT, then SIGKILL. The kill
# wait stays short: a live process after SIGKILL is usually in uninterruptible
# I/O. The extra reap window is only that D-state case, not a substitute for
# finishing cache materialization before READY.
CLOSE_QUIT_SECONDS = 5
CLOSE_KILL_SECONDS = 2
CLOSE_REAP_SECONDS = 30


def validate_kv(family: str, kv: str | None, resident: str | None) -> None:
    # Native Nano forces FP8 even though Basalt's pack adapter lists INT8.
    formats = ("fp16", "fp8", "int8", "nvfp4") if family == "muse" else ("fp8",)
    modes = ("0", "host", "auto") if family == "muse" else ("0", "host")
    if kv is not None and kv not in formats:
        raise EngineError(f"{family} --kv requires one of {', '.join(formats)}")
    if resident is not None and resident not in modes:
        raise EngineError(f"{family} --kv-resident requires one of {', '.join(modes)}")


def parse_logprob_fields(fields, lp_index):
    """Chosen-token logprob and the optional id:lp alternatives on a P or BP line."""
    chosen = float(fields[lp_index])
    tops = []
    for item in fields[lp_index + 1:]:
        if ":" not in item:
            continue
        token, value = item.split(":", 1)
        tops.append((int(token), float(value)))
    return chosen, tops


def _read_json(path):
    try:
        value = json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        raise EngineError("invalid expert geometry") from exc
    if not isinstance(value, dict):
        raise EngineError("invalid expert geometry")
    return value


def expert_geometry(model_dir):
    """Nano expert geometry from params.json, or config.json when params.json is absent.

    Official Nano stores the pattern and MoE counts in params.json. Nano EXL3
    directories have config.json and quantization_config.json instead.
    """
    root = Path(model_dir)
    params = _read_json(root / "params.json")
    if params is not None:
        pattern = params.get("hybrid_layer_pattern", "")
        moe = params.get("moe", {})
        if not isinstance(pattern, str) or not isinstance(moe, dict):
            raise EngineError("invalid expert geometry")
        experts, routed = moe.get("num_experts"), moe.get("num_experts_per_tok")
        latent, hidden = moe.get("expert_latent_dim"), moe.get("expert_hidden_dim")
    else:
        config = _read_json(root / "config.json")
        if config is None:
            raise EngineError("missing Nano expert geometry")
        text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
        pattern = text.get("hybrid_layer_pattern", "")
        experts, routed = text.get("moe_num_experts"), text.get("moe_num_experts_per_tok")
        latent, hidden = text.get("moe_expert_latent_dim"), text.get("moe_expert_hidden_dim")
        if not isinstance(pattern, str):
            raise EngineError("invalid expert geometry")
    if (not isinstance(pattern, str) or not pattern.count("E") or type(experts) is not int
            or type(routed) is not int or not 1 <= routed <= experts <= 512):
        raise EngineError("missing Nano expert geometry")
    return pattern, experts, routed, latent, hidden


def expert_shape(model_dir, spec):
    """Match native_pack/parse_pattern and the optional final MTP expert layer."""
    pattern, experts, routed, _, _ = expert_geometry(model_dir)
    layers = pattern.count("E") + int(spec >= 2)
    return layers, experts, routed


def expert_cache_sizes(model_dir, layers, experts, routed):
    """Quarter and half expert caches. EXL3 experts are smaller, so scale the slot counts up."""
    root = Path(model_dir)
    scale = 1.0
    quant = _read_json(root / "quantization_config.json") if not (root / "params.json").is_file() else None
    if quant and quant.get("quant_method") == "exl3":
        _, _, _, latent, hidden = expert_geometry(model_dir)
        if type(latent) is int and type(hidden) is int and latent > 0 and hidden > 0 and latent % 32 == 0 and hidden % 32 == 0:
            mxfp4 = hidden * (latent // 32) * 17 + latent * (hidden // 32) * 17
            bits = quant.get("bits", 3.12)
            k2 = max(2, int(round(float(bits) * 2))) if isinstance(bits, (int, float)) else 6
            exl3 = 2 * (latent * hidden * k2 // 16) + 8 * (latent + hidden)
            if exl3 > 0:
                scale = mxfp4 / exl3
    sizes = []
    for divisor in (4, 2):
        per_layer = max(routed, experts // divisor)
        if scale != 1.0:
            per_layer = min(experts, max(routed, int(round(per_layer * scale))))
        sizes.append(str(layers * per_layer))
    return tuple(sizes)


def validate_resources(family, model_dir, spec, expert_cache, pool_workers):
    if expert_cache is None and pool_workers is None:
        return None
    if family != "nano":
        raise EngineError("--expert-cache and --pool-workers are Nano only")
    if pool_workers is not None and (type(pool_workers) is not int or not 0 <= pool_workers <= 1024):
        raise EngineError("--pool-workers requires 0..1024")
    if expert_cache is None or expert_cache == "auto":
        return None
    if (type(expert_cache) is not str or not re.fullmatch("[0-9]+", expert_cache)
            or int(expert_cache) > 2147483647):
        raise EngineError("--expert-cache requires auto or a non-negative integer")
    if not int(expert_cache):
        return None
    layers, experts, routed = expert_shape(model_dir, spec)
    per_layer = min(experts, int(expert_cache) // layers)
    if per_layer < routed:
        raise EngineError("--expert-cache below the active expert routing floor")
    return per_layer * layers


def mock_reply_ids(tokenizer, script: str) -> list[int]:
    """Encode a mock reply. `[THINK]...[/THINK]` becomes official control IDs."""
    tool_name = None
    tool_args = "{}"
    if script.startswith("[TOOL_CALL]") and "[ARGS]" in script:
        rest = script[len("[TOOL_CALL]"):]
        tool_name, tool_args = rest.split("[ARGS]", 1)
        tool_name = tool_name.strip()
        tool_args = tool_args.strip() or "{}"
    if getattr(tokenizer, "family", "") == "muse":
        message = tokenizer.special_text[tokenizer.message]
        if tool_name:
            try:
                args = json.loads(tool_args)
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            rendered = f" to={tool_name}{message}{render_atem(tool_name, args)}"
            return tokenizer.encode_prompt(rendered)
        if script.startswith("[THINK]") and "[/THINK]" in script:
            reason, answer = script[len("[THINK]"):].split("[/THINK]", 1)
            rendered = (
                f" to=self{message}{reason}"
                f"{tokenizer.special_text[tokenizer.eom]}"
                f"{tokenizer.special_text[tokenizer.start]}assistant to=user"
                f"{message}{answer}"
            )
            return tokenizer.encode_prompt(rendered)
        rendered = (
            f" to=user{message}{script}"
        )
        return tokenizer.encode_prompt(rendered)
    if tool_name:
        if tokenizer.tool_calls is None or tokenizer.tool_args is None:
            raise EngineError("tekken.json has no tool-call special tokens")
        ids = [tokenizer.tool_calls]
        ids.extend(tokenizer.encode_text(tool_name))
        ids.append(tokenizer.tool_args)
        ids.extend(tokenizer.encode_text(tool_args))
        return ids
    if script.startswith("[THINK]") and "[/THINK]" in script:
        reason, answer = script[len("[THINK]"):].split("[/THINK]", 1)
        ids = [tokenizer.think]
        ids.extend(tokenizer.encode_text(reason))
        ids.append(tokenizer.think_end)
        ids.extend(tokenizer.encode_text(answer))
        return ids
    return tokenizer.encode_text(script)


class MockEngine:
    """Scripted token engine. After cancel, reset() must run before reuse."""

    def __init__(self, tokenizer, scripts: list[str] | None = None, delay_s: float = 0.0,
                 max_context: int = 8192, vision: bool = False):
        self.tok = tokenizer
        self.scripts = scripts or ["hello"]
        self.delay = delay_s
        self.max_context = max_context
        self.vision = vision
        self.turns = 0
        self.dirty = False
        self.cancelled_tail: list[int] = []
        self.last_prompt: list[int] = []
        self.last_images: list[str] = []
        self.last_finish = "stop"
        self.family = getattr(tokenizer, "family", "nano") or "nano"
        self.last_sampling = default_sampling(self.family)
        self.eos = tokenizer.eos
        self.mock_image_rows = 4

    def reset(self) -> None:
        self.dirty = False
        self.cancelled_tail = []
        self.last_finish = "stop"

    def encode_images(self, urls: list[str]) -> tuple[list[int], str | None]:
        if not self.vision:
            raise EngineError("vision is off")
        if self.scripts and self.scripts[0] == "ENCODE-ERROR":
            raise EngineError("mock encoder failed")
        for url in urls:
            decode_data_url(url)
        self.last_images = list(urls)
        return [self.mock_image_rows] * len(urls), None

    def generate(self, ids: list[int], max_new: int, cancel: threading.Event,
                 embeddings: str | None = None, sampling: dict | None = None, slot: int = 0):
        del slot
        self.last_sampling = normalize_sampling(sampling, self.family)
        if len(ids) > self.max_context:
            raise EngineError(f"prompt has {len(ids)} tokens, max context is {self.max_context}")
        if self.dirty:
            # A cancelled reply leaked into the next request.
            for token in self.cancelled_tail:
                yield token
        self.last_prompt = list(ids)
        script = self.scripts[min(self.turns, len(self.scripts) - 1)]
        self.turns += 1
        if script == "ENGINE-ERROR":
            self.last_finish = "error"
            raise EngineError("mock engine failed")
        tokens = mock_reply_ids(self.tok, script) + [self.eos]
        produced: list[int] = []
        finished = False
        self.last_finish = "stop"
        try:
            for token in tokens[:max_new]:
                if cancel.is_set():
                    self.dirty = True
                    self.cancelled_tail = produced or tokens[:1]
                    self.last_finish = "cancel"
                    return
                if self.delay:
                    time.sleep(self.delay)
                if cancel.is_set():
                    self.dirty = True
                    self.cancelled_tail = produced or [token]
                    self.last_finish = "cancel"
                    return
                produced.append(token)
                if token == self.eos:
                    finished = True
                yield token
                if token == self.eos:
                    return
            finished = True
            if not produced or produced[-1] != self.eos:
                self.last_finish = "length"
        finally:
            if not finished:
                self.dirty = True
                self.cancelled_tail = produced or tokens[:1]
                if self.last_finish == "stop":
                    self.last_finish = "cancel"


class ProcessEngine:
    """One resident `basalt --model DIR --serve --spec N` process."""

    def __init__(self, engine_bin: str, model_dir: str, spec: int = 0, ready_timeout: float = 900,
                 cache_dir: str | None = None, max_context: int = 8192, vision: bool = False,
                 encode_timeout: float = 300, assistant_dir: str | None = None, slots: int = 1,
                 family: str = "nano", kv: str | None = None, kv_resident: str | None = None,
                 ready_check=None, trial=None, expert_cache: str | None = None,
                 pool_workers: int | None = None, unpinned_weights: bool = False):
        if not isinstance(spec, int) or isinstance(spec, bool) or spec < 0:
            raise EngineError("--spec must be a non-negative integer")
        if max_context < 1024 or max_context > 1048576:
            raise EngineError("--max-context is outside 1,024 .. 1,048,576")
        if not isinstance(slots, int) or isinstance(slots, bool) or slots < 1 or slots > MAX_SERVE_SLOTS:
            raise EngineError(f"--slots must be an integer 1 .. {MAX_SERVE_SLOTS}")
        validate_kv(family, kv, kv_resident)
        self.expected_experts = validate_resources(family, model_dir, spec, expert_cache, pool_workers)
        self.expert_cache = expert_cache
        self.pool_workers = pool_workers
        self.unpinned_weights = bool(unpinned_weights)
        self.ready_check = ready_check
        self.trial = trial
        self.kv = kv
        self.kv_resident = kv_resident
        self.engine_bin = engine_bin
        self.model_dir = model_dir
        self.spec = spec
        self.cache_dir = cache_dir
        self.max_context = max_context
        self.ready_timeout = ready_timeout
        self.vision = vision
        self.encode_timeout = encode_timeout
        self.assistant_dir = assistant_dir
        self.slots = slots
        self.asked_slots = slots
        self.family = family if family in ("nano", "muse") else "nano"
        self._vision_dirs: dict[str, tempfile.TemporaryDirectory[str]] = {}
        self._vision_lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.lock = threading.Lock()
        self.stdin_lock = threading.Lock()
        self._life_lock = threading.RLock()
        self.last_finish = "stop"
        self.last_sampling = default_sampling(self.family)
        self.last_logprobs: list[float] = []
        self.last_logprob_tops: list[list[tuple[int, float]]] = []
        self.slot_logprobs: list[list[float]] = [[] for _ in range(slots)]
        self.slot_logprob_tops: list[list[list[tuple[int, float]]]] = [[] for _ in range(slots)]
        self.slot_finish = ["stop"] * slots
        self._encode_q: queue.Queue[str | None] = queue.Queue()
        self._admit_q: queue.Queue[str | None] = queue.Queue()
        self._slot_q = [queue.Queue() for _ in range(slots)]
        self._admit_lock = threading.Lock()
        self._admitting: int | None = None
        self._encoding = 0
        self._active_slots: set[int] = set()
        self._waiter_lock = threading.Lock()
        self._granted_slots: int | None = None
        self._dispatch_thread: threading.Thread | None = None
        self._dispatch_stop = threading.Event()
        self._stderr_tail: list[str] = []
        self._stderr_lock = threading.Lock()
        self._stdout_q: queue.Queue[str | None] = queue.Queue()
        self._stdout_eof = False
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._drafter_evidence: list[str] = []
        self.drafter_load: list[str] = []
        self._ready = False
        self._start()

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        if proc.stderr is None:
            return
        keys = ("drafter", "dflash", "native assistant")
        for line in proc.stderr:
            if proc is not self.proc:
                return
            if "--kv-resident" in line and "using VRAM KV cells" in line:
                self.resident_fallback = True
                print(line, end="", file=sys.stderr, flush=True)
            stripped = line.strip()
            if _STARTUP_EVENT.fullmatch(stripped):
                print(stripped, file=sys.stderr, flush=True)
                continue
            if self.pool_workers is not None and "active workers" in stripped:
                match = re.search(r"expert pool: (\d+) active workers", stripped)
                if match:
                    self.active_workers = int(match[1])
                    print(f"kestrel engine: active_workers={self.active_workers}", file=sys.stderr, flush=True)
            with self._stderr_lock:
                self._stderr_tail.append(line)
                if len(self._stderr_tail) > 200:
                    self._stderr_tail.pop(0)
                # Load progress prints hundreds of later stderr lines. Keep
                # drafter evidence off the rolling diagnostic tail.
                if stripped and any(key in stripped.lower() for key in keys):
                    self._drafter_evidence.append(stripped)

    def _drain_stdout(self, proc: subprocess.Popen[str], out_q: queue.Queue[str | None]) -> None:
        if proc.stdout is None:
            out_q.put(None)
            return
        try:
            for line in proc.stdout:
                if self.trial is not None:
                    self.trial.observe(line)
                out_q.put(line)
        finally:
            out_q.put(None)

    def _stderr_text(self) -> str:
        with self._stderr_lock:
            return "".join(self._stderr_tail).strip()

    def drafter_load_evidence(self) -> list[str]:
        """Engine lines that show the Muse DFlash2 drafter was bound or loaded."""
        with self._stderr_lock:
            return list(self._drafter_evidence)

    def _drafter_evidence_complete(self, evidence: list[str]) -> bool:
        if not self.assistant_dir or self.spec < 2:
            return True
        return any("drafter" in line.lower() for line in evidence)

    def _needs_drafter_evidence(self) -> bool:
        return bool(self.assistant_dir) and self.spec >= 2

    def _capture_drafter_load(self) -> None:
        # READY is on stdout. Drafter logs arrive on stderr during plan, then
        # load-progress lines follow. Keep waiting until the later drafter line
        # is in the dedicated evidence list, not the 200-line diagnostic tail.
        deadline = time.time() + 0.5
        last: list[str] | None = None
        stable_at = time.time()
        while time.time() < deadline:
            evidence = self.drafter_load_evidence()
            now = time.time()
            if evidence != last:
                last = evidence
                stable_at = now
            elif (now - stable_at) >= 0.05 and self._drafter_evidence_complete(evidence):
                self.drafter_load = evidence
                return
            time.sleep(0.01)
        self.drafter_load = self.drafter_load_evidence()
        if self._needs_drafter_evidence() and not self._drafter_evidence_complete(self.drafter_load):
            raise EngineError("engine READY without drafter-load evidence")

    def _readline(self, timeout: float | None = None) -> str | None:
        if self._stdout_eof:
            return None
        try:
            line = self._stdout_q.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("engine stdout timed out")
        if line is None:
            self._stdout_eof = True
        return line

    def _queue_line(self, q: queue.Queue, timeout: float | None = None) -> str | None:
        try:
            line = q.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("engine stdout timed out")
        return line

    def _route_err(self, stripped: str) -> None:
        """Deliver a bare ERR to the waiter that can still fail closed.

        Encode wins while an encode is in flight so admission cannot steal it.
        After admission, active slots win over a later unrelated admission.
        """
        with self._waiter_lock:
            encoding = self._encoding > 0
            admitting = self._admitting
            active = sorted(self._active_slots)
        if encoding:
            self._encode_q.put(stripped)
            return
        if active:
            for index in active:
                if 0 <= index < len(self._slot_q):
                    self._slot_q[index].put(stripped)
            return
        if admitting is not None:
            self._admit_q.put(stripped)
            return
        self._encode_q.put(stripped)
        self._admit_q.put(stripped)

    def _start_dispatcher(self) -> None:
        self._stop_dispatcher()
        self._encode_q = queue.Queue()
        self._admit_q = queue.Queue()
        self._slot_q = [queue.Queue() for _ in range(self.slots)]
        self._admitting = None
        self._encoding = 0
        self._active_slots = set()
        self._dispatch_stop = threading.Event()
        self._dispatch_thread = threading.Thread(target=self._dispatch_loop, daemon=True)
        self._dispatch_thread.start()

    def _stop_dispatcher(self) -> None:
        self._dispatch_stop.set()
        thread = self._dispatch_thread
        self._dispatch_thread = None
        if thread is not None:
            thread.join(timeout=2)

    def _dispatch_loop(self) -> None:
        while not self._dispatch_stop.is_set():
            try:
                line = self._stdout_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if line is None:
                self._stdout_eof = True
                self._encode_q.put(None)
                self._admit_q.put(None)
                for slot_q in self._slot_q:
                    slot_q.put(None)
                return
            stripped = line.strip()
            if stripped.startswith("ENC OK ") or stripped.startswith("ENC ERR "):
                self._encode_q.put(stripped)
                continue
            if stripped.startswith("BT ") or stripped.startswith("BDONE ") or stripped.startswith("BP "):
                parts = stripped.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    index = int(parts[1])
                    if 0 <= index < len(self._slot_q):
                        self._slot_q[index].put(stripped)
                        continue
            if stripped.startswith("BADM "):
                parts = stripped.split()
                if len(parts) >= 3 and parts[1].isdigit() and parts[2] != "0":
                    index = int(parts[1])
                    if 0 <= index < len(self._slot_q):
                        with self._waiter_lock:
                            self._active_slots.add(index)
                self._admit_q.put(stripped)
                continue
            if stripped.startswith("BWAIT "):
                self._admit_q.put(stripped)
                continue
            if self._admitting is not None and (
                    stripped.startswith("T ") or stripped.startswith("P ")
                    or stripped.startswith("DONE ")):
                self._admit_q.put(stripped)
                continue
            if stripped.startswith("ERR "):
                self._route_err(stripped)
                continue
            # Progress and other serve lines stay off the request queues.

    def _write_stdin(self, payload: str) -> None:
        if self.proc is None or self.proc.stdin is None:
            raise EngineError("engine is not running")
        with self.stdin_lock:
            try:
                self.proc.stdin.write(payload)
                self.proc.stdin.flush()
            except OSError as e:
                raise EngineError(f"engine closed during generation: {e}") from e

    def _start(self) -> None:
        started = startup_us()
        self.actual_kv = None
        self._ready = False
        self.info = {}
        self.start_workers = None
        self.active_workers = None
        self.resident_fallback = False
        self.slots = self.asked_slots
        cmd = [self.engine_bin, "--model", self.model_dir, "--serve", "--spec", str(self.spec),
               "--max-context", str(self.max_context)]
        if self.asked_slots > 1:
            cmd.extend(["--max-running", str(self.asked_slots)])
        if self.vision:
            cmd.append("--vision")
        if self.kv is not None:
            cmd.extend(["--kv", self.kv])
        if self.kv_resident is not None:
            cmd.extend(["--kv-resident", self.kv_resident])
        if self.expert_cache is not None:
            cmd.extend(["--expert-cache", self.expert_cache])
        if self.pool_workers is not None:
            cmd.extend(["--pool-workers", str(self.pool_workers)])
        env = os.environ.copy()
        if self.cache_dir:
            env["KESTREL_CACHE"] = self.cache_dir
        if self.unpinned_weights:
            env["KESTREL_UNPINNED_WEIGHTS"] = "1"
        else:
            env.pop("KESTREL_UNPINNED_WEIGHTS", None)
        if self.assistant_dir:
            env["KESTREL_ASSISTANT"] = self.assistant_dir
        else:
            env.pop("KESTREL_ASSISTANT", None)
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env, start_new_session=self.trial is not None)
        self._stdout_q = queue.Queue()
        self._stdout_eof = False
        self._granted_slots = None
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(self.proc,), daemon=True)
        self._stdout_thread = threading.Thread(
            target=self._drain_stdout, args=(self.proc, self._stdout_q), daemon=True)
        deadline = time.monotonic() + self.ready_timeout
        try:
            self._stderr_thread.start()
            self._stdout_thread.start()
            while time.monotonic() < deadline:
                remaining = max(0.0, deadline - time.monotonic())
                try:
                    line = self._readline(timeout=min(1.0, remaining) or 0.01)
                except TimeoutError:
                    if self.proc.poll() is not None:
                        raise EngineError(f"engine exited before READY: {self._stderr_text()}")
                    continue
                if line is None:
                    raise EngineError(f"engine exited before READY: {self._stderr_text()}")
                if line.startswith("auto flags:"):
                    # ExpertTier::finish_open reports the pool actually created.
                    match = re.search(r"\bpool-workers (\d+)\b", line)
                    if match:
                        self.start_workers = int(match[1])
                if line.startswith("INFO "):
                    self._capture_info(line)
                    continue
                if line.startswith("READY "):
                    if self.kv is not None and self.actual_kv != self.kv:
                        raise EngineError(f"--kv {self.kv} requested, INFO kv={self.actual_kv or 'missing'}")
                    if self.kv is not None or self.kv_resident is not None:
                        print(f"kestrel engine: INFO kv={self.actual_kv or 'unknown'} "
                              f"kv-resident requested={self.kv_resident or 'default'}",
                              file=sys.stderr, flush=True)
                    self._check_resources()
                    self._apply_granted_slots()
                    self._capture_drafter_load()
                    if self.ready_check is not None:
                        self.ready_check(self, line)
                    if self.slots > 1:
                        self._start_dispatcher()
                    self._ready = True
                    startup_stage("engine_ready", started, "trial" if self.trial else "")
                    return
            raise EngineError("engine did not become READY")
        except BaseException:
            self._reap_process()
            raise

    def _check_resources(self):
        if self.expert_cache is None and self.pool_workers is None:
            return
        slots = self.info.get("expert_slots", "")
        actual = int(slots) if slots.isdecimal() else None
        print(f"kestrel engine: expert-cache={self.expert_cache} expert_slots={actual} "
              f"pool-workers={self.pool_workers} startup_workers={self.start_workers}",
              file=sys.stderr, flush=True)
        if self.expert_cache is not None and (not actual or
                (self.expected_experts is not None and actual != self.expected_experts)):
            raise EngineError("unconfirmed --expert-cache allocation")
        if self.pool_workers is not None and (not self.start_workers or
                (self.pool_workers > 0 and self.start_workers != self.pool_workers)):
            raise EngineError("unconfirmed --pool-workers count")

    def abort_trial(self) -> None:
        # Only a benchmark child has its own process group. Also close inherited
        # pipe writers so a blocked GEN/BGEN reader sees EOF on timeout.
        if self.trial is not None and self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def _wait_proc(self, proc: subprocess.Popen[str], timeout: float) -> bool:
        try:
            proc.wait(timeout=timeout)
            return True
        except subprocess.TimeoutExpired:
            return proc.poll() is not None

    def _reap_process(self) -> None:
        proc = self.proc
        if proc is None:
            return
        try:
            if proc.poll() is None:
                if self.trial is not None:
                    # Materialization is durable before READY. QUIT still lets a
                    # live trial exit cleanly; SIGKILL is the bound if it does not.
                    if self._ready and proc.stdin is not None:
                        try:
                            self._write_stdin("QUIT\n")
                        except EngineError:
                            pass
                        if not self._wait_proc(proc, CLOSE_QUIT_SECONDS):
                            print("kestrel engine: QUIT wait expired; sending SIGKILL",
                                  file=sys.stderr, flush=True)
                    if proc.poll() is None:
                        self.abort_trial()
                        if not self._wait_proc(proc, CLOSE_KILL_SECONDS):
                            print("kestrel engine: still alive after SIGKILL; "
                                  f"waiting up to {CLOSE_REAP_SECONDS}s for uninterruptible shutdown",
                                  file=sys.stderr, flush=True)
                            if not self._wait_proc(proc, CLOSE_REAP_SECONDS):
                                raise EngineCleanupError("cannot confirm engine cleanup")
                else:
                    proc.terminate()
                    if not self._wait_proc(proc, CLOSE_KILL_SECONDS):
                        proc.kill()
                        if not self._wait_proc(proc, CLOSE_KILL_SECONDS):
                            print("kestrel engine: still alive after SIGKILL; "
                                  f"waiting up to {CLOSE_REAP_SECONDS}s for uninterruptible shutdown",
                                  file=sys.stderr, flush=True)
                            if not self._wait_proc(proc, CLOSE_REAP_SECONDS):
                                raise EngineCleanupError("cannot confirm engine cleanup")
        finally:
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
            for reader in (self._stdout_thread, self._stderr_thread):
                if reader is not None and reader.is_alive():
                    reader.join(timeout=2)
            if proc.poll() is not None:
                self.proc = None
                self._stdout_eof = True
                self._ready = False

    def reset(self) -> None:
        # STOP/DONE already returned the solo session to a fresh request.
        self.last_finish = "stop"

    def _capture_info(self, line: str) -> None:
        for part in line.split()[1:]:
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            if key in ("engine", "gpus", "context", "spec", "batch_slots", "kv", "expert_slots"):
                self.info[key] = value
            if key == "kv":
                self.actual_kv = value
            if key == "batch_slots" and value.isdigit():
                self._granted_slots = int(value)

    def _apply_granted_slots(self) -> None:
        asked = self.asked_slots
        granted = self._granted_slots
        if asked > 1 and granted is not None:
            self.slots = max(1, min(asked, granted))
        else:
            self.slots = asked
        self.slot_finish = ["stop"] * self.slots
        self.slot_logprobs = [[] for _ in range(self.slots)]
        self.slot_logprob_tops = [[] for _ in range(self.slots)]
        self._slot_q = [queue.Queue() for _ in range(self.slots)]

    def _engine_running(self) -> bool:
        return (self.proc is not None and self.proc.stdin is not None
                and self.proc.stdout is not None and self.proc.poll() is None)

    def _ensure_engine(self) -> None:
        with self._life_lock:
            if not self._engine_running():
                if self.trial is not None:
                    raise EngineError("trial engine exited")
                self._restart_engine()
            if not self._engine_running():
                raise EngineError("engine is not running")

    def release_embeddings(self, embeddings: str | None) -> None:
        if not embeddings:
            return
        with self._vision_lock:
            holder = self._vision_dirs.pop(embeddings, None)
        if holder is not None:
            holder.cleanup()

    def _drop_vision_dirs(self) -> None:
        with self._vision_lock:
            holders = list(self._vision_dirs.values())
            self._vision_dirs.clear()
        for holder in holders:
            holder.cleanup()

    def encode_images(self, urls: list[str]) -> tuple[list[int], str | None]:
        if not self.vision:
            raise EngineError("vision is off")
        self._ensure_engine()
        holder = tempfile.TemporaryDirectory(prefix="kestrel-vision-")
        root = Path(holder.name)
        dest = root / "rows.sve"
        rows: list[int] = []
        parts: list[Path] = []
        try:
            with self.lock:
                with self._waiter_lock:
                    self._encoding += 1
                try:
                    for index, url in enumerate(urls):
                        suffix, raw = decode_data_url(url)
                        image = root / f"img{index}{suffix}"
                        out = root / f"img{index}.sve"
                        image.write_bytes(raw)
                        try:
                            self._write_stdin(f"ENC {image} {out}\n")
                        except EngineError as e:
                            raise EngineError(f"engine closed during image encode: {e}") from e
                        deadline = time.time() + self.encode_timeout
                        while True:
                            remaining = deadline - time.time()
                            if remaining <= 0:
                                if self.trial is not None:
                                    self.abort_trial()
                                else:
                                    self._drain_encode_reply()
                                raise EngineError("image encode timed out")
                            try:
                                if self.slots > 1:
                                    line = self._queue_line(self._encode_q, timeout=min(1.0, remaining))
                                else:
                                    line = self._readline(timeout=min(1.0, remaining))
                            except TimeoutError:
                                if self.proc is not None and self.proc.poll() is not None:
                                    raise EngineError(
                                        f"engine exited during image encode: {self._stderr_text()}")
                                continue
                            if not line:
                                raise EngineError("engine closed during image encode")
                            line = line.strip()
                            if line.startswith("ENC OK "):
                                try:
                                    rows.append(parse_enc_ok(line))
                                except ValueError as e:
                                    raise EngineError(str(e) or "image encode failed") from e
                                parts.append(out)
                                break
                            if line.startswith("ENC ERR "):
                                raise EngineError(line[8:] or "image encode failed")
                            if line.startswith("ERR "):
                                raise EngineError(line[4:])
                finally:
                    with self._waiter_lock:
                        self._encoding = max(0, self._encoding - 1)
            concat_embeddings(parts, dest)
        except Exception:
            holder.cleanup()
            raise
        path = str(dest)
        with self._vision_lock:
            self._vision_dirs[path] = holder
        return rows, path

    def _drain_encode_reply(self) -> None:
        """Consume the late ENC reply so the next request cannot reuse it."""
        deadline = time.time() + max(self.encode_timeout, 5.0)
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                self._stop_desynced_engine()
                return
            try:
                if self.slots > 1:
                    line = self._queue_line(self._encode_q, timeout=min(1.0, remaining))
                else:
                    line = self._readline(timeout=min(1.0, remaining))
            except TimeoutError:
                if self.proc is not None and self.proc.poll() is not None:
                    return
                continue
            if not line:
                return
            line = line.strip()
            if line.startswith("ENC OK ") or line.startswith("ENC ERR ") or line.startswith("ERR "):
                return

    def _stop_desynced_engine(self) -> None:
        with self._life_lock:
            self._restart_engine()

    def _restart_engine(self) -> None:
        with self._life_lock:
            self._restart_locked()

    def _restart_locked(self) -> None:
        self._stop_dispatcher()
        self._reap_process()
        self._stdout_q = queue.Queue()
        self._stdout_eof = False
        with self._stderr_lock:
            self._stderr_tail = []
            self._drafter_evidence = []
        self.drafter_load = []
        self._start()

    def close(self) -> None:
        self._stop_dispatcher()
        self._reap_process()
        self._drop_vision_dirs()

    def generate(self, ids: list[int], max_new: int, cancel: threading.Event,
                 embeddings: str | None = None, sampling: dict | None = None, slot: int = 0):
        self._ensure_engine()
        if len(ids) > self.max_context:
            raise EngineError(f"prompt has {len(ids)} tokens, max context is {self.max_context}")
        self.last_sampling = normalize_sampling(sampling, self.family)
        self.last_logprobs = []
        self.last_logprob_tops = []
        if self.slots > 1:
            yield from self._generate_slot(ids, max_new, cancel, embeddings, sampling, slot)
            return
        ids_text = ",".join(str(int(t)) for t in ids)
        keys = sampling_keys(sampling, self.family)
        if embeddings:
            payload = f"GENI {int(max_new)}{keys} {embeddings} {ids_text}\n"
        else:
            payload = f"GEN {int(max_new)}{keys} " + ids_text + "\n"
        with self.lock:
            try:
                self._write_stdin(payload)
            except EngineError:
                raise
            stopped = False
            finished = False
            self.last_finish = "stop"
            try:
                while True:
                    if cancel.is_set() and not stopped:
                        try:
                            self._write_stdin("STOP\n")
                        except EngineError:
                            pass
                        stopped = True
                    try:
                        line = self._readline(timeout=0.05)
                    except TimeoutError:
                        continue
                    if not line:
                        raise EngineError("engine closed during generation")
                    line = line.strip()
                    if line.startswith("P "):
                        fields = line.split()
                        if len(fields) >= 3:
                            chosen, tops = parse_logprob_fields(fields, 2)
                            self.last_logprobs.append(chosen)
                            self.last_logprob_tops.append(tops)
                        continue
                    if line.startswith("T "):
                        if not stopped:
                            yield int(line.split()[1])
                        continue
                    if line.startswith("DONE ") or line.startswith("ERR "):
                        finished = True
                        if line.startswith("ERR "):
                            raise EngineError(line[4:])
                        fields = line.split()
                        if len(fields) >= 6:
                            self.last_finish = fields[5]
                        elif stopped:
                            self.last_finish = "cancel"
                        return
            finally:
                if not finished and self.proc.stdin:
                    if not stopped:
                        try:
                            self._write_stdin("STOP\n")
                        except EngineError:
                            pass
                    while True:
                        try:
                            line = self._readline(timeout=0.05)
                        except TimeoutError:
                            if self.proc is not None and self.proc.poll() is not None:
                                break
                            continue
                        if not line or line.startswith("DONE ") or line.startswith("ERR "):
                            if line and line.startswith("DONE "):
                                fields = line.split()
                                if len(fields) >= 6:
                                    self.last_finish = fields[5]
                            break

    def _set_slot_finish(self, slot: int, finish: str) -> None:
        if 0 <= slot < len(self.slot_finish):
            self.slot_finish[slot] = finish
        self.last_finish = finish

    def _drain_generation(self, slot: int, slot_q: queue.Queue, admitted: bool) -> bool:
        """Drain this request to DONE, ERR, BADM, or BDONE. Returns admitted.

        Basalt ends an admission on ERR with no DONE or BADM, so ERR is a
        terminator here as well.
        """
        drain_q = slot_q if admitted else self._admit_q
        while True:
            try:
                line = self._queue_line(drain_q, timeout=0.05)
            except TimeoutError:
                if self.proc is not None and self.proc.poll() is not None:
                    break
                continue
            if not line:
                break
            if line.startswith("BDONE ") or line.startswith("DONE ") or line.startswith("ERR "):
                if line.startswith("BDONE "):
                    fields = line.split()
                    if len(fields) >= 4:
                        self._set_slot_finish(slot, fields[3])
                elif line.startswith("DONE "):
                    fields = line.split()
                    if len(fields) >= 6:
                        self._set_slot_finish(slot, fields[5])
                if admitted or line.startswith("DONE ") or line.startswith("ERR "):
                    if not admitted and line.startswith("DONE "):
                        # Admission still owes BADM after DONE.
                        continue
                    break
            if line.startswith("BADM "):
                parts = line.split()
                if len(parts) >= 3 and parts[2] != "0":
                    admitted = True
                    drain_q = slot_q
                    try:
                        self._write_stdin(f"BSTOP {int(slot)}\n")
                    except EngineError:
                        pass
                else:
                    break
        return admitted

    def _generate_slot(self, ids: list[int], max_new: int, cancel: threading.Event,
                       embeddings: str | None, sampling: dict | None, slot: int):
        if slot < 0 or slot >= self.slots:
            raise EngineError(f"slot {slot} is outside 0 .. {self.slots - 1}")
        ids_text = ",".join(str(int(t)) for t in ids)
        keys = sampling_keys(sampling, self.family)
        if embeddings:
            payload = f"BGENI {int(slot)} {int(max_new)}{keys} {embeddings} {ids_text}\n"
        else:
            payload = f"BGEN {int(slot)} {int(max_new)}{keys} {ids_text}\n"
        stopped = False
        slot_stopped = False
        finished = False
        admitted = False
        admission_done = False
        admission_tokens: list[int] = []
        admission_logprobs: list[float] = []
        admission_tops: list[list[tuple[int, float]]] = []
        self.slot_logprobs[slot] = []
        self.slot_logprob_tops[slot] = []
        self._set_slot_finish(slot, "stop")
        slot_q = self._slot_q[slot]
        try:
            with self._admit_lock:
                if self.trial is not None:
                    # v0.12 briefly holds the next window when another BGEN(I) is queued.
                    if self.trial.admit(slot):
                        payload = payload.replace(keys, keys + " more=1", 1)
                self._admitting = slot
                while True:
                    try:
                        self._admit_q.get_nowait()
                    except queue.Empty:
                        break
                self._write_stdin(payload)
                try:
                    while True:
                        if cancel.is_set() and not stopped:
                            try:
                                self._write_stdin("STOP\n")
                            except EngineError:
                                pass
                            stopped = True
                        try:
                            line = self._queue_line(self._admit_q, timeout=0.05)
                        except TimeoutError:
                            if self.proc is not None and self.proc.poll() is not None:
                                raise EngineError("engine closed during generation")
                            continue
                        if not line:
                            raise EngineError("engine closed during generation")
                        if line.startswith("BWAIT "):
                            self._write_stdin(payload)
                            continue
                        if line.startswith("P "):
                            fields = line.split()
                            if len(fields) >= 3:
                                chosen, tops = parse_logprob_fields(fields, 2)
                                admission_logprobs.append(chosen)
                                admission_tops.append(tops)
                            continue
                        if line.startswith("T "):
                            if not stopped:
                                admission_tokens.append(int(line.split()[1]))
                            continue
                        if line.startswith("ERR "):
                            # Basalt: the engine refused it and is idle; no DONE
                            # or BADM follows. End admission here so cleanup
                            # does not wait under _admit_lock.
                            admission_done = True
                            finished = True
                            raise EngineError(line[4:])
                        if line.startswith("DONE "):
                            fields = line.split()
                            if len(fields) >= 6:
                                self._set_slot_finish(slot, fields[5])
                            elif stopped:
                                self._set_slot_finish(slot, "cancel")
                            continue
                        if line.startswith("BADM "):
                            parts = line.split()
                            continue_slot = int(parts[2]) if len(parts) >= 3 else 0
                            admission_done = True
                            if continue_slot != 0:
                                # Basalt sets phase "slot" at BADM, before later
                                # token yields. Close after that must BSTOP this
                                # slot, not send a global STOP.
                                admitted = True
                                with self._waiter_lock:
                                    self._active_slots.add(slot)
                            else:
                                finished = True
                            break
                finally:
                    # Abort an unfinished admission while this request still
                    # owns the admit lock. Unscoped STOP is only safe here.
                    if not admission_done and self.proc is not None and self.proc.stdin:
                        if not stopped:
                            try:
                                self._write_stdin("STOP\n")
                            except EngineError:
                                pass
                            stopped = True
                        admitted = self._drain_generation(slot, slot_q, admitted=False)
                        admission_done = True
                        finished = True
                    self._admitting = None
            # Yield admission tokens only after the admit lock is released so a
            # paused consumer cannot block other slots from starting.
            self.slot_logprobs[slot] = list(admission_logprobs)
            self.slot_logprob_tops[slot] = list(admission_tops)
            for token in admission_tokens:
                if cancel.is_set():
                    stopped = True
                    break
                yield token
            if finished or not admitted:
                finished = True
                if stopped:
                    self._set_slot_finish(slot, "cancel")
                return
            # Basalt: STOP ends admission; after BADM continue the slot still
            # needs BSTOP. An admission STOP must not skip that slot stop.
            if (cancel.is_set() or stopped) and not slot_stopped:
                try:
                    self._write_stdin(f"BSTOP {int(slot)}\n")
                except EngineError:
                    pass
                slot_stopped = True
            while True:
                if cancel.is_set() and not slot_stopped:
                    try:
                        self._write_stdin(f"BSTOP {int(slot)}\n")
                    except EngineError:
                        pass
                    slot_stopped = True
                try:
                    line = self._queue_line(slot_q, timeout=0.05)
                except TimeoutError:
                    if self.proc is not None and self.proc.poll() is not None:
                        raise EngineError("engine closed during generation")
                    continue
                if not line:
                    raise EngineError("engine closed during generation")
                if line.startswith("BP "):
                    fields = line.split()
                    if len(fields) >= 4:
                        chosen, tops = parse_logprob_fields(fields, 3)
                        self.slot_logprobs[slot].append(chosen)
                        self.slot_logprob_tops[slot].append(tops)
                    continue
                if line.startswith("BT "):
                    if not slot_stopped:
                        for token in line.split()[2:]:
                            yield int(token)
                    continue
                if line.startswith("ERR "):
                    finished = True
                    raise EngineError(line[4:])
                if line.startswith("BDONE "):
                    finished = True
                    fields = line.split()
                    if len(fields) >= 4:
                        self._set_slot_finish(slot, fields[3])
                    elif slot_stopped or stopped:
                        self._set_slot_finish(slot, "cancel")
                    return
        finally:
            with self._waiter_lock:
                self._active_slots.discard(slot)
            # After the admit lock is released, stop only this slot. A global
            # STOP or _admit_q drain would hit the next request in admission.
            if admitted and not finished and self.proc is not None and self.proc.stdin:
                if not slot_stopped:
                    try:
                        self._write_stdin(f"BSTOP {int(slot)}\n")
                    except EngineError:
                        pass
                self._drain_generation(slot, slot_q, admitted=True)
