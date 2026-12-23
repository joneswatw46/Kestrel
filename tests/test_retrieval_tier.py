from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_resident_eviction as fixtures
from retrieval_fixture import retrieval_prompt
from retrieval_tier import check_tier


class TestRetrievalTier(unittest.TestCase):
    def test_bounded_stdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompt_path = Path(tmp) / "prompt.txt"
            out_path = Path(tmp) / "stdout.txt"
            log_path = Path(tmp) / "retrieval.log"

            raw, answer = retrieval_prompt(8190, 0, 0)
            prompt_path.write_bytes(raw)

            log_path.write_bytes(
                fixtures.Eviction.capture(
                    8191, 512, 42731520, 112486564, 268402688
                ).replace(b"token=0 ", f"token={answer} ".encode())
            )
            out_path.write_bytes(
                f"{answer} 1\n".encode() + b"X" * 4096
            )

            reads = []
            original_open = Path.open

            class _OutputProxy:
                def __init__(self, stream):
                    self._stream = stream

                def __enter__(self):
                    self._stream.__enter__()
                    return self

                def __exit__(self, exc_type, exc_value, traceback):
                    return self._stream.__exit__(
                        exc_type, exc_value, traceback
                    )

                def read(self, size=-1):
                    if not (0 < size <= 128):
                        raise AssertionError(
                            f"expected bounded read, got {size}"
                        )
                    reads.append(size)
                    return self._stream.read(size)

                def fileno(self):
                    return self._stream.fileno()

            def guarded_open(path_obj, *args, **kwargs):
                stream = original_open(path_obj, *args, **kwargs)
                if path_obj == out_path:
                    return _OutputProxy(stream)
                return stream

            capture = (0, 0, 0, prompt_path, out_path, log_path)
            with patch.object(Path, "open", new=guarded_open):
                with self.assertRaisesRegex(
                    ValueError, "extra bytes after LF"
                ):
                    check_tier(8190, [capture])

            self.assertTrue(reads)
            self.assertTrue(
                all(0 < size <= 128 for size in reads)
            )

    def test_minimal_log_limit_preserves_first_counter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, cases = self._tier_8k(root)
            out, log = root / 'reset.out', root / 'reset.err'
            out.write_bytes(b'6309\ncancelled\n6309\n1046\ndone\n')
            log.write_bytes(fixtures.Eviction.capture(
                16381, 512, 42731520, 112486564, 536739848, capacity=8191
            ).replace(b'token=0 ', b'token=6309 '))
            reset = (0, 0, 0, cases[0][3], out, log)

            def audit():
                check_tier(8190, cases[::2], minimal=True, reset=reset)

            for path, scores in ((cases[0][-1], b'268402688'), (log, b'536739848')):
                with self.subTest(log=path.name):
                    raw = path.read_bytes()
                    path.write_bytes(raw.replace(scores, b'0') + b'X' * 131072)
                    with self.assertRaisesRegex(ValueError, 'scores expected=' + scores.decode()):
                        audit()
                    # A valid log exactly filling the read buffer must not
                    # hide trailing data, even with a padded decimal clock.
                    boundary = raw.replace(b'elapsed_ms=', b'elapsed_ms=' + b'0' * (65536 - len(raw)))
                    path.write_bytes(boundary)
                    audit()
                    path.write_bytes(boundary.replace(b'elapsed_ms=', b'elapsed_ms=0') + b'X')
                    with self.assertRaisesRegex(ValueError, 'oversized'):
                        audit()
                path.write_bytes(raw)

    def test_tier_sub_ulp_clock_reversal(self):
        count = 32766
        captured_stderr = fixtures.Eviction.capture(
            32767, 2048, 170926080, 240779428, 4294836224
        )
        cases = []
        final_stderr_path = None
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for slot in range(3):
                for variant in range(2):
                    raw, answer = retrieval_prompt(count, slot, variant)
                    prompt_path = root / f"{slot}_{variant}.prompt"
                    stdout_path = root / f"{slot}_{variant}.stdout"
                    stderr_path = root / f"{slot}_{variant}.stderr"
                    stderr = captured_stderr.replace(
                        b"token=0 ", f"token={answer} ".encode()
                    )
                    if slot == 2 and variant == 1:
                        stderr = stderr.replace(
                            b"load_ms=5.2e+04", b"load_ms=52000.000000000001"
                        )
                        final_stderr_path = stderr_path
                    prompt_path.write_bytes(raw)
                    stdout_path.write_bytes(f"{answer} 1\n".encode())
                    stderr_path.write_bytes(stderr)
                    cases.append(
                        (slot, variant, 0, prompt_path, stdout_path, stderr_path)
                    )
            self.assertEqual(float("52000.000000000001"), float("52000"))
            with self.assertRaisesRegex(
                ValueError, r"record \(2, 1\): first token precedes load"
            ):
                check_tier(count, cases)
            data = final_stderr_path.read_bytes()
            final_stderr_path.write_bytes(
                data.replace(
                    b"elapsed_ms=52000", b"elapsed_ms=52000.000000000001"
                )
            )
            self.assertIsNone(check_tier(count, cases))

    def test_tier_cli_distinct_records(self):
        import subprocess
        import sys

        count = 8190
        cli = [sys.executable, "-B", Path(__file__).with_name("retrieval_tier.py").resolve(), str(count)]
        with tempfile.TemporaryDirectory() as tmp:
            groups = []
            for slot in range(3):
                for variant in range(2):
                    raw, answer = retrieval_prompt(count, slot, variant)
                    stem = Path(tmp) / f"{slot}_{variant}"
                    prompt_path = Path(f"{stem}.prompt")
                    out_path = Path(f"{stem}.out")
                    log_path = Path(f"{stem}.log")
                    prompt_path.write_bytes(raw)
                    out_path.write_bytes(f"{answer} 1\n".encode())
                    log_path.write_bytes(fixtures.Eviction.capture(8191,512,42731520,112486564,268402688).replace(b"token=0 ", f"token={answer} ".encode()))
                    groups.append(["--capture", str(slot), str(variant), "0", str(prompt_path), str(out_path), str(log_path)])
            bad = subprocess.run(cli + [arg for group in groups[:-1] + groups[:1] for arg in group], capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout, b"")
            self.assertIn(b"unexpected or repeated record (0, 0)", bad.stderr)
            retry = subprocess.run(cli + [arg for group in reversed(groups) for arg in group], capture_output=True)
            self.assertEqual(retry.returncode, 0)
            self.assertEqual(retry.stderr, b"")
            self.assertEqual(retry.stdout, b"PASS retrieval inputs and answers count=8190 cases=6\n")

    @staticmethod
    def _tier_8k(root):
        import sys

        cli = [sys.executable, '-B', Path(__file__).with_name('retrieval_tier.py'), '8190']
        greedy = fixtures.Eviction.capture(8191, 512, 42731520, 112486564, 268402688)
        cases = []
        for slot in range(3):
            for variant in range(2):
                raw, answer = retrieval_prompt(8190, slot, variant)
                stem = root / f'{slot}-{variant}'
                prompt, out, log = (stem.with_suffix(ext) for ext in ('.prompt', '.out', '.err'))
                prompt.write_bytes(raw)
                out.write_bytes(f'{answer} {1046 + slot}\n'.encode())
                log.write_bytes(greedy.replace(b'token=0 ', f'token={answer} '.encode()))
                cases.append((slot, variant, 0, prompt, out, log))
                cli.extend(['--capture', str(slot), str(variant), '0', prompt, out, log])
        return cli, cases

    def test_tier_reset_uses_exact_greedy_pair(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli, cases = self._tier_8k(root)

            step, log = root / 'reset.out', root / 'reset.err'
            step.write_bytes(b'6309\ncancelled\n6309\n1046\ndone\n')
            stderr = fixtures.Eviction.capture(16381, 512, 42731520, 112486564, 536739848,
                                               capacity=8191).replace(b'token=0 ', b'token=6309 ')
            log.write_bytes(stderr)
            reset = (0, 0, 0, cases[0][3], step, log)

            def rotated():
                yield from reversed(cases)
                # Greedy results can move after the six checks. Never reopen
                # the path to obtain a different oracle for reset.
                cases[0][4].rename(root / 'saved.out')

            self.assertIsNone(check_tier(8190, rotated(), reset=reset))
            (root / 'saved.out').rename(cases[0][4])
            # (1, 1) also predicts red, but has a different prompt and second token.
            for bad, reason in (
                    ((1, 1, *reset[2:]), 'prompt digest mismatch'),
                    ((1, 1, 0, cases[3][3], step, log), "line=4 expected=b'1047'"),
                    ((False, 0, *reset[2:]), 'unexpected reset record'),
                    ((0, 0, 1, reset[3], root / 'absent', log), 'resident exit 1'),
                    ((*reset[:4], cases[0][4], log), 'capture file reused')):
                with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                    check_tier(8190, cases, reset=bad)
            with self.assertRaisesRegex(ValueError, 'missing records'):
                check_tier(8190, cases[:-1], reset=(5, 0, *reset[2:]))

            option = ['--reset', '0', '0', '0', reset[3], step, log]
            for args in (cli + option * 2, cli[:4] + ['--manifest'] + option):
                bad = subprocess.run(args, capture_output=True)
                self.assertEqual(bad.returncode, 2)
                self.assertEqual(bad.stdout, b'')
                self.assertIn(b'supply --reset once with --capture only', bad.stderr)
            log.write_bytes(stderr.replace(b'workspace=112486564', b'workspace=112486565'))
            bad = subprocess.run(cli + option, capture_output=True)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(bad.stdout, b'')
            self.assertIn(b'reset record (0, 0): resident layout mismatch', bad.stderr)
            log.write_bytes(stderr)
            retry = subprocess.run(cli + option, capture_output=True)
            self.assertEqual(retry.returncode, 0, retry.stderr)
            self.assertEqual(retry.stdout, b'PASS retrieval inputs and answers count=8190 cases=6\n'
                                           b'PASS retrieval reset slot=0 variant=0\n')

    def test_minimal_requires_three_originals_and_binds_reset(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli, cases = self._tier_8k(root)
            command = cli[:4]
            minimal = command + ['--minimal']
            first, rotated, middle, _, last, _ = [
                ['--capture', str(s), str(v), str(code), *paths] for s, v, code, *paths in cases
            ]
            captures = last + first + middle
            retry = root / 'replay'
            retry.mkdir()
            out, log = retry / '0-0.out', retry / '0-0.err'
            out.write_bytes(b'6309\ncancelled\n6309\n1046\ndone\n')
            log.write_bytes(fixtures.Eviction.capture(
                16381, 512, 42731520, 112486564, 536739848, capacity=8191
            ).replace(b'token=0 ', b'token=6309 '))
            reset = ['--reset', '0', '0', '0', cases[0][3], out, log]
            good = subprocess.run(minimal + captures + reset, capture_output=True)
            self.assertEqual(good.returncode, 0, good.stderr)
            self.assertEqual(good.stdout, b'PASS retrieval inputs and answers count=8190 cases=3 '
                                          b'scope=minimal slots=0,1,2 variant=0\n'
                                          b'PASS retrieval reset slot=0 variant=0\n')
            for args, reason in (
                    (command + captures, b'missing records [(0, 1), (1, 1), (2, 1)]'),
                    (minimal + first + last, b'missing records [(1, 0)]'),
                    (minimal + first + last + first, b'unexpected or repeated record (0, 0)'),
                    (minimal + rotated + middle + last, b'unexpected or repeated record (0, 1)'),
                    (minimal + captures + rotated, b'unexpected or repeated record (0, 1)'),
                    (minimal + captures + ['--reset', '0', '1', *reset[3:]],
                     b'unexpected reset record (0, 1)'),
                    (minimal + first + last + ['--capture', '0_1', *middle[2:]] + reset,
                     b"unexpected or repeated record ('0_1', 0)"),
                    (minimal + captures + ['--reset', '0', '0_0', *reset[3:]],
                     b"unexpected reset record (0, '0_0')"),
                    (minimal + first[:3] + ['-9'] + first[4:] + middle + last
                     + ['--reset', '0_0', *reset[2:]] + reset,
                     b'record (0, 0): resident exit -9 (duplicate evidence for --reset)'),
                    (minimal + captures + reset[:3] + ['0_0'] + reset[4:],
                     b"reset record (0, 0): resident exit '0_0'"),
                    (minimal + first[:3] + ['-9'] + first[4:] + middle + last
                     + reset[:3] + ['0_0'] + reset[4:], b'record (0, 0): resident exit -9'),
                    (minimal + first[:3] + ['17'] + first[4:] + rotated, b'resident exit 17')):
                with self.subTest(reason=reason):
                    result = subprocess.run(args, capture_output=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, b'')
                    self.assertIn(reason, result.stderr)

    def test_tier_step_uses_independent_captures_and_first_failure(self):
        import subprocess

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cli, cases = self._tier_8k(root)
            prompt, _, greedy_log = cases[0][3:]
            done, done_log = root / 'done.out', root / 'done.err'
            cancel, cancel_log = root / 'cancel.out', root / 'cancel.err'
            done.write_bytes(b'6309\n1046\ndone\n')
            done_log.write_bytes(greedy_log.read_bytes())
            cancel.write_bytes(b'6309\ncancelled\n')
            cancel_log.write_bytes(fixtures.Eviction.capture(
                8190, 512, 42731520, 112486564, 268337160, capacity=8191
            ).replace(b'token=0 ', b'token=6309 '))
            link = root / 'alias'
            link.symlink_to(greedy_log)
            step = ['--step', '0', '0', '0', prompt, done, done_log, '0', prompt, cancel, cancel_log]
            reset = ['--reset', '0', '0', '137', prompt, root / 'missing', root / 'missing']
            # Same first answer at (1, 1), but neither the prompt nor second ID matches.
            rotated = cases[3][3]
            wrong_pair = ['--step', '1', '1', '0', rotated, done, done_log, 'bad', rotated, cancel, cancel_log]
            for args, reason in (
                    (cli + step * 2, b'supply --step once'),
                    (cli + step * 2 + reset, b'supply --step once'),
                    (cli + reset + step * 2,
                     b'reset record (0, 0): resident exit 137 (duplicate evidence for --step)'),
                    (cli + reset * 2 + step * 2,
                     b'reset record (0, 0): resident exit 137 (duplicate evidence for --reset)'),
                    (cli + wrong_pair + reset * 2, b"done output line=2 expected=b'1047'"),
                    (cli[:4] + ['--manifest'] + step, b'supply --step once'),
                    (cli + step[:6] + [link] + step[7:], b'capture file reused'),
                    (cli + step[:3] + ['137', root / 'missing'] + step[5:] + reset * 2,
                     b'done record (0, 0): resident exit 137 (duplicate evidence for --reset)'),
                    (cli + step[:7] + ['unknown', rotated] + step[9:] + reset,
                     b"cancel record (0, 0): resident exit 'unknown'"),
                    (cli + step[:8] + [rotated] + step[9:], b'cancel record (0, 0): prompt digest mismatch'),
                    (cli + step[:-1] + [done_log], b'capture file reused'),
                    (cli + wrong_pair + reset, b"done output line=2 expected=b'1047'"),
                    (cli + reset + wrong_pair, b'reset record (0, 0): resident exit 137')):
                with self.subTest(reason=reason):
                    result = subprocess.run(args, capture_output=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, b'')
                    self.assertIn(reason, result.stderr)
            result = subprocess.run(cli + step, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, b'PASS retrieval inputs and answers count=8190 cases=6\n'
                                            b'PASS retrieval step slot=0 variant=0\n')

            cases[0][4].write_bytes(b'18677 1046\n')
            result = subprocess.run(cli + reset * 2, capture_output=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b'')
            self.assertIn(b'record (0, 0): expected=6309 got=18677 (duplicate evidence for --reset)',
                          result.stderr)

    def test_cli_bad_exit_keeps_first_difference(self):
        import subprocess
        import sys

        cli = Path(__file__).with_name("retrieval_tier.py").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            prompt = Path(tmp) / "prompt"
            prompt.write_bytes(retrieval_prompt(8190, 2, 1)[0])
            for slot, variant, expected in (
                    ("3", "bad", b"unexpected or repeated record (3, 'bad')"),
                    ("bad", "1", b"unexpected or repeated record ('bad', 1)"),
                    ("3", "1", b"unexpected or repeated record (3, 1)"),
                    ("0", "1", b"record (0, 1): prompt digest mismatch"),
                    ("2", "1", b"record (2, 1): resident exit 'unknown'")):
                with self.subTest(slot=slot, variant=variant):
                    result = subprocess.run(
                        [sys.executable, "-B", cli, "8190", "--capture", slot, variant,
                         "unknown", prompt, "missing.out", "missing.err"],
                        cwd=tmp, capture_output=True)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, b"")
                    self.assertIn(expected, result.stderr)

    def test_cli_earlier_wrong_answer_before_bad_coordinates(self):
        import subprocess
        import sys

        count = 8190
        cli = Path(__file__).with_name("retrieval_tier.py").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prompt_path = tmp_path / "prompt"
            output_path = tmp_path / "output"
            log_path = tmp_path / "missing.log"

            raw, answer = retrieval_prompt(count, 0, 0)
            _, wrong_answer = retrieval_prompt(count, 0, 1)
            prompt_path.write_bytes(raw)
            output_path.write_bytes(f"{wrong_answer} broken\n".encode())

            bad_slot = "bad-slot"
            bad_variant = "bad-variant"
            bad_exit = "bad-exit"
            command = [
                sys.executable, "-B", str(cli), str(count),
                "--capture", "0", "0", "0",
                str(prompt_path), str(output_path), str(log_path),
                "--capture", bad_slot, bad_variant, bad_exit,
                str(prompt_path), str(output_path), str(log_path),
            ]

            earlier = subprocess.run(command, capture_output=True)
            self.assertEqual(earlier.returncode, 2)
            self.assertEqual(earlier.stdout, b"")
            self.assertIn(
                f"record (0, 0): expected={answer} got={wrong_answer}".encode(),
                earlier.stderr,
            )

            output_path.write_bytes(f"{answer} 1\n".encode())
            log_path.write_bytes(
                fixtures.Eviction.capture(
                    8191, 512, 42731520, 112486564, 268402688
                ).replace(b"token=0 ", f"token={answer} ".encode())
            )

            later = subprocess.run(command, capture_output=True)
            self.assertEqual(later.returncode, 2)
            self.assertEqual(later.stdout, b"")
            self.assertIn(
                f"unexpected or repeated record ({bad_slot!r}, {bad_variant!r})".encode(),
                later.stderr,
            )

    def test_same_tier_weight_bytes(self):
        count = 8190
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base_log = fixtures.Eviction.capture(8191, 512, 42731520, 112486564, 268402688)
            cases = []
            err_paths = []
            for slot in range(3):
                for variant in range(2):
                    raw, answer = retrieval_prompt(count, slot, variant)
                    stem = f"{slot}_{variant}"
                    prompt_path = root / f"{stem}.prompt"
                    out_path = root / f"{stem}.out"
                    err_path = root / f"{stem}.err"
                    prompt_path.write_bytes(raw)
                    out_path.write_bytes(f"{answer} 1\n".encode())
                    err_path.write_bytes(
                        base_log.replace(b"token=0 ", f"token={answer} ".encode())
                    )
                    cases.append((slot, variant, 0, prompt_path, out_path, err_path))
                    err_paths.append(err_path)

            self.assertIsNone(check_tier(count, cases))

            last_err_path = err_paths[-1]
            original_last_log = last_err_path.read_bytes()
            last_err_path.write_bytes(
                original_last_log.replace(
                    b"bytes=63283852200 ", b"bytes=63283852202 "
                )
            )
            with self.assertRaisesRegex(
                ValueError, r"record \(2, 1\): resident layout mismatch"
            ):
                check_tier(count, cases)
            last_err_path.write_bytes(original_last_log)

            for i, err_path in enumerate(err_paths):
                err_path.write_bytes(
                    err_path.read_bytes().replace(
                        b"free_after=268435456 ",
                        f"free_after={268435456+i} ".encode(),
                    )
                )
            self.assertIsNone(check_tier(count, reversed(cases)))

    def test_manifest_cli(self):
        import hashlib
        import subprocess
        import sys

        script = str(Path(__file__).with_name("retrieval_tier.py").resolve())
        expected_by_variant = (
            (6309, 16080, 18677),
            (18677, 6309, 16080),
        )
        for count in (8190, 32766, 131070, 262142):
            expected_lines = []
            for slot in range(3):
                for variant in range(2):
                    raw_bytes, _ = retrieval_prompt(count, slot, variant)
                    digest = hashlib.sha256(raw_bytes).hexdigest()
                    answer_id = expected_by_variant[variant][slot]
                    expected_lines.append(
                        f"{slot} {variant} {digest} {answer_id}\n".encode("ascii")
                    )
            result = subprocess.run(
                [sys.executable, "-B", script, str(count), "--manifest"],
                capture_output=True,
                timeout=20,
            )
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stderr, b"")
            self.assertEqual(result.stdout, b"".join(expected_lines))
            minimal = subprocess.run(
                [sys.executable, "-B", script, str(count), "--minimal", "--manifest"],
                capture_output=True, timeout=20,
            )
            self.assertEqual(minimal.returncode, 0, minimal.stderr)
            self.assertEqual(minimal.stdout, b"".join(expected_lines[::2]))

    def test_32k_pinned_tier_manifest(self):
        # Pin actual b422c14 Nano 32K retrieval manifest serialization.
        import hashlib
        from retrieval_fixture import retrieval_manifest

        payload = "".join(
            f"{slot} {variant} {digest} {answer}\n"
            for slot, variant, digest, answer in retrieval_manifest(32766)
        ).encode("ascii")

        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "9c96fac9b944320b6e61acedef09f65f88ff09518e51f27ae74d13f44c4792e1",
        )

    def test_frozen_manifest(self):
        import hashlib
        from retrieval_fixture import retrieval_manifest

        variant0_answers = (6309, 16080, 18677)
        variant1_answers = (18677, 6309, 16080)

        for count in (8190, 32766, 131070, 262142):
            expected = []
            digests = []
            for slot in range(3):
                for variant in range(2):
                    raw_bytes, _ = retrieval_prompt(count, slot, variant)
                    digest = hashlib.sha256(raw_bytes).hexdigest()
                    answer = variant0_answers[slot] if variant == 0 else variant1_answers[slot]
                    expected.append((slot, variant, digest, answer))
                    digests.append(digest)
            self.assertEqual(retrieval_manifest(count), tuple(expected))
            self.assertEqual(len(set(digests)), 6)

    def test_128k_counter_wrap_retry(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            cases = []
            for slot in range(3):
                for variant in range(2):
                    prompt_bytes, answer_int = retrieval_prompt(131070, slot, variant)
                    prompt_path = tmp_path / f"prompt_{slot}_{variant}.bin"
                    out_path = tmp_path / f"stdout_{slot}_{variant}.bin"
                    err_path = tmp_path / f"stderr_{slot}_{variant}.bin"
                    prompt_path.write_bytes(prompt_bytes)
                    out_path.write_bytes(f"{answer_int} 1\n".encode())
                    err_bytes = fixtures.Eviction.capture(
                        131071, 8192, 683704320, 753950884, 68718952448
                    ).replace(
                        b"token=0 ", f"token={answer_int} ".encode()
                    )
                    err_path.write_bytes(err_bytes)
                    cases.append(
                        (slot, variant, 0, prompt_path, out_path, err_path)
                    )

            self.assertIsNone(check_tier(131070, iter(cases)))

            target_err_path = cases[2][5]
            correct_err_bytes = target_err_path.read_bytes()
            wrapped_score = str(68718952448 % 2**32).encode()
            target_err_path.write_bytes(
                correct_err_bytes.replace(b"68718952448", wrapped_score)
            )

            with self.assertRaises(ValueError) as raised:
                check_tier(131070, iter(cases))
            self.assertEqual(
                str(raised.exception),
                "record (1, 0): resident_index_ranked scores expected="
                "68718952448 got=b'4294443008'",
            )

            target_err_path.write_bytes(correct_err_bytes)
            self.assertIsNone(check_tier(131070, iter(cases)))

    def test_256k_late_answer_retry(self):
        count = 262142
        cases = []
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_log = fixtures.Eviction.capture(
                262143, 16384, 1367408640, 1438179492, 274876858368
            )
            for slot in range(3):
                for variant in range(2):
                    prompt, answer = retrieval_prompt(count, slot, variant)
                    token = (
                        2 if answer != 2 else 3
                    ) if (slot, variant) == (0, 0) else answer
                    prompt_path = root / f"prompt_{slot}_{variant}.bin"
                    output_path = root / f"output_{slot}_{variant}.txt"
                    log_path = root / f"log_{slot}_{variant}.txt"
                    output_bytes = f"{token} 1\n".encode()
                    captured = base_log.replace(
                        b"token=0 ", f"token={token} ".encode()
                    )
                    prompt_path.write_bytes(prompt)
                    output_path.write_bytes(output_bytes)
                    log_path.write_bytes(captured)
                    cases.append(
                        (slot, variant, 0, prompt_path, output_path, log_path)
                    )
                    if (slot, variant) == (0, 0):
                        answer0 = answer
                        token0 = token
                        output0 = output_path
                        log0 = log_path
                        correct_output0 = f"{answer0} 1\n".encode()
                        correct_log0 = base_log.replace(
                            b"token=0 ", f"token={answer0} ".encode()
                        )
            with self.assertRaises(ValueError) as cm:
                check_tier(count, iter(reversed(cases)))
            self.assertEqual(
                str(cm.exception),
                f"record (0, 0): expected={answer0} got={token0}",
            )
            output0.write_bytes(correct_output0)
            log0.write_bytes(correct_log0)
            self.assertIsNone(check_tier(count, iter(reversed(cases))))

    def test_late_counter_retry(self):
        count = 32766
        cases = []
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for slot in range(3):
                for variant in range(2):
                    prompt, answer = retrieval_prompt(count, slot, variant)
                    p = root / f"prompt_{slot}_{variant}.bin"
                    out = root / f"out_{slot}_{variant}.txt"
                    err = root / f"err_{slot}_{variant}.txt"
                    p.write_bytes(prompt)
                    out.write_bytes(f"{answer} 1\n".encode())
                    captured = fixtures.Eviction.capture(
                        32767, 2048, 170926080, 240779428, 4294836224
                    ).replace(b"token=0 ", f"token={answer} ".encode())
                    err.write_bytes(captured)
                    cases.append((slot, variant, 0, p, out, err))
            last_err = cases[-1][5]
            original_err = last_err.read_bytes()
            last_err.write_bytes(
                original_err.replace(b"4294836224", b"4294836223")
            )
            with self.assertRaises(ValueError) as cm:
                check_tier(count, cases)
            self.assertEqual(
                str(cm.exception),
                "record (2, 1): resident_index_ranked scores expected=4294836224 got=b'4294836223'",
            )
            # A complete counter without its delimiter is the first mismatch,
            # before any missing record that would have followed it.
            for marker in (b"resident_selected", b"resident_index_ranked",
                           b"resident_index_verified", b"resident_index_keys"):
                end = original_err.index(b"\n", original_err.index(marker))
                last_err.write_bytes(original_err[:end])
                with self.subTest(marker=marker):
                    with self.assertRaises(ValueError) as cm:
                        check_tier(count, cases)
                    self.assertEqual(str(cm.exception),
                                     f"record (2, 1): missing LF after {marker.decode()}")
            last_err.write_bytes(original_err)
            self.assertIsNone(check_tier(count, cases))

    def test_tier(self):
        count = 8190
        base_stderr = fixtures.Eviction.capture(
            8191, 512, 42731520, 112486564, 268402688
        )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = []

            for slot in range(3):
                for variant in range(2):
                    prompt, answer = retrieval_prompt(count, slot, variant)
                    stem = f"{slot}-{variant}"
                    prompt_path = root / f"{stem}.prompt"
                    stdout_path = root / f"{stem}.stdout"
                    stderr_path = root / f"{stem}.stderr"

                    prompt_path.write_bytes(prompt)
                    stdout_path.write_bytes(f"{answer} 1\n".encode("ascii"))
                    stderr_path.write_bytes(
                        base_stderr.replace(
                            b"token=0 ", f"token={answer} ".encode("ascii")
                        )
                    )
                    cases.append(
                        (
                            slot,
                            variant,
                            0,
                            prompt_path,
                            stdout_path,
                            stderr_path,
                        )
                    )

            self.assertIsNone(check_tier(count, cases))
            self.assertIsNone(check_tier(count, list(reversed(cases))))

            for field in (4, 5):
                direct_cases = list(cases)
                direct_cases[3] = direct_cases[3][:field] + (cases[0][field],) + direct_cases[3][field + 1:]
                with self.assertRaisesRegex(ValueError, "capture file reused"):
                    check_tier(count, list(reversed(direct_cases)))

                # Rotate a capture at open time. A prior path.stat() would
                # identify the old file, even though the read reuses case 0.
                rotating = root / f"rotating-{field}"
                rotating.write_bytes(b"partial")
                replacement = root / f"replacement-{field}"
                replacement.symlink_to(cases[0][field])
                original_open = Path.open

                def rotate(path, *args, **kwargs):
                    if path == rotating:
                        replacement.replace(rotating)
                    return original_open(path, *args, **kwargs)

                rotated = list(cases)
                rotated[3] = cases[3][:field] + (rotating,) + cases[3][field + 1:]
                with patch.object(Path, "open", rotate), self.assertRaisesRegex(
                        ValueError, r"record \(1, 1\): capture file reused from \(0, 0\)"):
                    check_tier(count, rotated)

            for field, label in ((4, "stdout"), (5, "stderr")):
                hardlink_path = root / ("hardlink_" + label)
                hardlink_path.hardlink_to(cases[0][field].resolve())
                linked_cases = list(cases)
                linked_cases[3] = linked_cases[3][:field] + (hardlink_path,) + linked_cases[3][field + 1:]
                with self.assertRaisesRegex(ValueError, "capture file reused"):
                    check_tier(count, list(reversed(linked_cases)))

            for field, label in ((4, "stdout"), (5, "stderr")):
                symlink_path = root / ("symlink_" + label)
                symlink_path.symlink_to(cases[0][field].resolve())
                linked_cases = list(cases)
                linked_cases[3] = linked_cases[3][:field] + (symlink_path,) + linked_cases[3][field + 1:]
                with self.assertRaisesRegex(ValueError, "capture file reused"):
                    check_tier(count, list(reversed(linked_cases)))

            self.assertIsNone(check_tier(count, list(reversed(cases))))

            class _ZeroInt(int):
                pass

            for field_index, field_name in ((0, "slot"), (1, "variant")):
                for invalid in (False, 0.0, _ZeroInt(0)):
                    modified = list(cases)
                    original = cases[0]
                    if field_index == 0:
                        changed = (invalid,) + original[1:]
                    else:
                        changed = original[:1] + (invalid,) + original[2:]
                    modified[0] = changed
                    with self.subTest(field=field_name, invalid_type=type(invalid).__name__, invalid_value=invalid):
                        with self.assertRaises(ValueError):
                            check_tier(count, modified)

            self.assertIsNone(check_tier(count, cases))

            with self.assertRaises(ValueError):
                check_tier(count, cases[:-1])

            duplicate_replacing_record = [
                cases[0],
                cases[0],
                *cases[2:],
            ]
            with self.assertRaises(ValueError):
                check_tier(count, duplicate_replacing_record)

            with self.assertRaises(ValueError):
                check_tier(count, cases + [cases[-1]])

            nonzero_status = list(cases)
            first = nonzero_status[0]
            nonzero_status[0] = first[:2] + (1,) + first[3:]
            with self.assertRaises(ValueError):
                check_tier(count, nonzero_status)

            # A failed process may leave neither output nor a complete log.
            missing = root / "missing"
            failed = (*first[:2], 137, first[3], missing, missing)
            with self.assertRaisesRegex(ValueError, r"record \(0, 0\): resident exit 137"):
                check_tier(count, [failed])

            # Stderr is produced after the first ID. A missing or reused log
            # must not hide that prediction, but still fails a correct answer.
            for log in (missing, cases[1][5]):
                partial = (*first[:5], log)
                with self.assertRaisesRegex(ValueError, r"record \(0, 0\): (?:\[Errno|capture file reused)"):
                    check_tier(count, [cases[1], partial])
                first[4].write_bytes(b"2 ")
                with self.assertRaisesRegex(ValueError, r"record \(0, 0\): expected=6309 got=2"):
                    check_tier(count, [cases[1], partial])
                first[4].write_bytes(b"6309 1\n")
            self.assertIsNone(check_tier(count, cases))

            wrong_prompt = list(cases)
            first = wrong_prompt[0]
            wrong_prompt[0] = first[:3] + (cases[1][3],) + first[4:]
            with self.assertRaises(ValueError):
                check_tier(count, wrong_prompt)

            cases[0][4].write_bytes(b"2 1\n")
            cases[0][5].write_bytes(base_stderr.replace(b"token=0 ", b"token=2 "))
            with self.assertRaisesRegex(ValueError, r"record \(0, 0\): expected=6309 got=2"):
                check_tier(count, cases)
            # The wrong first ID was emitted before the bad score total.
            cases[0][5].write_bytes(cases[0][5].read_bytes().replace(b"268402688", b"0"))
            with self.assertRaisesRegex(ValueError, r"record \(0, 0\): expected=6309 got=2"):
                check_tier(count, cases)


if __name__ == "__main__":
    unittest.main()
