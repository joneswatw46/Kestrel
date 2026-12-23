"""Replay pinned resource budgets without running a model."""
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

from resident_eviction import check_capture, check_prompt, check_reset, check_retrieval, check_step_readers
from eviction_counter_fixture import replay_prompt, shifted_key_counts
from retrieval_fixture import retrieval_prompt


class Eviction(unittest.TestCase):
    @staticmethod
    def capture(rows=2049, pages=129, storage=10766592, workspace=80497068, scores=16801800,
                *, capacity=None):
        return (f'resident_kv format=e4m3 scale=fp32 path=selected capacity={capacity or rows} '
                f'pages={pages} bytes={storage}\n'
                f'resident_ready tensors=60861 bytes=63283852200 workspace={workspace} '
                'reserve=268435456 free_after=268435456 load_ms=5.2e+04\n'
                'resident_first token=0 elapsed_ms=52000\n'
                f'resident_selected rows {rows} calls {8 * rows}\n'
                f'resident_index_ranked rows {rows} scores {scores}\n'
                f'resident_index_verified rows {rows}\n'
                'resident_index_keys rows ' + ' '.join([str(rows)] * 8) + '\n').encode()

    def test_reserved_prediction(self):
        for fixture in ((2049, 129, 10766592, 80497068, 16801800),
                        (8191, 512, 42731520, 112486564, 268402688),
                        (32767, 2048, 170926080, 240779428, 4294836224),
                        (131071, 8192, 683704320, 753950884, 68718952448),
                        (262143, 16384, 1367408640, 1438179492, 274876858368)):
            log = self.capture(*fixture)
            self.assertEqual(check_capture(fixture[0], 0, b'0 262143\n', log), (0, 262143))
            prefix = log[:log.rindex(b'resident_index_keys rows ')]
            for slot, line in enumerate(shifted_key_counts(fixture[0])):
                first = 0 if slot == 7 else slot
                self.assertRaisesRegex(ValueError, f'resident_index_keys slot={first} ',
                                       check_capture, fixture[0], 0, b'0 262143\n', prefix + line)
            with self.assertRaises(ValueError):
                check_capture(fixture[0] + 1, 0, b'0 262143\n', log)

    def test_first_counter_difference(self):
        log = self.capture().replace(b'16801800', b'16801799')
        self.assertRaisesRegex(ValueError, 'ranked scores expected=16801800',
                               check_capture, 2049, 0, b'0 1\n', log)
        self.assertRaisesRegex(ValueError, 'selected calls expected=16392',
                               check_capture, 2049, 0, b'0 1\n', log.replace(b'16392', b'16391'))
        for extra in (b'\n', b'\x00', self.capture()):
            self.assertRaises(ValueError, check_capture, 2049, 0, b'0 1\n', self.capture() + extra)

    def test_frozen_replay_prompts(self):
        # Pin the actual LF-terminated bytes shared by greedy and step.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'prompt'
            for count, digest in (
                (2048, 'ad9477888739118ae3f46f313fcc743a5fab39ac0787c1ce22a5714800a378b4'),
                (8190, '85155f569fe981be81ae5ea9ec4dd75923b87cc966468371e588985b16fe3959'),
                (32766, 'aadf1ba2034993efe602649283d9727d7ffff7aaffc9f5e1708d214942e1734c'),
                (131070, 'e0de787154f50e697e1321b9e2ea6b04eea020c6eeef045c4a7b82708b0ce425'),
                (262142, '108c4362b4daf47d5641695ce291097e5029417d6068a17b9f92597b0f9b9a3c'),
            ):
                path.write_bytes(replay_prompt(count))
                check_prompt(count + 1, path, digest)
        for count in (True, 2048.0, 2047, 2049, 262143):
            self.assertRaises(ValueError, replay_prompt, count)

    def test_retrieval_answer_and_input(self):
        # A self-consistent output and first-token log can both be wrong.
        for slot, answer in enumerate((6309, 16080, 18677)):
            for variant, expected in enumerate((answer, (18677, 6309, 16080)[slot])):
                prompt, _ = retrieval_prompt(8190, slot, variant)
                digest = hashlib.sha256(prompt).hexdigest()
                check_retrieval(8191, slot, variant, digest, expected)
                self.assertRaisesRegex(ValueError, 'expected=', check_retrieval,
                                       8191, slot, variant, digest, 2)
                for other, rotation in (((slot + 1) % 3, variant), (slot, 1 - variant)):
                    self.assertRaisesRegex(ValueError, 'prompt', check_retrieval,
                                           8191, other, rotation, digest, expected)

    def test_reused_capture_for_same_color(self):
        import os
        from retrieval_tier import check_tier

        # A in the original and B in the rotation both expect red. The two
        # captures may have identical contents but must be independent files.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            log = self.capture(8191, 512, 42731520, 112486564, 268402688)
            captures = []
            for slot, variant in ((0, 0), (1, 1)):
                raw, answer = retrieval_prompt(8190, slot, variant)
                prompt = root / f'prompt{slot}'
                prompt.write_bytes(raw)
                out, err = root / f'out{slot}', root / f'err{slot}'
                if slot == 0:
                    out.write_bytes(f'{answer} 1\n'.encode())
                    err.write_bytes(log.replace(b'token=0 ', f'token={answer} '.encode()))
                else:
                    os.link(root / 'out0', out)
                    err.symlink_to(root / 'err0')
                captures.append((slot, variant, 0, prompt, out, err))
            with self.assertRaisesRegex(ValueError, 'capture file reused'):
                check_tier(8190, captures)
            other = root / 'independent-out'
            other.write_bytes(out.read_bytes())
            captures[1] = (1, 1, 0, prompt, other, err)
            with self.assertRaisesRegex(ValueError, 'capture file reused'):
                check_tier(8190, captures)

    def test_prompt_receipt(self):
        digest = 'ad9477888739118ae3f46f313fcc743a5fab39ac0787c1ce22a5714800a378b4'
        original = b'1 ' * 2047 + b'1\n'
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'prompt'
            path.write_bytes(original)
            check_prompt(2049, path, digest)
            self.assertRaises(ValueError, check_prompt, 2050, path, digest)
            self.assertRaises(ValueError, check_prompt, 2049, path, digest[:-1])
            for pos in (0, 1024, 2047):
                path.write_bytes(original[:2 * pos] + b'2' + original[2 * pos + 1:])
                self.assertRaisesRegex(ValueError, 'digest mismatch', check_prompt, 2049, path, digest)
            for pos, bad in ((0, b'01'), (15, b'1x'), (16, b'1234567'), (2047, b'262144')):
                raw = original[:2 * pos] + bad + original[2 * pos + 1:]
                path.write_bytes(raw)
                self.assertRaisesRegex(ValueError, f'position={pos}$', check_prompt,
                                       2049, path, hashlib.sha256(raw).hexdigest())
            for bad in (b'01', b'-1', b'262144', b'\t', b'1\r', b'1\n', b'1 ', b''):
                raw = original[:-2] + bad + b'\n'
                path.write_bytes(raw)
                self.assertRaises(ValueError, check_prompt, 2049, path, hashlib.sha256(raw).hexdigest())
            limit = b'262143 ' * 262141 + b'262143\n'
            path.write_bytes(limit)
            check_prompt(262143, path, hashlib.sha256(limit).hexdigest())
            path.write_bytes(limit + b'0')
            self.assertRaises(ValueError, check_prompt, 262143, path, hashlib.sha256(limit).hexdigest())

    def test_output(self):
        log = self.capture()
        for data in (b'0 0', b'0 0\r\n', b'1 0\n', b'0 262144\n', b'0 01\n',
                     b'0 +1\n', b'0 1\n0 1\n', b'0 1 2\n', b'0  1\n'):
            self.assertRaises(ValueError, check_capture, 2049, 0, data, log)
        self.assertRaises(ValueError, check_capture, 2049, 1, b'0 0\n', log)
        for status in (False, 0.0):
            self.assertRaises(ValueError, check_capture, 2049, status, b'0 0\n', log)

    def test_greedy_output_first_difference(self):
        log = self.capture()
        for raw, reason in ((b'0', 'missing space after index=0'),
                            (b'00 1\n', "index=0 got=b'00'"),
                            (b'0 ', "index=1 got=b''"),
                            (b'0 1', 'missing LF after index=1'),
                            (b'0 262144', "index=1 got=b'262144'"),
                            (b'0 1\n2\n', 'extra bytes after LF')):
            with self.subTest(raw=raw):
                self.assertRaisesRegex(ValueError, reason, check_capture, 2049, 0, raw, log)

    def test_cancel_then_first_eviction(self):
        ids = check_capture(2049, 0, b'0 262143\n', self.capture())
        output = b'0\ncancelled\n0\n262143\ndone\n'
        log = self.capture(4097, scores=33587208, capacity=2049)
        check_reset(2049, 0, output, log, ids)
        # A real first-token divergence affects both output and diagnostics.
        wrong_first = log.replace(b'token=0 ', b'token=11 ')
        self.assertRaisesRegex(ValueError, "line=1 expected=b'0' got=b'11'",
                               check_reset, 2049, 0, b'11' + output[1:], wrong_first, ids)
        self.assertRaisesRegex(ValueError, 'first token mismatch',
                               check_reset, 2049, 0, b'0\n', wrong_first, ids)
        for line, bad in enumerate((b'1', b'done', b'2', b'262142', b'done\r', b'extra'), 1):
            parts = output.split(b'\n')
            parts[line - 1] = bad
            self.assertRaisesRegex(ValueError, f'line={line} ', check_reset,
                                   2049, 0, b'\n'.join(parts), log, ids)
        self.assertRaises(ValueError, check_reset, 2049, 0, output[:-1], log, ids)
        self.assertRaises(ValueError, check_reset, 2049, 1, output, log, ids)
        prefix = log[:log.index(b'resident_index_keys')]
        for i, line in enumerate(shifted_key_counts(4097)):
            slot = 0 if i == 7 else i
            for raw in (line, line[:-1], line + b'partial'):
                self.assertRaisesRegex(ValueError, f'resident_index_keys slot={slot} ',
                                       check_reset, 2049, 0, output, prefix + raw, ids)
        self.assertRaisesRegex(ValueError, 'missing LF', check_reset,
                               2049, 0, output, log[:-1], ids)
        for bad in (log[:-1] + b' 4097\n', log + b'\n', log * 2):
            self.assertRaisesRegex(ValueError, 'extra', check_reset, 2049, 0, output, bad, ids)
        for old, new in ((b'33587208', str(8 * 4097 * 4098 // 2).encode()),
                         (b'32776', b'32768'), (b'2049', b'4097'),
                         (b'verified rows 4097', b'verified rows 4096'),
                         (b'4097 4097', b'4096 4098')):
            self.assertIn(old, log)
            self.assertRaises(ValueError, check_reset, 2049, 0, output,
                              log.replace(old, new, 1), ids)
        # The cumulative number of writes and scores may exceed the
        # single-slot context and 32-bit counters, respectively.
        long_log = self.capture(524285, 16384, 1367408640, 1438179492,
                                549751619592, capacity=262143)
        check_reset(262143, 0, output, long_log, ids)

    def test_reset_missing_lf_at_the_truncated_line(self):
        log = self.capture(4097, scores=33587208, capacity=2049)
        output = b'0\ncancelled\n0\n262143\ndone\n'
        end = 0
        for line, record in enumerate(output.splitlines(keepends=True), 1):
            end += len(record)
            self.assertRaisesRegex(ValueError, f'line={line} missing LF', check_reset,
                                   2049, 0, output[:end - 1], log if line > 1 else b'', (0, 262143))
        check_reset(2049, 0, output, log, (0, 262143))

    def test_greedy_first_echo_before_damaged_second_id(self):
        log = self.capture()
        for suffix in (b'', b'1', b'262144\n', b'01\n', b'1\n\n'):
            self.assertRaisesRegex(ValueError, 'first token mismatch', check_capture,
                                   2049, 0, b'12 ' + suffix, log)
            self.assertRaises(ValueError, check_capture, 2049, 0, b'0 ' + suffix, log)
        self.assertEqual(check_capture(2049, 0, b'0 1\n', log), (0, 1))

    def test_ready_failure_before_stale_or_missing_first_echo(self):
        greedy = self.capture()
        reset = self.capture(4097, scores=33587208, capacity=2049)
        for old, new, reason in (
                (b'free_after=268435456', b'free_after=268435455', 'free_after below reserve'),
                (b'free_after=268435456', b'free_after=18446744073709551615', 'byte count overflow'),
                (b'load_ms=5.2e+04', b'load_ms=0', 'invalid resident timing')):
            for echo in (b'', b'resident_first token=7 elapsed_ms=52000\n'):
                with self.subTest(new=new, echo=echo):
                    bad = greedy.replace(old, new).partition(b'resident_first')[0] + echo
                    self.assertRaisesRegex(ValueError, reason, check_capture, 2049, 0, b'0 1\n', bad)
                    bad = reset.replace(old, new).partition(b'resident_first')[0] + echo
                    self.assertRaisesRegex(ValueError, reason, check_reset, 2049, 0,
                                           b'0\ncancelled\n0\n1\ndone\n', bad, (0, 1))

    def test_retrieval_first_answer_before_damaged_second_id(self):
        prompt, _ = retrieval_prompt(8190, 0, 0)
        digest = hashlib.sha256(prompt).hexdigest()
        log = self.capture(8191, 512, 42731520, 112486564, 268402688)
        log = log.replace(b'token=0 ', b'token=6309 ')

        def verify(first):
            check_retrieval(8191, 0, 0, digest, first)

        for suffix in (b'', b'1', b'262144\n', b'01\n', b'1\n\n', b'1 3\n'):
            self.assertRaisesRegex(ValueError, 'expected=6309 got=2', check_capture,
                                   8191, 0, b'2 ' + suffix, log, verify_first=verify)
            self.assertRaises(ValueError, check_capture,
                              8191, 0, b'6309 ' + suffix, log, verify_first=verify)

        # Without a valid, space-terminated first ID there is no answer to compare.
        for raw in (b'2', b'2\n', b'02 1\n', b'262144 1\n', b' 1\n'):
            self.assertRaises(ValueError, check_capture, 8191, 0, raw, log, verify_first=self.fail)

    def test_step_first_prediction_precedes_stderr(self):
        rows, ids = 8191, (6309, 1046)
        for mode, remainder in (("done", b"1046\ndone\n"), ("cancel", b"cancelled\n")):
            with self.subTest(mode=mode):
                def read_stdout():
                    return b"18677\n" + remainder
                def read_stderr():
                    self.fail("stderr reader invoked")

                with self.assertRaises(ValueError) as cm:
                    check_step_readers(rows, 0, read_stdout, read_stderr, ids, mode)
                expected_text = f"{mode} output line=1 expected=b'6309' got=b'18677'"
                self.assertEqual(str(cm.exception), expected_text)

                with self.assertRaises(ValueError) as cm:
                    check_step_readers(
                        rows, 7,
                        lambda: self.fail("stdout reader invoked"),
                        lambda: self.fail("stderr reader invoked"),
                        ids, mode,
                    )
                self.assertEqual(str(cm.exception), "resident exit 7")

    def test_reset_reader_order(self):
        from resident_eviction import check_reset_readers

        events = []
        stdout_data = b""
        stderr_data = b""

        def read_stdout():
            events.append("stdout")
            return stdout_data

        def read_stderr():
            events.append("stderr")
            return stderr_data

        valid_ids = (0, 262143)
        valid_stdout = b"0\ncancelled\n0\n262143\ndone\n"
        valid_stderr = self.capture(4097, scores=33587208, capacity=2049)

        events.clear()
        stdout_data = valid_stdout
        stderr_data = valid_stderr
        with self.assertRaisesRegex(ValueError, "resident exit 137"):
            check_reset_readers(2049, 137, read_stdout, read_stderr, valid_ids)
        self.assertEqual(events, [])

        events.clear()
        stdout_data = valid_stdout
        stderr_data = valid_stderr
        with self.assertRaisesRegex(ValueError, "invalid reset greedy ID index=1"):
            check_reset_readers(2049, 0, read_stdout, read_stderr, (0, True))
        self.assertEqual(events, [])

        events.clear()
        stdout_data = b"1\n"
        stderr_data = valid_stderr
        with self.assertRaisesRegex(ValueError, "reset output line=1"):
            check_reset_readers(2049, 0, read_stdout, read_stderr, valid_ids)
        self.assertEqual(events, ["stdout"])

        events.clear()
        stdout_data = b"0\nbad\n"
        stderr_data = valid_stderr
        with self.assertRaisesRegex(ValueError, "reset output line=2"):
            check_reset_readers(2049, 0, read_stdout, read_stderr, valid_ids)
        self.assertEqual(events, ["stdout", "stderr"])

        events.clear()
        stdout_data = valid_stdout
        stderr_data = valid_stderr
        check_reset_readers(2049, 0, read_stdout, read_stderr, valid_ids)
        self.assertEqual(events, ["stdout", "stderr"])

    def test_reset_oracle_ids(self):
        log = self.capture(4097, scores=33587208, capacity=2049)
        for bad in (-1, 262144, True, 1.0, '01'):
            for first, second in ((bad, 0), (0, bad)):
                # The stepped output and first-token receipt agree, but the
                # supplied oracle must still be a pair of Nano token IDs.
                output = f'{first}\ncancelled\n{first}\n{second}\ndone\n'.encode()
                matched = log.replace(b'token=0 ', f'token={first} '.encode())
                self.assertRaisesRegex(ValueError, 'reset greedy ID', check_reset,
                                       2049, 0, output, matched, (first, second))
        for pair in ((), (0,), (0, 1, 2), None, b'01', {0, 1}):
            self.assertRaisesRegex(ValueError, 'reset greedy ID', check_reset,
                                   2049, 0, b'', log, pair)

    def test_32k_reset_score_wrap_retry(self):
        log = self.capture(
            65533, 2048, 170926080, 240779428, 8589410312, capacity=32767
        ).replace(b"token=0 ", b"token=6309 ")
        reset = b"6309\ncancelled\n6309\n1046\ndone\n"
        bad_log = log.replace(b"scores 8589410312\n", b"scores 4294443016\n")
        msg = "reset resident_index_ranked scores expected=8589410312 got=b'4294443016'"
        with self.assertRaises(ValueError) as cm:
            check_reset(32767, 0, reset, bad_log, (6309,1046))
        self.assertEqual(str(cm.exception), msg)
        self.assertIsNone(check_reset(32767, 0, reset, log, (6309,1046)))

    def test_reset_first_counter_difference(self):
        output = b'0\ncancelled\n0\n262143\ndone\n'
        for rows, log in (
            (2049, self.capture(4097, scores=33587208, capacity=2049)),
            (262143, self.capture(524285, 16384, 1367408640, 1438179492,
                                 549751619592, capacity=262143)),
        ):
            # Corrupt all remaining counters and omit the final LF. Report
            # the first bad field even if a second field on that line fails.
            for marker, name in (('resident_selected', 'rows'), ('resident_selected', 'calls'),
                                 ('resident_index_ranked', 'rows'), ('resident_index_ranked', 'scores'),
                                 ('resident_index_verified', 'rows')):
                start = log.index(marker.encode())
                pos = log.index(name.encode() + b' ', start) + len(name) + 1
                wanted = log[pos:].split()[0].decode()
                damaged = log[:pos] + re.sub(rb'[0-9]+', b'0', log[pos:].partition(b'\n')[0])
                self.assertRaisesRegex(ValueError, f"reset {marker} {name} expected={wanted} got=b'0'",
                                       check_reset, rows, 0, output, damaged, (0, 262143))
            check_reset(rows, 0, output, log, (0, 262143))

    def test_cli_retrieval_record_before_output(self):
        # Both records predict red. A valid digest for the wrong record
        # must be caught before a missing or partial prediction is parsed.
        prompt, red = retrieval_prompt(8190, 0, 0)
        self.assertEqual(red, retrieval_prompt(8190, 1, 1)[1])
        cli = Path(__file__).resolve().with_name('resident_eviction.py')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'prompt').write_bytes(prompt)

            def audit(code, slot, variant):
                return subprocess.run(
                    [sys.executable, '-B', cli, '8191', str(code), 'out', 'log',
                     '--prompt', 'prompt', '--prompt-sha256', hashlib.sha256(prompt).hexdigest(),
                     '--retrieval', str(slot), str(variant)], cwd=root, capture_output=True)

            for code, raw in (('unknown', None), (137, None), (0, None),
                              (0, b''), (0, b'6309'), (0, b'6309 1\n')):
                with self.subTest(code=code, raw=raw):
                    if raw is not None:
                        (root / 'out').write_bytes(raw)
                    result = audit(code, 1, 1)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, b'')
                    self.assertIn(b'retrieval prompt does not match', result.stderr)
            self.assertIn(b"resident exit 'unknown'", audit('unknown', 0, 0).stderr)
            (root / 'prompt').write_bytes(retrieval_prompt(8190, 1, 1)[0])
            self.assertIn(b'prompt digest mismatch', audit('unknown', 0, 0).stderr)
            (root / 'prompt').write_bytes(prompt)
            self.assertIn(b'resident exit 137', audit(137, 0, 0).stderr)
            log = self.capture(8191, 512, 42731520, 112486564, 268402688)
            (root / 'log').write_bytes(log.replace(b'token=0 ', b'token=6309 '))
            result = audit(0, 0, 0)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b'PASS retrieval slot=0 variant=0 first=6309', result.stdout)
            for slot, variant in (('0_0', 0), (0, '0_0')):
                with self.subTest(slot=slot, variant=variant):
                    bad = audit(0, slot, variant)
                    self.assertEqual(bad.returncode, 2)
                    self.assertEqual(bad.stdout, b'')
                    self.assertIn(b'0_0', bad.stderr)

    def test_cli_does_not_replace_failed_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prompt, answer = retrieval_prompt(8190, 0, 0)
            (root / 'prompt').write_bytes(prompt)
            (root / 'out').write_bytes(f'{answer} 1\n'.encode())
            (root / 'step').write_bytes(f'{answer}\ncancelled\n{answer}\n1\ndone\n'.encode())
            for name, rows, scores in (('log', 8191, 268402688), ('retry', 16381, 536739848)):
                log = self.capture(rows, 512, 42731520, 112486564, scores, capacity=8191)
                (root / name).write_bytes(log.replace(b'token=0 ', f'token={answer} '.encode()))
            cli = Path(__file__).resolve().with_name('resident_eviction.py')

            def audit(*prefix, reset_code='0'):
                return subprocess.run(
                    [sys.executable, '-B', cli, '8191', '0', 'out', 'log', *prefix,
                     '--prompt', 'prompt', '--prompt-sha256', hashlib.sha256(prompt).hexdigest(),
                     '--retrieval', '0', '0', '--reset', reset_code, 'step', 'retry'],
                    cwd=root, capture_output=True)

            valid = audit()
            self.assertEqual(valid.returncode, 0, valid.stderr)
            self.assertIn(b'PASS selected reset', valid.stdout)
            self.assertIn(b"resident exit 'unknown'", audit(reset_code='unknown').stderr)
            mislabeled = audit(reset_code='0_0')
            self.assertEqual(mislabeled.returncode, 2)
            self.assertEqual(mislabeled.stdout, b'')
            self.assertIn(b"resident exit '0_0'", mislabeled.stderr)
            for prefix in (('--reset', '1', 'step', 'retry'), ('--rese', '1', 'step', 'retry'),
                           ('--retrieval', '1', '0'), ('--prompt', 'out'),
                           ('--prompt-sha256', '0' * 64)):
                with self.subTest(option=prefix[0]):
                    result = audit(*prefix)
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, b'')
                    self.assertIn(b'duplicate', result.stderr)

            # A stale resident_first echo must not obscure the actual answer.
            (root / 'out').write_bytes(b'2 1\n')
            self.assertIn(b'expected=6309 got=2', audit(reset_code='unknown').stderr)
            result = audit()
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b'')
            self.assertIn(b'retrieval slot=0 variant=0 expected=6309 got=2', result.stderr)

            # Missing diagnostics must not displace an earlier wrong ID.
            (root / 'log').rename(root / 'saved')
            result = audit()
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b'')
            self.assertIn(b'retrieval slot=0 variant=0 expected=6309 got=2', result.stderr)

            (root / 'saved').rename(root / 'log')
            (root / 'out').write_bytes(f'{answer} 1\n'.encode())
            (root / 'step').write_bytes(b'2\n')
            (root / 'retry').rename(root / 'saved')
            result = audit()
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b'')
            self.assertIn(b"reset output line=1 expected=b'6309' got=b'2'", result.stderr)

    def test_cli_reset_pins_layout_not_free_memory_or_timing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'out').write_bytes(b'0 1\n')
            (root / 'log').write_bytes(self.capture())
            (root / 'step').write_bytes(b'0\ncancelled\n0\n1\ndone\n')
            reset = self.capture(4097, scores=33587208, capacity=2049)
            reset = reset.replace(b'free_after=268435456', b'free_after=536870912')
            reset = reset.replace(b'5.2e+04', b'47000').replace(b'52000', b'48000')
            cli = Path(__file__).resolve().with_name('resident_eviction.py')

            def audit(log):
                (root / 'retry').write_bytes(log)
                return subprocess.run(
                    [sys.executable, '-B', cli, '2049', '0', 'out', 'log',
                     '--reset', '0', 'step', 'retry'], cwd=root, capture_output=True)

            # Two additional bytes are within the generic alignment budget,
            # but cannot appear in a replay of this fixed checkpoint.
            result = audit(reset.replace(b'bytes=63283852200 ', b'bytes=63283852202 '))
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, b'')
            self.assertIn(b'resident layout mismatch', result.stderr)
            result = audit(reset)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(b'PASS selected reset', result.stdout)

    def test_cli_rejects_rewritten_reset_files(self):
        from contextlib import redirect_stderr, redirect_stdout
        from io import StringIO
        import os
        import runpy
        from unittest.mock import patch

        cli = Path(__file__).resolve().with_name('resident_eviction.py')
        greedy = (b'0 1\n', self.capture(32767, 2048, 170926080, 240779428, 4294836224))
        replay = (b'0\ncancelled\n0\n1\ndone\n',
                  self.capture(65533, 2048, 170926080, 240779428, 8589410312, capacity=32767))
        for index, channel in enumerate(('stdout', 'stderr')):
            with self.subTest(channel=channel), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                outputs = [root / name for name in ('out', 'log', 'retry.out', 'retry.log')]
                for path, data in zip(outputs, greedy + replay):
                    path.write_bytes(data)
                shared = outputs[index + 2]
                link = root / 'link'
                os.link(outputs[index], link)
                original_open = Path.open

                # A rotating writer replaces the retry file with a link to
                # the greedy capture and overwrites its bytes before reading.
                def rotate(path, *args, **kwargs):
                    if path == shared:
                        link.replace(shared)
                        with original_open(shared, 'wb') as stream:
                            stream.write(replay[index])
                    return original_open(path, *args, **kwargs)

                argv = [str(cli), '32767', '0', *map(str, outputs[:2]),
                        '--reset', '0', *map(str, outputs[2:])]
                out, err = StringIO(), StringIO()
                with patch.object(sys, 'argv', argv), patch.object(Path, 'open', rotate), \
                        redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as caught:
                    runpy.run_path(str(cli), run_name='__main__')
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(out.getvalue(), '')
                self.assertIn(f'reset reused greedy {channel}', err.getvalue())

    def test_cancel_checks_unemitted_oracle_before_read(self):
        def fail_if_read():
            raise AssertionError("reader must not be touched")

        for bad in (-1, 262144, True, False, 1.0, '1046', None):
            with self.assertRaises(ValueError) as caught:
                check_step_readers(
                    8191,
                    0,
                    fail_if_read,
                    fail_if_read,
                    (6309, bad),
                    'cancel',
                )
            self.assertEqual(str(caught.exception), "invalid cancel greedy ID index=1")

        stdout = b'6309\ncancelled\n'
        stderr = self.capture(
            8190, 512, 42731520, 112486564, 268337160, capacity=8191
        ).replace(b'token=0 ', b'token=6309 ')
        for second in (0, 262143):
            check_step_readers(
                8191,
                0,
                lambda: stdout,
                lambda: stderr,
                (6309, second),
                'cancel',
            )

    def test_single_step_capacity_and_counters(self):
        for rows, pages, storage, workspace, done, cancel in (
            (2049, 129, 10766592, 80497068, 16801800, 16785408),
            (8191, 512, 42731520, 112486564, 268402688, 268337160),
            (32767, 2048, 170926080, 240779428, 4294836224, 4294574088),
        ):
            for mode, count, score, raw in (
                ('done', rows, done, b'0\n262143\ndone\n'),
                ('cancel', rows - 1, cancel, b'0\ncancelled\n'),
            ):
                log = self.capture(count, pages, storage, workspace, score, capacity=rows)

                def audit(output, stderr):
                    check_step_readers(rows, 0, lambda: output, lambda: stderr, (0, 262143), mode)

                audit(raw, log)
                for damaged in (raw[:-1], raw + b'0\n', raw.replace(b'\n', b'\r\n'),
                                b'0\ncancelled\n0\n262143\ndone\n'):
                    self.assertRaisesRegex(ValueError, mode + ' output', audit, damaged, log)
                self.assertRaisesRegex(ValueError, 'layout mismatch', audit, raw,
                                       log.replace(f'capacity={rows}'.encode(), b'capacity=2048'))
                self.assertRaisesRegex(ValueError, mode + ' resident_index_ranked scores', audit, raw,
                                       log.replace(str(score).encode(), str(score - 1).encode())[:-1])
                prefix = log[:log.index(b'resident_index_keys')]
                for slot, invalid in enumerate(shifted_key_counts(count)):
                    first = 0 if slot == 7 else slot
                    self.assertRaisesRegex(ValueError, f'{mode} resident_index_keys slot={first} ',
                                           audit, raw, prefix + invalid)

    def test_long_single_step_score_width(self):
        for R, pages, storage, workspace in (
            (131071, 8192, 683704320, 753950884),
            (262143, 16384, 1367408640, 1438179492),
        ):
            done_scores = 4 * R * (R + 1)
            cancel_scores = 4 * (R - 1) * R
            for mode in ('done', 'cancel'):
                rows = R if mode == 'done' else R - 1
                output = (
                    b'0\n262143\ndone\n'
                    if mode == 'done'
                    else b'0\ncancelled\n'
                )
                scores = done_scores if mode == 'done' else cancel_scores
                opposite_scores = cancel_scores if mode == 'done' else done_scores
                log = self.capture(
                    rows, pages, storage, workspace, scores, capacity=R
                )
                check_step_readers(
                    R, 0, lambda: output, lambda: log, (0, 262143), mode
                )
                for rejected_scores in (
                    scores & 0xFFFFFFFF,
                    opposite_scores,
                ):
                    bad_log = self.capture(
                        rows,
                        pages,
                        storage,
                        workspace,
                        rejected_scores,
                        capacity=R,
                    )
                    with self.assertRaisesRegex(
                        ValueError,
                        mode
                        + ' resident_index_ranked scores expected='
                        + str(scores)
                        + ' got=',
                    ):
                        check_step_readers(
                            R,
                            0,
                            lambda: output,
                            lambda: bad_log,
                            (0, 262143),
                            mode,
                        )
                    check_step_readers(
                        R, 0, lambda: output, lambda: log, (0, 262143), mode
                    )

    def test_cli_single_step(self):
        cli = Path(__file__).resolve().with_name('resident_eviction.py')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'greedy').write_bytes(b'0 1\n')
            (root / 'done').write_bytes(b'0\n1\ndone\n')
            (root / 'cancel').write_bytes(b'0\ncancelled\n')
            for path in ('greedy.log', 'done.log'):
                (root / path).write_bytes(self.capture())
            (root / 'cancel.log').write_bytes(self.capture(2048, scores=16785408, capacity=2049))
            (root / 'alias').symlink_to('greedy.log')

            def audit(*extra, log='done.log', code='0'):
                return subprocess.run(
                    [sys.executable, '-B', cli, '2049', '0', 'greedy', 'greedy.log', *extra,
                     '--single-step', '0', 'done', log, code, 'cancel', 'cancel.log'],
                    cwd=root, capture_output=True)

            ok = audit()
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertIn(b'PASS selected single-step done=2049 cancelled=2048', ok.stdout)
            for result, reason in (
                (audit(log='alias'), b'done reused greedy stderr'),
                (audit(code='137'), b'resident exit 137'),
                (audit('--single-step', *['unknown'] * 6), b'duplicate evidence'),
            ):
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, b'')
                self.assertIn(reason, result.stderr)
            (root / 'done').write_bytes(b'0\n2\ndone\n')
            self.assertIn(b"done output line=2 expected=b'1' got=b'2'", audit(code='unknown').stderr)

    def test_cli_exit_before_duplicate_group(self):
        script = Path(__file__).resolve().with_name('resident_eviction.py')
        groups = (
            ['--reset', '0', 'r.out', 'r.err'],
            ['--single-step', '0', 'd.out', 'd.err', '0', 'c.out', 'c.err'],
        )
        with tempfile.TemporaryDirectory() as td:
            for group in groups:
                with self.subTest(group=group):
                    result = subprocess.run(
                        [
                            sys.executable,
                            '-B',
                            script,
                            '8191',
                            '17',
                            'missing.out',
                            'missing.err',
                            *group,
                            *group,
                        ],
                        cwd=td,
                        capture_output=True,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertEqual(result.stdout, b'')
                    first = b'resident exit 17'
                    second = b'duplicate evidence for a single capture'
                    self.assertIn(first, result.stderr)
                    self.assertIn(second, result.stderr)
                    self.assertLess(
                        result.stderr.index(first),
                        result.stderr.index(second),
                    )
                    self.assertNotIn(b'No such file', result.stderr)

    def test_cli_preserves_first_step_capture_failure(self):
        cli = Path(__file__).resolve().with_name('resident_eviction.py')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'out').write_bytes(b'0 1\n')
            (root / 'done').write_bytes(b'0\n1\ndone\n')
            single = ['--single-step', '0', 'done', 'done.log', '0', 'cancel', 'cancel.log']
            reset = ['--reset', '0', 'retry', 'retry.log']
            for rows, pages, storage, workspace, done, cancel, retry in (
                (8191, 512, 42731520, 112486564, 268402688, 268337160, 536739848),
                (32767, 2048, 170926080, 240779428, 4294836224, 4294574088, 8589410312),
            ):
                def audit(*options):
                    return subprocess.run(
                        [sys.executable, '-B', cli, str(rows), '0', 'out', 'log', *options],
                        cwd=root, capture_output=True)

                for name, count, scores in (('log', rows, done), ('done.log', rows, done),
                                            ('cancel.log', rows - 1, cancel), ('retry.log', 2 * rows - 1, retry)):
                    (root / name).write_bytes(self.capture(count, pages, storage, workspace,
                                                          scores, capacity=rows))
                (root / 'cancel').write_bytes(b'0\ndone\n')
                (root / 'retry').write_bytes(b'0\ncancelled\n2\n1\ndone\n')
                for options, reason in ((single + reset, b'cancel output line=2'),
                                        (reset + single, b'reset output line=3')):
                    failed = audit(*options)
                    self.assertEqual(failed.returncode, 2)
                    self.assertEqual(failed.stdout, b'')
                    self.assertIn(reason, failed.stderr)
                (root / 'cancel').write_bytes(b'0\ncancelled\n')
                self.assertIn(b'reset output line=3', audit(*single, *reset).stderr)
                (root / 'retry').write_bytes(b'0\ncancelled\n0\n1\ndone\n')
                for options in (single + reset, reset + single):
                    passed = audit(*options)
                    self.assertEqual(passed.returncode, 0, passed.stderr)
                    self.assertIn(b'PASS selected single-step', passed.stdout)
                    self.assertIn(b'PASS selected reset', passed.stdout)

    def test_8k_reset_greedy_pair(self):
        greedy_log = self.capture(
            8191, 512, 42731520, 112486564, 268402688
        ).replace(b'token=0 ', b'token=6309 ')
        ids = check_capture(
            8191, 0, b'6309 1046\n', greedy_log
        )
        reset_log = self.capture(
            16381, 512, 42731520, 112486564, 8 * 8191 ** 2,
            capacity=8191
        ).replace(b'token=0 ', b'token=6309 ')
        check_reset(
            8191, 0,
            b'6309\ncancelled\n6309\n1046\ndone\n',
            reset_log, ids
        )
        with self.assertRaisesRegex(ValueError, r'line=3 '):
            check_reset(
                8191, 0,
                b'6309\ncancelled\n6310\n1046\ndone',
                reset_log, ids
            )
        with self.assertRaisesRegex(ValueError, r'line=4 '):
            check_reset(
                8191, 0,
                b'6309\ncancelled\n6309\n1047\ndone',
                reset_log, ids
            )
        check_reset(
            8191, 0,
            b'6309\ncancelled\n6309\n1046\ndone\n',
            reset_log, ids
        )

    def test_reset_separates_maximum_histories(self):
        R = 262143
        total = 2 * R - 1
        good_score = 8 * R ** 2
        continuous_score = 8 * total * (total + 1) // 2
        two_full_score = 8 * R * (R + 1)

        def audit(scores):
            check_reset(
                R,
                0,
                b'0\ncancelled\n0\n1046\ndone\n',
                self.capture(total, 16384, 1367408640, 1438179492, scores, capacity=R),
                (0, 1046),
            )

        audit(good_score)
        with self.assertRaisesRegex(ValueError, 'resident_index_ranked.*scores'):
            audit(continuous_score)
        with self.assertRaisesRegex(ValueError, 'resident_index_ranked.*scores'):
            audit(two_full_score)
        audit(good_score)

    def test_reset_score_width(self):
        R = 32767
        rows = 2 * R - 1
        pages = 2048
        storage = 170926080
        workspace = 240779428
        # Combined reset score is one cancelled prefix plus its retry: 8 * R * R.
        score = 8589410312
        log = self.capture(
            rows, pages, storage, workspace, score, capacity=R
        )
        check_reset(
            R,
            0,
            b'0\ncancelled\n0\n262143\ndone\n',
            log,
            (0, 262143),
        )
        truncated_log = self.capture(
            rows,
            pages,
            storage,
            workspace,
            score & 0xffffffff,
            capacity=R,
        )
        with self.assertRaisesRegex(ValueError, 'resident_index_ranked'):
            check_reset(
                R,
                0,
                b'0\ncancelled\n0\n262143\ndone\n',
                truncated_log,
                (0, 262143),
            )

    def test_total_bytes(self):
        for fixture in ((2049, 129, 10766592, 80497068, 16801800),
                        (262143, 16384, 1367408640, 1438179492, 274876858368)):
            log = self.capture(*fixture)
            # The reserve is already part of free_after.
            limit = (1 << 64) - 1 - 63283852200 - fixture[3]
            def with_free(free):
                return log.replace(b'free_after=268435456', f'free_after={free}'.encode())
            self.assertEqual(check_capture(fixture[0], 0, b'0 1\n', with_free(limit)), (0, 1))
            self.assertRaisesRegex(ValueError, 'overflow', check_capture, fixture[0],
                                   0, b'0 1\n', with_free(limit + 1))

    def test_resource_and_readback(self):
        log = self.capture()
        for old, new in ((b'free_after=268435456', b'free_after=268435455'),
                         (b'free_after=268435456', b'free_after=18446744073709551616'),
                         (b'5.2e+04', b'52000.000000000001'),
                         (b'52000', b'51999'), (b'52000', b'1e999'),
                         (b'5.2e+04', b'0'), (b'80497068', b'80488872'),
                         (b'10766592', b'10765824'), (b'129', b'128'),
                         (b'16392', b'16391'), (b'16801800', b'16801799'),
                         (b'2049\n', b'2048\n'), (b'selected', b'short')):
            self.assertIn(old, log)
            self.assertRaises(ValueError, check_capture, 2049, 0, b'0 0\n', log.replace(old, new, 1))
        for line in log.splitlines(keepends=True):
            for replacement in (b'', line * 2, line[:-1] + b'\r\n'):
                self.assertRaises(ValueError, check_capture, 2049, 0, b'0 0\n',
                                  log.replace(line, replacement))


if __name__ == '__main__':
    unittest.main()
