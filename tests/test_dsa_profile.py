"""Synthetic profile receipts only. No CUDA device or model is used."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from dsa_profile import compare, read_run
from retrieval_fixture import retrieval_prompt
import test_resident_eviction as fixtures


# Independent pinned full and sampled counters, including the feedback row.
TIERS = {
    8190: (512, 42731520, 112486564, 268402688, 136, 277488),
    32766: (2048, 170926080, 240779428, 4294836224, 184, 1653792),
    131070: (8192, 683704320, 753950884, 68718952448, 376, 18955488),
    262142: (16384, 1367408640, 1438179492, 274876858368, 632, 71384544),
}


class Profiles(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.runs = []
        self.add_runs(8190)

    def add_runs(self, count, phase='cold', decode=20, slot=0):
        prompt = f'{count}-{slot}.ids'
        path = self.root / prompt
        data, answer = retrieval_prompt(count, slot, 0)
        if not path.exists():
            path.write_bytes(data)
        rows = count + 1
        pages, storage, workspace, scores, sampled, partial = TIERS[count]
        log = fixtures.Eviction.capture(rows, pages, storage, workspace, scores)
        log = log.replace(b'token=0 elapsed_ms=52000', f'token={answer} elapsed_ms=52010'.encode())
        for mode, audited, total, ref, verify in (
                ('quick', sampled, partial, 1, 2), ('full', rows * 8, scores, 3, 4),
                ('native', 0, 0, 0, 0)):
            lines = log.splitlines(keepends=True)
            if mode != 'full':
                lines.pop(4)  # ranked
            if mode == 'native':
                lines.pop(4)  # verified
            profile = (f'resident_profile mode={mode} rows={rows} calls={rows * 8} '
                       f'audited={audited} scores={total} load_ms=52000 prefill_ms=10 '
                       f'decode_ms={decode} reference_ms={ref} verify_ms={verify}\n')
            stem = str(len(self.runs))
            (self.root / f'{stem}.out').write_bytes(f'{answer} 1046\n'.encode())
            (self.root / f'{stem}.err').write_bytes(b''.join(lines) + profile.encode())
            self.runs.append(dict(sha='a' * 40, mode=mode, phase=phase, prompt=prompt,
                                  exit=0, stdout=f'{stem}.out', stderr=f'{stem}.err'))

    def test_cold_warm_pair_integrity(self):
        self.add_runs(8190, phase='warm')
        runs = [run for run in self.runs if run['mode'] in ('quick', 'native')]
        result = compare(runs, self.root)
        self.assertFalse(result['acceptance'])
        groups = result['groups']
        self.assertEqual(len(groups), 2)
        self.assertEqual({group['phase'] for group in groups}, {'cold', 'warm'})
        for group in groups:
            self.assertEqual(set(group['modes']), {'quick', 'native'})
            self.assertEqual(group['samples_per_mode'], 1)
            self.assertIs(type(group['samples_per_mode']), int)

        for run in runs:
            if run['phase'] == 'warm':
                path = self.root / run['stdout']
                path.write_bytes(path.read_bytes().replace(b'6309 1046\n', b'6309 1047\n'))

        with self.assertRaisesRegex(ValueError, 'greedy output mismatch'):
            compare(runs, self.root)

    def test_missing_telemetry_per_phase(self):
        self.add_runs(8190, phase='warm')
        runs = [
            run for run in self.runs if run['mode'] in ('quick', 'native')
        ]
        for run in runs:
            if run['phase'] == 'cold' and run['mode'] == 'quick':
                run['gpu_util_pct'] = 0
                run['bandwidth_gb_s'] = 0.0
            elif run['phase'] == 'warm' and run['mode'] == 'native':
                run['gpu_util_pct'] = 72
                run['bandwidth_gb_s'] = 120.5
        result = compare(runs, self.root)
        self.assertEqual(len(result['groups']), 2)
        self.assertIs(result['acceptance'], False)
        actual = {
            (group['phase'], mode): (
                group['modes'][mode]['median']['gpu_util_pct'],
                group['modes'][mode]['median']['bandwidth_gb_s'],
                group['modes'][mode]['gpu_util_pct_samples'],
                group['modes'][mode]['bandwidth_gb_s_samples'],
            )
            for group in result['groups']
            for mode in ('quick', 'native')
        }
        expected = {
            ('cold', 'quick'): (0, 0.0, 1, 1),
            ('cold', 'native'): (None, None, 0, 0),
            ('warm', 'quick'): (None, None, 0, 0),
            ('warm', 'native'): (72, 120.5, 1, 1),
        }
        self.assertEqual(actual, expected)

    def test_tiers_and_medians(self):
        for n in (32766, 131070, 262142):
            self.add_runs(n)
        self.add_runs(8190, phase='warm')
        self.add_runs(8190, decode=40)
        self.runs[0].update(gpu_util_pct=70, bandwidth_gb_s=12.5)
        self.runs[-3].update(gpu_util_pct=80)
        result = compare(self.runs, self.root)
        self.assertIs(result['acceptance'], False)
        self.assertEqual(result['sha'], 'a' * 40)
        groups = result['groups']
        self.assertEqual(len(groups), 5)
        self.assertEqual(groups[0]['samples_per_mode'], 2)
        self.assertEqual(groups[-1]['phase'], 'warm')
        self.assertEqual(groups[-1]['samples_per_mode'], 1)
        quick = groups[0]['modes']['quick']
        self.assertEqual(quick['median'], dict(load_ms=52000, ttft_ms=52010, prefill_ms=10,
                         decode_ms=30, reference_ms=1, verify_ms=2, prefill_tok_s=819000,
                         decode_tok_s=37.5, gpu_util_pct=75, bandwidth_gb_s=12.5))
        self.assertEqual(quick['gpu_util_pct_samples'], 2)
        self.assertEqual(quick['bandwidth_gb_s_samples'], 1)
        for group in groups:
            n = group['prompt_tokens']
            self.assertEqual(group['ids'], (6309, 1046))
            self.assertEqual(group['modes']['full']['scores'], TIERS[n][3])
            self.assertEqual(group['modes']['quick']['audited'], TIERS[n][4])
            self.assertEqual(group['modes']['quick']['scores'], TIERS[n][5])
            native = group['modes']['native']
            self.assertEqual(native['audited'], 0)
            self.assertEqual(native['gpu_util_pct_samples'], 0)
            self.assertIsNone(native['median']['gpu_util_pct'])
            self.assertIsNone(native['median']['bandwidth_gb_s'])

    def test_only_measured_modes_at_each_location(self):
        for count in TIERS:
            for slot in range(3):
                if count != 8190 or slot:
                    self.add_runs(count, slot=slot)
        daily = self.runs[::3]
        paired = [r for r in self.runs if r['mode'] != 'full']
        for runs, modes in ((daily, {'quick'}), (paired, {'quick', 'native'})):
            result = compare(runs, self.root)
            self.assertEqual(len(result['groups']), 12)
            for group in result['groups']:
                self.assertEqual(group['modes'].keys(), modes)
                self.assertEqual(group['variant'], 0)
                self.assertEqual(group['ids'][0], (6309, 16080, 18677)[group['slot']])
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            compare(paired[:-1], self.root)
        with self.assertRaisesRegex(ValueError, 'unpaired'):
            compare([self.runs[0], self.runs[4]], self.root)
        (self.root / '3.out').write_bytes(b'6309 1046\n')
        with self.assertRaisesRegex(ValueError, 'expected=16080'):
            compare(daily, self.root)

    def test_metadata_and_pairing(self):
        for key, bad in (('sha', 'b' * 40), ('sha', 'abc'), ('phase', 'warm'),
                         ('phase', 'Cold'), ('mode', 'native'), ('mode', 'other'),
                         ('exit', 1), ('exit', False), ('exit', 0.0), ('extra', True),
                         ('gpu_util_pct', True), ('gpu_util_pct', 101),
                         ('bandwidth_gb_s', -1), ('bandwidth_gb_s', float('inf'))):
            with self.subTest(key=key, value=bad), self.assertRaises(ValueError):
                compare([dict(self.runs[0], **{key: bad}), *self.runs[1:]], self.root)
        for runs in ([], self.runs + self.runs):
            with self.assertRaises(ValueError):
                compare(runs, self.root)
        os.link(self.root / '0.out', self.root / 'alias')
        self.runs[2]['stdout'] = 'alias'
        with self.assertRaisesRegex(ValueError, 'reused capture'):
            compare(self.runs, self.root)

    def test_first_difference(self):
        (self.root / '8190-0.ids').write_bytes(retrieval_prompt(8190, 0, 1)[0])
        with self.assertRaisesRegex(ValueError, 'unexpected input'):
            compare(self.runs, self.root)
        (self.root / '8190-0.ids').write_bytes(retrieval_prompt(8190, 0, 0)[0])
        for output in (b'6309 1\n', b'6309 1046', b'1234 1046\n', b'6309 1046\nextra'):
            (self.root / '1.out').write_bytes(output)
            with self.assertRaisesRegex(ValueError, r'run\[1\]'):
                compare(self.runs, self.root)

    def test_first_answer_before_broken_second(self):
        out = self.root / self.runs[0]['stdout']
        for suffix in (b'', b'ab\n', b'1046\nextra'):
            out.write_bytes(b'1234 ' + suffix)
            with self.subTest(suffix=suffix), self.assertRaisesRegex(
                    ValueError, r'run\[0\]: greedy output mismatch expected=6309 got=1234'):
                compare([self.runs[0]], self.root)
        for raw, error in ((b'1234', 'missing space'), (b'6309 ', 'index=1')):
            out.write_bytes(raw)
            with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, error):
                compare([self.runs[0]], self.root)
        err = self.root / self.runs[0]['stderr']
        raw = err.read_bytes()
        err.write_bytes(raw.replace(b'token=6309 ', b'token=17 '))
        with self.assertRaisesRegex(ValueError, 'resident first token mismatch'):
            compare([self.runs[0]], self.root)
        err.write_bytes(raw.replace(b'scores=277488', b'scores=0'))
        with self.assertRaisesRegex(ValueError, 'index=1'):
            compare([self.runs[0]], self.root)

    def test_paired_second_before_profile_tail(self):
        self.add_runs(32766)
        self.add_runs(32766, phase='warm')
        runs = [r for r in self.runs if r['mode'] in ('quick', 'native')]
        out = self.root / runs[-1]['stdout']
        err = self.root / runs[-1]['stderr']
        raw = err.read_bytes()
        for broken, message in ((raw.split(b'resident_profile')[0], 'wrong audit trail'),
                                (raw.replace(b'decode_ms=20', b'decode_ms=0'), 'profile clocks')):
            err.write_bytes(broken)
            out.write_bytes(b'6309 1047\n')
            with self.assertRaisesRegex(ValueError, r'run\[5\]: greedy output mismatch .*1047'):
                compare(runs, self.root)
            out.write_bytes(b'6309 1046\n')
            with self.assertRaisesRegex(ValueError, message):
                compare(runs, self.root)

    def test_paired_second_before_extra_bytes(self):
        runs = [self.runs[0], self.runs[2]]
        native = self.root / runs[1]["stdout"]
        cases = [
            (b"6309 1047\nextra", r"run\[1\]: greedy output mismatch.*1047.*1046"),
            (b"6309 1046\nextra", r"extra bytes after LF"),
            (b"6309 1047", r"missing LF"),
        ]
        for data, pattern in cases:
            with self.subTest(data=data):
                native.write_bytes(data)
                with self.assertRaisesRegex(ValueError, pattern):
                    compare(runs, self.root)

    def test_oversized_stdout_first_difference(self):
        runs = [self.runs[0], self.runs[2]]
        out = self.root / runs[1]["stdout"]
        cases = [
            (b"1234 1046\n", r"run\[1\]: greedy output mismatch expected=6309 got=1234"),
            (b"6309 1047\n", r"run\[1\]: greedy output mismatch.*1047.*1046"),
            (b"6309 1046\n", r"run\[1\]: oversized capture"),
        ]
        for line, pattern in cases:
            with self.subTest(line=line):
                out.write_bytes(line + b"x" * 128)
                with self.assertRaisesRegex(ValueError, pattern):
                    compare(runs, self.root)

    def test_oversized_stderr_first_difference(self):
        runs = [self.runs[0], self.runs[2]]
        log = self.root / runs[1]["stderr"]
        out = self.root / runs[1]["stdout"]
        log.write_bytes(log.read_bytes() + b"x" * 65536)
        cases = (
            (b"6309 1047\n", r"greedy output mismatch.*1047.*1046"),
            (b"6309 1047", r"missing LF"),
            (b"6309 1046\n", r"oversized capture"),
        )
        for payload, required in cases:
            with self.subTest(payload=payload):
                out.write_bytes(payload)
                with self.assertRaisesRegex(
                    ValueError,
                    rf"run\[1\]:.*{required}",
                ):
                    compare(runs, self.root)

    def test_audit_and_clock_tampering(self):
        for index, before, after in (
                (0, b'rows=8191', b'rows=8190'), (0, b'calls=65528', b'calls=65527'),
                (0, b'audited=136', b'audited=144'), (0, b'277488', b'277472'),
                (0, b'quick', b'full'), (0, b'elapsed_ms=52010', b'elapsed_ms=52011'),
                (0, b'load_ms=52000', b'load_ms=51999'),
                (0, b'decode_ms=20', b'decode_ms=0'), (0, b'prefill_ms=10', b'prefill_ms=nan'),
                (0, b'verify_ms=2', b'verify_ms=0'), (0, b'reference_ms=1', b'reference_ms=0'),
                (1, b'scores 268402688', b'scores 268402687'),
                (1, b'resident_index_verified rows 8191\n', b''),
                (2, b'verify_ms=0', b'verify_ms=1'), (2, b'audited=0', b'audited=1'),
                (2, b'resident_index_keys', b'resident_index_verified rows 8191\nresident_index_keys')):
            path = self.root / self.runs[index]['stderr']
            raw = path.read_bytes()
            self.assertIn(before, raw)
            path.write_bytes(raw.replace(before, after, 1))
            with self.subTest(index=index, before=before), self.assertRaises(ValueError):
                read_run(self.runs[index], self.root)
            path.write_bytes(raw)

    def test_sub_float_profile_clocks(self):
        quick, native = self.runs[0], self.runs[2]
        cases = (
            (quick, b'reference_ms=1 verify_ms=2',
             b'reference_ms=1.0000000000000001 verify_ms=1'),
            (native, b'reference_ms=0 verify_ms=0',
             b'reference_ms=1e-400 verify_ms=1e-400'),
            (quick, b'reference_ms=1 verify_ms=2',
             b'reference_ms=30.000000000000001 verify_ms=31'),
        )
        for run, old, new in cases:
            with self.subTest(mode=run['mode'], new=new):
                path = self.root / run['stderr']
                original = path.read_bytes()
                self.assertIn(old, original)
                path.write_bytes(original.replace(old, new, 1))
                try:
                    with self.assertRaisesRegex(ValueError, 'inconsistent profile clocks'):
                        read_run(run, self.root)
                finally:
                    path.write_bytes(original)
                read_run(run, self.root)

    def test_capture_directories(self):
        # Same relative names, different captures. Pair across manifests,
        # but never count a hard link to an earlier capture as a new run.
        cmd = [sys.executable, '-B', Path(__file__).with_name('dsa_profile.py')]
        for run in self.runs[::2]:
            folder = self.root / run['mode']
            folder.mkdir()
            record = run.copy()
            for field in ('prompt', 'stdout', 'stderr'):
                os.link(self.root / run[field], folder / field)
                record[field] = field
            path = folder / 'runs.json'
            path.write_text(json.dumps([record]))
            cmd.append(path)
        result = subprocess.run(cmd, capture_output=True, check=True)
        modes = json.loads(result.stdout)['groups'][0]['modes']
        self.assertEqual(modes.keys(), {'quick', 'native'})
        for field, value, error in (('sha', 'b' * 40, b'build SHA mismatch'),
                                    ('phase', 'warm', b'unpaired modes'),
                                    ('stdout', '../0.out', b'reused capture')):
            path.write_text(json.dumps([dict(record, **{field: value})]))
            failed = subprocess.run(cmd, capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertFalse(failed.stdout)
            self.assertIn(error, failed.stderr)

    def test_cli_telemetry_limits(self):
        manifest = self.root / 'runs.json'
        cmd = [sys.executable, '-B', Path(__file__).with_name('dsa_profile.py'), manifest]
        base = json.dumps(self.runs[0])[:-1]
        cases = [
            ('gpu_util_pct', '"gpu_util_pct":100.000000000000001'),
            ('bandwidth_gb_s', '"bandwidth_gb_s":-1e-400'),
            ('bandwidth_gb_s', '"bandwidth_gb_s":1e-400'),
        ]
        for field, suffix in cases:
            manifest.write_text('[' + base + ',' + suffix + '}]')
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(result.stdout, '')
            self.assertIn('invalid ' + field, result.stderr)

        manifest.write_text(json.dumps([dict(self.runs[0], gpu_util_pct=100.0, bandwidth_gb_s=0.0)]))
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0)
        output = json.loads(result.stdout)
        median = output['groups'][0]['modes']['quick']['median']
        self.assertEqual(median['gpu_util_pct'], 100.0)
        self.assertEqual(median['bandwidth_gb_s'], 0.0)

    def test_nonzero_median_underflow(self):
        self.add_runs(8190)
        self.add_runs(8190)
        first, second, third = [r for r in self.runs if r['mode'] == 'quick']
        first['bandwidth_gb_s'] = 0.0
        second['bandwidth_gb_s'] = 5e-324
        third['bandwidth_gb_s'] = 0.0
        with self.assertRaisesRegex(ValueError, 'underflowed median for bandwidth_gb_s'):
            compare([first, second], self.root)
        quick = compare([first, second, third], self.root)['groups'][0]['modes']['quick']
        self.assertEqual(quick['median']['bandwidth_gb_s'], 0.0)
        self.assertEqual(quick['bandwidth_gb_s_samples'], 3)

    def test_cli(self):
        manifest = self.root / 'runs.json'
        manifest.write_text(json.dumps(self.runs))
        cmd = [sys.executable, '-B', Path(__file__).with_name('dsa_profile.py'), manifest]
        result = subprocess.run(cmd, capture_output=True, check=True)
        self.assertEqual(json.loads(result.stdout)['groups'][0]['prompt_tokens'], 8190)
        manifest.write_text(json.dumps(self.runs).replace('"exit": 0', '"exit": 7, "exit": 0'))
        failed = subprocess.run(cmd, capture_output=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn(b'duplicate run field', failed.stderr)
        self.assertFalse(failed.stdout)


if __name__ == '__main__':
    unittest.main()
