"""Replay pinned resource budgets without running a model."""
import unittest

from resident_eviction import check_capture


class Eviction(unittest.TestCase):
    @staticmethod
    def capture(rows=2049, pages=129, storage=10766592, workspace=80497068, scores=16801800):
        return (f'resident_kv format=e4m3 scale=fp32 path=selected capacity={rows} '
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
            with self.assertRaises(ValueError):
                check_capture(fixture[0] + 1, 0, b'0 262143\n', log)

    def test_output(self):
        log = self.capture()
        for data in (b'0 0', b'0 0\r\n', b'1 0\n', b'0 262144\n', b'0 01\n',
                     b'0 +1\n', b'0 1\n0 1\n', b'0 1 2\n', b'0  1\n'):
            self.assertRaises(ValueError, check_capture, 2049, 0, data, log)
        self.assertRaises(ValueError, check_capture, 2049, 1, b'0 0\n', log)

    def test_resource_and_readback(self):
        log = self.capture()
        for old, new in ((b'free_after=268435456', b'free_after=268435455'),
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
