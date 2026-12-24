"""Run with PYTHONPATH=tools python3 -B tests/test_live_coverage.py."""
import json
from pathlib import Path
import unittest
from live_coverage import decision, reconcile, scan


class Coverage(unittest.TestCase):
    def test_plain_message_cannot_wake(self):
        taken = dict(type='assist', request=2, taskId='t', state='taken')
        events = [dict(thread=1, seq=3, by='worker', card=taken),
                  dict(thread=1, seq=4, by='worker', card={**taken, 'state': 'done'}),
                  dict(thread=1, seq=5, ts='now', by='producer', text='a'*40)]
        def read(items):
            return scan(items, 1, 'producer', 'worker', 4)
        self.assertEqual(read(events[:1])['active'], {'t': 2})
        self.assertFalse(read(events)['active'])
        self.assertEqual(list(read(events + events)['unreviewed']), [5])

    def test_actions(self):
        current = dict(ready=True, request=True, taken=True, operation=True,
                       busy=False, age=0, blocked=False, covered=False)
        for expected, changes in [
            ("preserve", dict(busy=True)),
            ("inspect_running", dict(busy=True, age=300)),
            ("inspect", dict(busy=None)),
            ("reuse", dict(covered=True)),
            ("report_dependency", dict(blocked=True)),
            ("coordinator_resume_once", dict(request=False, taken=False, operation=False)),
            ("trace_request", dict(taken=False, operation=False)),
            ("missing_operation", dict(operation=False, age=300)),
            ("start", dict(operation=False)),
            ("reconcile_before_resume", {}),
        ]:
            with self.subTest(expected):
                self.assertEqual(decision(**{**current, **changes}), expected)

    def test_missing_and_duplicate(self):
        state = json.loads((Path(__file__).resolve().parents[1] / '.engineering/workflow.json').read_bytes())
        item = dict(event=1, tasks=['TASK-027'], references=['batch'], sha='1'*40, result='claimed')
        audit = reconcile(state, [item], {})
        self.assertEqual(item['result'], 'pending')
        self.assertIn('TASK-019', item['dependencies']['TASK-027'])
        self.assertIn('AC-045', audit['tasks']['TASK-022']['criteria'])
        with self.assertRaises(ValueError):
            reconcile(state, [item, item], {})

    def test_wrong_version_or_failed_batch_is_not_evidence(self):
        state = json.loads((Path(__file__).resolve().parents[1] / '.engineering/workflow.json').read_bytes())
        receipt = dict(sha='1'*40, first='08:14', taskId='t', request=1, owner='operator',
                       checked=True, report_sha256='2'*64, build_exit=0, test_exit=0)
        for change in (dict(sha='2'*40), dict(test_exit=2), dict(checked=False),
                       dict(first=None), dict(taskId=None), {}):
            h = dict(event=1, tasks=['TASK-027'], references=['batch'], sha='1'*40)
            reconcile(state, [h], {'batch': {**receipt, **change}})
            self.assertEqual(h['review'], 'pending' if change else 'check_assertions')


if __name__ == '__main__':
    unittest.main()
