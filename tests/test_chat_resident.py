#!/usr/bin/env python3
"""Offline: python3 -B tests/test_chat_resident.py KESTREL_CHAT_ENCODE_TEST CHECKPOINT"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys


def worker():
    # Behave like prefix.cu. A non-final EOS still requires an action.
    signal.alarm(10)
    case = os.environ['CHAT_FIXTURE']
    limit = int(os.environ['CHAT_LIMIT'])
    ids = '1 36 3745 69242 1322 7435 1719 1449 1557 1418 34037 23665 37 3 1097 1419 4'
    if sys.argv[2:] != [str(limit), os.environ['CHAT_ROOT'], *ids.split()]:
        raise ValueError('wrong resident arguments')
    tokens = {'tool': [9], 'mixed': [1097, 9], 'tool-reset': [1097, 9], 'utf8': [1097, 1228]}.get(
        case, [34, 1073, 35, 1097, 2])
    for step, token in enumerate(tokens[:limit], 1):
        print(token, flush=True)
        if step < limit and input() != ('cancel' if token in (2, 9) else 'next'):
            raise ValueError('wrong resident action')
        if case == 'eof' and step == 4:
            print('fixture eof', file=sys.stderr)
            return
    ack = 'cancelled' if limit > len(tokens) else 'done'
    if case != 'ok':
        print('fixture ' + case, file=sys.stderr)
    if case in ('reset', 'tool-reset'):
        ack = 'done' if ack == 'cancelled' else 'cancelled'
    print(ack, flush=True)
    if case == 'trailing':
        print(1097)
    if case == 'exit':
        raise SystemExit(7)


def replay(codec, root):
    spec = json.loads((Path(root) / 'tekken.json').read_bytes())
    controls = {item['rank']: item['token_str'] for item in spec['special_tokens']}
    if [controls[i] for i in (5, 6, 7, 8, 9, 19, 32, 33)] != [
            '[AVAILABLE_TOOLS]', '[/AVAILABLE_TOOLS]', '[TOOL_RESULTS]', '[/TOOL_RESULTS]',
            '[TOOL_CALLS]', '[TOOL_CONTENT]', '[ARGS]', '[CALL_ID]']:
        raise ValueError('tool control IDs changed')
    del spec
    script = Path(__file__).resolve()
    launch = script.parents[1] / 'bench' / 'chat_resident.py'
    command = [sys.executable, '-B', launch, codec, script, root]

    def run(limit, stream, case):
        request = dict(model='Nano', messages=[dict(role='user', content='aab')],
                       stream=stream, max_tokens=limit)
        return subprocess.run(command, input=json.dumps(request).encode(), timeout=20,
                              capture_output=True, env=dict(os.environ, CHAT_FIXTURE=case,
                                                           CHAT_ROOT=root, CHAT_LIMIT=str(limit)))

    # Limits 1..3 exhaust the budget before any visible text. These are
    # length stops with no body tokens, not successful EOS answers.
    for limit in range(1, 7):
        reason = 'length' if limit < 5 else 'stop'
        content = 'a' if limit >= 4 else ''
        for stream in (False, True):
            result = run(limit, stream, 'ok')
            result.check_returncode()
            if stream:
                frames = result.stdout.split(b'\n\n')
                if (frames[-2:] != [b'data: [DONE]', b''] or
                        not all(frame.startswith(b'data: ') for frame in frames[:-2])):
                    raise ValueError('missing or duplicate SSE termination')
                choices = [json.loads(frame.removeprefix(b'data: '))['choices'] for frame in frames[:-2]]
                events = [({'role': 'assistant'}, None)]
                if content:
                    events.append(({'content': content}, None))
                events.append(({}, reason))
                expected = [[dict(index=0, delta=delta, finish_reason=stop)] for delta, stop in events]
            else:
                choices = json.loads(result.stdout)['choices']
                expected = [dict(index=0, message=dict(role='assistant', content=content), finish_reason=reason)]
            if choices != expected:
                raise ValueError((limit, stream, choices))

    def reject(limit, stream, case):
        result = run(limit, stream, case)
        if ('fixture ' + case).encode() not in result.stderr:
            raise ValueError(f'worker did not reach {case}')
        if case == 'exit' and b'resident worker failed' not in result.stderr:
            raise ValueError('missing worker exit check')
        if case in ('tool', 'mixed') and b'unexpected Tekken chat token' not in result.stderr:
            raise ValueError('missing tool control rejection or drain failure')
        if case == 'tool-reset' and b'cancellation unconfirmed' not in result.stderr:
            raise ValueError('missing failed cancellation after tool control')
        if not result.returncode or result.stdout:
            raise ValueError(f'leaked a response after {case} at {limit}')

    for limit, case in ((6, 'eof'), (6, 'reset'), (5, 'reset'), (5, 'trailing'), (6, 'exit')):
        reject(limit, True, case)
    print('PASS resident-step JSON/SSE hidden and visible length and EOS (12), EOF/reset/trailing/exit rejection (5)')
    for stream in (False, True):
        for limit, case in ((2, 'utf8'), (2, 'tool'), (2, 'mixed'), (3, 'mixed'), (3, 'tool-reset')):
            reject(limit, stream, case)
    print('PASS split UTF-8, tool rejection and failed drain without partial JSON/SSE (10)')


if __name__ == '__main__':
    if sys.argv[1] == '--resident-step':
        worker()
    else:
        replay(*sys.argv[1:])
