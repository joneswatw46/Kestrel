#!/usr/bin/env python3
"""Offline: python3 -B tests/test_chat_resident.py KESTREL_CHAT_ENCODE_TEST CHECKPOINT"""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile

if os.name == 'posix':
    import fcntl


# mistral-common 1.13.1, tiktoken 0.12.0, pinned Nano 8b1fcd46.
# The second result was submitted first. The model sees call order.
TOOL_HISTORY = [
    1, 5, 1091, 3745, 4999, 1557, 1418, 3980, 1588, 1418, 3980, 1557,
    6333, 2061, 1557, 1418, 3010, 1588, 1418, 8490, 1557, 1418, 9758, 1263,
    4035, 1588, 1418, 27766, 1557, 6333, 4999, 1557, 1418, 6692, 1588, 1418,
    58455, 1557, 6333, 8261, 1557, 6333, 4999, 1557, 1418, 3711, 23665, 2424,
    1418, 21036, 1557, 10003, 8261, 6230, 3500, 11686, 6, 36, 3745, 69242,
    1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 9758, 1263,
    1413, 1308, 1046, 4, 9, 3010, 32, 3745, 8261, 1557, 1418, 1097,
    23665, 9, 3010, 32, 3745, 8261, 1557, 1418, 1098, 23665, 2, 7,
    11441, 8, 7, 18070, 8, 3, 14603, 2117, 1320, 1263, 1063, 4,
]


def write_fixture(data):
    # With PYTHONUNBUFFERED, a pipe write can return a short count when
    # the reader closes. Only the next write reports BrokenPipeError.
    out = sys.stdout.buffer
    pending = memoryview(data)
    while pending:
        sent = out.write(pending)
        if not sent:
            raise RuntimeError('fixture write made no progress')
        pending = pending[sent:]
    out.flush()


def worker():
    # Behave like prefix.cu. A non-final EOS still requires an action.
    signal.alarm(10)
    case = os.environ['CHAT_FIXTURE']
    if case == 'premature-image-output':
        # Neither end of a pipe can hold the entire 1 MiB transfer.
        # A launcher that waits for the write before checking stdout
        # would be released only by this worker's alarm.
        if sys.argv[4:] != ['--stdin-image', str(1 << 20)]:
            raise AssertionError('missing maximum image payload')
        print('fixture premature image output', file=sys.stderr)
        try:
            write_fixture(b'1' * (1 << 20))
        except BrokenPipeError:
            print('fixture image reader closed', file=sys.stderr)
        return
    if case == 'reject-history':
        raise AssertionError('worker started for rejected tool history')
    limit = int(os.environ['CHAT_LIMIT'])

    def lost_connection(token, step):
        # The client holds this lock until it receives the selected delta
        # and closes the socket. The alarm bounds missing/buffered deltas.
        with open(os.environ['CHAT_GATE'], 'rb') as gate:
            fcntl.flock(gate, fcntl.LOCK_SH)
        print(token, flush=True)
        if case in ('followup-short-ack', 'followup-double-ack', 'followup-ack-exit',
                    'followup-pair-double-ack', 'followup-pair-short-ack', 'followup-pair-ack-exit'):
            # A broken response direction does not relax reset framing.
            final = step == limit
            if (not final and input() != 'cancel') or sys.stdin.read():
                raise ValueError('wrong reset sequence after half-close')
            ack = b'done\n' if final else b'cancelled\n'
            if case in ('followup-short-ack', 'followup-pair-short-ack'):
                ack = ack[:-1]
            elif case in ('followup-double-ack', 'followup-pair-double-ack'):
                ack *= 2
            write_fixture(ack)
            print('fixture disconnect ' + case, file=sys.stderr)
            if case in ('followup-ack-exit', 'followup-pair-ack-exit'):
                raise SystemExit(7)
            return
        if step == limit:
            if sys.stdin.read():
                raise ValueError('unexpected action after final token')
            if case in ('last-arg-reset', 'second-byte-reset', 'split-reset', 'finish-reset', 'followup-finish-reset'):
                print('cancelled', flush=True)
                print('fixture disconnect wrong final ack', file=sys.stderr)
                return
            print('done', flush=True)
            print('fixture disconnect done', file=sys.stderr)
            return
        if input() != 'cancel' or sys.stdin.read():
            raise ValueError('expected one cancel after lost connection')
        if case == 'disconnect-reset-tail':
            # A wrong ack plus more than one pipe buffer must be drained
            # even when the socket write has already failed.
            write_fixture(b'done\n' + b'1097\n' * 32768)
            print('fixture disconnect tail flushed', file=sys.stderr)
            return
        if case in ('disconnect-reset-exit', 'finish-reset', 'followup-finish-reset',
                    'first-id-reset', 'second-id-reset', 'second-byte-reset', 'split-reset', 'followup-before-text-reset'):
            print('done', flush=True)
            print('fixture disconnect wrong ack', file=sys.stderr)
            if case == 'disconnect-reset-exit':
                raise SystemExit(7)
            return
        print('cancelled', flush=True)
        print('fixture disconnect cancelled', file=sys.stderr)

    disconnect_step = {'tool-disconnect': 4, 'second-tool-disconnect': 13,
                       'before-first-id': 3, 'before-second-id': 12,
                       'followup-pair-first': 3, 'followup-pair-second': 12,
                       'followup-pair-double-ack': 12, 'followup-pair-short-ack': 12, 'followup-pair-ack-exit': 12,
                       'first-id-reset': 3, 'second-id-reset': 12,
                       'arg-disconnect': 8, 'second-arg-disconnect': 17,
                       'second-byte-disconnect': 19, 'second-byte-reset': 19,
                       'followup-before-text': 1, 'followup-before-text-reset': 1,
                       'followup-short-ack': 1, 'followup-double-ack': 1, 'followup-ack-exit': 1,
                       'followup-disconnect': 2, 'followup-finish-reset': 2, 'finish-disconnect': 19,
                       'split-disconnect': 18, 'split-reset': 18, 'last-arg-reset': 18, 'finish-reset': 19}.get(case)
    incomplete = {'first-path-eos': 8, 'second-path-eos': 17,
                  'first-utf8-eos': 7, 'second-utf8-eos': 16, 'second-utf8-reset': 16,
                  'first-name-eos': 1, 'second-name-eos': 10}.get(case)
    if disconnect_step or incomplete or case in (
            'calls', 'calls-reset', 'duplicate-ack', 'followup', 'followup-reset-exit', 'followup-exit',
            'split-name', 'wrong-name', 'bad-json', 'second-byte-retry',
            'followup-hidden-call', 'followup-hidden-reset', 'followup-hidden-reset-exit',
            'followup-mixed-call', 'followup-pair', 'followup-reassigned', 'followup-selected'):
        followup = case == 'followup' or case.startswith('followup-')
        split = case in ('split-name', 'split-disconnect', 'split-reset')
        history = TOOL_HISTORY if followup or split else TOOL_HISTORY[:76]
        if case == 'followup-reassigned':
            # The first call now owns "second" and the second owns
            # "first". Keep all other prompt IDs, including delimiters.
            history = TOOL_HISTORY.copy()
            history[96], history[99] = 18070, 11441
        if case == 'followup-selected':
            # Every appended " a" is a single Tekken ID before [/INST].
            history = history[:-1] + [1263] * (32766 - len(history)) + history[-1:]
            if (sys.argv[2:] != ['2', os.environ['CHAT_ROOT'], '--stdin-prompt'] or
                    sys.stdin.buffer.readline() != (' '.join(map(str, history)) + '\n').encode()):
                raise ValueError('wrong 32K tool history')
        elif sys.argv[2:] != [str(limit), os.environ['CHAT_ROOT'], *map(str, history)]:
            raise ValueError('wrong tool history')
        tokens = TOOL_HISTORY[76:95]
        if case.startswith('followup-hidden-'):
            tokens = [34, 3010, 9]  # [THINK], read, [TOOL_CALLS] before [/THINK]
        elif case == 'followup-mixed-call':
            tokens = [1097, 9]  # [TOOL_CALLS] after visible text
        elif followup and not case.startswith('followup-pair'):
            tokens = [1097, 2]
        elif split:
            # Reuse the full prompt, but emit a new call. Spell each name
            # byte separately and split the three-byte value across tokens.
            tokens = [9, *(1000 + b for b in b'read'), 32,
                      *(1000 + b for b in '{"path":"你"}'.encode()), 2]
            if len(tokens) >= limit and not (case == 'split-reset' and limit == disconnect_step):
                raise ValueError('fixture needs an early stop')
        elif case in ('second-byte-disconnect', 'second-byte-reset', 'second-byte-retry'):
            # Replace only the second path value. Its third byte (step 19)
            # is the earliest point where the character can be published.
            tokens[16:17] = [1000 + b for b in '你'.encode()]
        elif case == 'wrong-name':
            tokens = [9, 1097, 32]
        elif case == 'bad-json':
            tokens = [9, 3010, 32, 1097, 2]
        elif incomplete and case.endswith('-name-eos'):
            # Stop after [TOOL_CALLS] and three of the four name bytes.
            tokens = tokens[:incomplete] + [1000 + b for b in b'rea'] + [2]
        elif incomplete and '-utf8-' in case:
            # Stop inside the first character of the selected path value.
            tokens = tokens[:incomplete] + [1000 + b for b in '你'.encode()[:2]] + [2]
        elif incomplete:
            # End the call after the path value but before its closing quote.
            tokens = tokens[:incomplete] + [2]
        for step, token in enumerate(tokens, 1):
            if step == disconnect_step:
                return lost_connection(token, step)
            print(token, flush=True)
            if step == limit:
                if sys.stdin.read():
                    raise ValueError('unexpected action after last tool token')
                break
            if input() != ('cancel' if step == len(tokens) else 'next'):
                raise ValueError('wrong tool action')
        print('fixture ' + case, file=sys.stderr)
        ack = 'cancelled' if len(tokens) < limit else 'done'
        if case in ('followup-reset-exit', 'followup-exit'):
            print('done' if case == 'followup-reset-exit' else ack, flush=True)
            raise SystemExit(7)
        if case in ('calls-reset', 'followup-hidden-reset', 'followup-hidden-reset-exit', 'second-utf8-reset'):
            ack = 'done' if ack == 'cancelled' else 'cancelled'
        elif case == 'duplicate-ack':
            if ack == 'cancelled' and sys.stdin.read():
                raise ValueError('unexpected action after cancel')
            print(ack, flush=True)
        print(ack, flush=True)
        if case == 'followup-hidden-reset-exit':
            raise SystemExit(7)
        return
    ids = '1 36 3745 69242 1322 7435 1719 1449 1557 1418 34037 23665 37 3 1097 1419 4'
    if sys.argv[2:] != [str(limit), os.environ['CHAT_ROOT'], *ids.split()]:
        raise ValueError('wrong resident arguments')
    if case in ('disconnect', 'last-disconnect', 'disconnect-reset-exit', 'disconnect-reset-tail'):
        print(1097, flush=True)
        if input() != 'next':
            raise ValueError('expected next after first text')
        return lost_connection(1098, 2)
    tokens = {'tool': [9], 'mixed': [1097, 9], 'tool-reset': [1097, 9],
              'tool-reset-exit': [1097, 9], 'utf8': [1097, 1228],
              'retry': [1097, 1098, 2],
              'bytes': [1228, 1189, 1160, 1000, 2]}.get(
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
    if case == 'final-reset':
        if ack != 'done' or sys.stdin.read():
            raise ValueError('unexpected action after final token')
        ack = 'cancelled'
    if case in ('reset', 'tool-reset', 'tool-reset-exit'):
        ack = 'done' if ack == 'cancelled' else 'cancelled'
    print(ack, flush=True)
    if case == 'trailing':
        print(1097)
    if case == 'long-tail':
        # Force multiple pipe reads after a correct done/cancelled ack.
        write_fixture(b'1097\n' * 32768)
        print('fixture tail flushed', file=sys.stderr)
    if case in ('exit', 'tool-reset-exit'):
        raise SystemExit(7)


def selected_env():
    env = os.environ.copy()
    for key in ('KESTREL_FP8_KV', 'KESTREL_FP8_INDEX_KEYS',
                'KESTREL_FP8_INDEX_CHECK', 'KESTREL_FP8_INDEX_RANK',
                'KESTREL_FP8_SELECTED'):
        env[key] = '1'
    env.pop('KESTREL_FP8_PROJECTION_TRACE', None)
    return env


def check_selected_codec(codec, root):
    env = selected_env()
    cases = ((32768, False, False), (32769, True, False), (32768, True, True))
    for limit, opted_in, should_succeed in cases:
        body = {
            'model': 'Nano',
            'messages': [{'role': 'user', 'content': ' a' * (limit - 16)}],
            'stream': False,
            'max_tokens': 1,
        }
        command = [codec, '--resident-step', root]
        if opted_in:
            command.append('--selected-32k')
        result = subprocess.run(
            command,
            input=json.dumps(body).encode() + b'\n1097\ndone\n',
            capture_output=True,
            timeout=20,
            env=env,
        )

        if not should_succeed:
            if result.returncode == 0 or result.stdout != b'':
                raise ValueError(f'{limit} opt-in={opted_in}: expected rejection')
            continue

        if result.returncode != 0:
            raise ValueError('expected successful selected-codec run')
        chunks = result.stdout.split(b'\nresponse\n')
        if len(chunks) != 2:
            raise ValueError('stdout response separator mismatch')
        parts = chunks[0].split(b' ')
        if not parts or parts[0] != b'1':
            raise ValueError("stdout count field is not exactly b'1'")
        ids = parts[1:]
        if len(ids) != limit - 1:
            raise ValueError('prompt ID count mismatch')
        if any(not token.isdigit() for token in ids):
            raise ValueError('prompt ID is not decimal')
        if ids[-1] != b'4':
            raise ValueError('final prompt ID is not b\'4\'')
        repeated = ids[14:-1]
        if len(repeated) != limit - 16 or any(token != b'1263' for token in repeated):
            raise ValueError('prompt position repetition mismatch')
        try:
            response = json.loads(chunks[1])
        except ValueError as exc:
            raise ValueError('invalid response JSON') from exc
        choices = response.get('choices') if isinstance(response, dict) else None
        if (not isinstance(choices, list) or not choices or
                not isinstance(choices[0], dict) or
                choices[0].get('finish_reason') != 'length'):
            raise ValueError('choices[0].finish_reason mismatch')
    return True


def replay(codec, root):
    check_selected_codec(codec, root)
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
                choices = [tool_choices(frame.removeprefix(b'data: ')) for frame in frames[:-2]]
                events = [({'role': 'assistant'}, None)]
                if content:
                    events.append(({'content': content}, None))
                events.append(({}, reason))
                expected = [[dict(index=0, delta=delta, finish_reason=stop)] for delta, stop in events]
            else:
                choices = tool_choices(result.stdout)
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
    # Three byte tokens for 你, one NUL and an EOS. A limit inside
    # the code point must not publish the buffered role or any text.
    for stream in (False, True):
        for limit in (1, 2):
            reject(limit, stream, 'bytes')
        for limit in (3, 4, 5, 6):
            result = run(limit, stream, 'bytes')
            result.check_returncode()
            parts = ['你'] if limit == 3 else ['你', '\0']
            reason = 'length' if limit < 5 else 'stop'
            if stream:
                frames = result.stdout.split(b'\n\n')
                if frames[-2:] != [b'data: [DONE]', b'']:
                    raise ValueError('incomplete byte-token response')
                events = [({'role': 'assistant'}, None)]
                events.extend(({'content': text}, None) for text in parts)
                events.append(({}, reason))
                if len(frames) != len(events) + 2:
                    raise ValueError('unexpected byte-token frame count')
                for frame, (delta, stop) in zip(frames, events):
                    if not frame.startswith(b'data: ') or tool_choices(frame[6:]) != [
                            dict(index=0, delta=delta, finish_reason=stop)]:
                        raise ValueError('invalid byte-token frame')
            elif tool_choices(result.stdout) != [
                    dict(index=0, message=dict(role='assistant', content=''.join(parts)), finish_reason=reason)]:
                raise ValueError('invalid byte-token message')
    print('PASS resident-step complete UTF-8, NUL and EOS (8), incomplete byte rejection (4)')
    tool_body, tool_sse, followup_body = tool_replay(command, root)
    if os.name == 'posix':
        http_replay(command, root, tool_body, tool_sse, followup_body)


def tool_choices(payload):
    def unique_fields(pairs):
        # JSON escapes are decoded before the hook. A later field must not
        # hide an earlier choice, call index or finish reason on replay.
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError('duplicate tool event field')
        return obj

    frame = json.loads(payload, object_pairs_hook=unique_fields)
    if not isinstance(frame, dict):
        raise ValueError('expected a JSON object')
    if (frame.get('error') is not None or
            frame.keys() & {'message', 'delta', 'content', 'tool_calls', 'function', 'arguments'}):
        raise ValueError('unexpected tool response payload')
    choices = frame.get('choices')
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError('expected one tool choice')
    # A buffered answer may omit the sole index. Dict equality alone
    # would also accept false and 0.0 in place of integer zero.
    choice = choices[0]
    index = choice.get('index', 0)
    if type(index) is not int or index != 0:
        raise ValueError('wrong tool choice index')
    streaming = 'delta' in choice
    if ((streaming and 'message' in choice) or
            choice.keys() & {'content', 'tool_calls', 'function', 'arguments'}):
        raise ValueError('unexpected tool choice payload')
    part = choice.get('delta' if streaming else 'message', {})
    if not isinstance(part, dict):
        raise ValueError('invalid tool choice framing')
    calls = part.get('tool_calls', [])
    if not isinstance(calls, list) or (not streaming and 'tool_calls' in part and not calls):
        raise ValueError('invalid tool calls')
    # Retry checks may compare only the changed SSE frame. Check every
    # delta here, leaving buffered message.tool_calls unindexed.
    for call in calls:
        if not isinstance(call, dict):
            raise ValueError('invalid tool call')
        if streaming and (type(call.get('index')) is not int or call['index'] < 0):
            raise ValueError('wrong tool call index')
    # Both replay entry points pin the same response header. A retry can
    # change a single delta without changing the completion it belongs to.
    kind = 'chat.completion.chunk' if streaming else 'chat.completion'
    if (frame.get('id') != 'id' or frame.get('model') != 'Nano' or
            type(frame.get('created')) is not int or frame['created'] != 1 or
            frame.get('object') != kind):
        raise ValueError('wrong resident tool header')
    return choices


def tool_events(frames):
    if len(frames) < 5 or frames[-2:] != [b'data: [DONE]', b'']:
        raise ValueError('tool completion missing')
    events = []
    for frame in frames[:-2]:
        if not frame.startswith(b'data: '):
            raise ValueError('missing tool SSE data prefix')
        event, = tool_choices(frame[6:])
        if 'index' not in event:
            raise ValueError('missing tool choice index')
        if 'delta' not in event or 'finish_reason' not in event:
            raise ValueError('incomplete tool event')
        events.append(event)
    # The same stale text or repeated role could appear in both the
    # interrupted prefix and its retry, leaving their bytes identical.
    if (events[0]['delta'] != {'role': 'assistant'} or
            any(event['delta'].keys() != {'tool_calls'} for event in events[1:-1]) or
            any(event['finish_reason'] is not None for event in events[:-1]) or
            events[-1] != dict(index=0, delta={}, finish_reason='tool_calls')):
        raise ValueError('wrong tool events')
    return events


def check_duplicate_tool_fields():
    header = b'data: {"id":"id","model":"Nano","created":1,"object":"chat.completion.chunk",'
    frames = [
        header + b'"choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}',
        header + br'"choices":[{"index":0,"delta":{"tool_calls":[{"ind\u0065x":0}]},"finish_reason":null}]}',
        header + b'"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}',
        b'data: [DONE]', b'',
    ]
    for pos, key, extra in ((0, b'"index"', b'"index":1,'),
                            (1, br'"ind\u0065x"', b'"index":-1,'),
                            (2, b'"finish_reason"', br'"finish_\u0072eason":"stop",')):
        invalid = frames.copy()
        invalid[pos] = frames[pos].replace(key, extra + key)
        try:
            tool_events(invalid)
        except ValueError as error:
            if str(error) != 'duplicate tool event field':
                raise
        else:
            raise AssertionError(f'accepted duplicate field in tool event {pos}')
    tool_events(frames)
    # A conflicting ID in the buffered answer must not become the oracle
    # for the SSE comparison or the subsequent reverse-order tool results.
    reply = (br'{"id":"id","model":"Nano","created":1,"object":"chat.completion",'
             br'"choices":[{"message":{"tool_calls":[{"id":"first","\u0069d":"second"}]}}]}')
    try:
        tool_choices(reply)
    except ValueError as error:
        if str(error) != 'duplicate tool event field':
            raise
    else:
        raise AssertionError('accepted duplicate tool ID in JSON reply')
    tool_choices(reply.replace(b'"id":"first",', b''))


def check_tool_choice_indices():
    def reject(choice, field):
        try:
            tool_choices(json.dumps(dict(choices=[choice])))
        except ValueError as error:
            if str(error) != f'wrong tool {field} index':
                raise
        else:
            raise AssertionError(f'accepted tool {field} index in {choice!r}')

    for index in (False, 0.0, 1, -1, None, '0'):
        reject(dict(index=index), 'choice')
    for index in (False, 0.0, True, 1.0, -1, None, '1'):
        reject(dict(index=0, delta=dict(tool_calls=[dict(index=index)])), 'call')
    tool_choices(b'{"id":"id","model":"Nano","created":1,"object":"chat.completion.chunk",'
                 b'"choices":[{"index":0,"delta":{"tool_calls":[{"index":0},{"index":1}]}}]}')


def check_tool_headers():
    for payload in (b'[]', b'null', b'false', b'""', b'1', b'{}'):
        try:
            tool_choices(payload)
        except ValueError:
            pass
        else:
            raise AssertionError(f'accepted invalid tool response {payload!r}')
    for field, kind in (('delta', 'chat.completion.chunk'), ('message', 'chat.completion')):
        reply = dict(id='id', model='Nano', created=1, object=kind,
                     choices=[{'index': 0, field: {'content': 'a'}}])
        for change in (dict(id='previous'), dict(model='other'), dict(created=True),
                       dict(created=1.0), dict(created=2), dict(object='other')):
            try:
                tool_choices(json.dumps(dict(reply, **change)))
            except ValueError as error:
                if str(error) != 'wrong resident tool header':
                    raise
            else:
                raise AssertionError(f'accepted wrong tool header {change!r}')
        tool_choices(json.dumps(reply))
        choice, = reply['choices']
        invalid = [None, [], {'tool_calls': None}, {'tool_calls': {}}, {'tool_calls': [None]}]
        if field == 'message':
            invalid.append({'tool_calls': []})
        for part in invalid:
            try:
                tool_choices(json.dumps(dict(reply, choices=[dict(choice, **{field: part})])))
            except ValueError:
                pass
            else:
                raise AssertionError(f'accepted malformed {field}: {part!r}')
        # HTTP retries sometimes compare only the changed choice. The
        # cancelled turn must not survive beside an otherwise valid one.
        stale = [dict(index=0, id='previous')]
        for extra in (dict(tool_calls=stale), {field: dict(tool_calls=stale)},
                      dict(function=dict(arguments='old')), dict(arguments='old'),
                      dict(content='old'), dict(error=dict(message='cancelled'))):
            try:
                tool_choices(json.dumps(dict(reply, **extra)))
            except ValueError as error:
                if str(error) != 'unexpected tool response payload':
                    raise
            else:
                raise AssertionError(f'accepted stale payload in {kind}: {extra!r}')


def check_tool_retry_frames():
    def event(**choice):
        kind = 'chat.completion.chunk' if 'delta' in choice else 'chat.completion'
        reply = dict(id='id', model='Nano', created=1, object=kind, choices=[dict(index=0, **choice)])
        return b'data: ' + json.dumps(reply).encode()

    delta = dict(tool_calls=[dict(index=0)])
    frames = [event(delta=dict(role='assistant'), finish_reason=None),
              event(delta=delta, finish_reason=None),
              event(delta={}, finish_reason='tool_calls'), b'data: [DONE]', b'']
    tool_events(frames)
    previous = dict(content='cancelled')
    for change in (dict(message=previous, delta=delta, finish_reason=None),
                   dict(message=previous, finish_reason=None),
                   dict(content='cancelled', delta=delta, finish_reason=None),
                   dict(delta=dict(delta, content='cancelled'), finish_reason=None),
                   dict(delta=dict(delta, role='assistant'), finish_reason=None),
                   dict(delta=delta)):
        frames[1] = event(**change)
        try:
            tool_events(frames)
        except ValueError:
            pass
        else:
            raise AssertionError(f'accepted malformed retry frame: {change!r}')


def check_buffered_tool_headers():
    from test_chat_prompt import launch
    for stream in (False, True):
        field, token, prompt, body = (('delta', 'stream:', '2 0\n', b'{"stream":true}') if stream else
                                      ('message', 'nonstream:', '1 0\n', b'{"stream":false}'))
        call = dict(id='a', type='function', function=dict(name='read', arguments='{}'))
        if stream:
            call['index'] = 0
        choice = {field: dict(tool_calls=[call]), 'finish_reason': 'tool_calls'}
        kinds = ('chat.completion', 'chat.completion.chunk')
        reply = dict(id='id', model='Nano', created=1, object=kinds[stream], choices=[choice])
        for change in (dict(object=kinds[not stream]), dict(object=None), dict(created=True),
                       dict(created=1 << 63), dict(id=''), dict(model='\ud800'), {}):
            payload = json.dumps(dict(reply, **change))
            if stream:
                payload = 'data: ' + payload + '\n\ndata: [DONE]\n\n'
            result, data = launch(False, prompt, token + payload, body=body)
            if change:
                if (result.returncode != 1 or result.stdout or data or
                        not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                    raise AssertionError((stream, change, result, data))
            elif result.returncode or data or result.stdout != payload.encode():
                raise AssertionError((stream, result, data))


def check_http_head(head, stream):
    # Both the interrupted response and its retry use close-delimited
    # bodies. Reading raw bytes to EOF would hide conflicting framing.
    status, *fields = head.split(b'\r\n')
    expected = b'text/event-stream' if stream else b'application/json'
    framing = []
    for field in fields:
        name, sep, value = field.lower().partition(b':')
        if not sep or not name or name.strip() != name or b'\r' in field or b'\n' in field:
            raise AssertionError(head)
        if name in (b'connection', b'content-type', b'content-length', b'transfer-encoding'):
            framing.append((name, value.strip(b' \t')))
    if status != b'HTTP/1.1 200 OK' or sorted(framing) != [(b'connection', b'close'),
                                                         (b'content-type', expected)]:
        raise AssertionError(head)


def check_http_framing():
    fields = [b'Content-Length: 0', b'Transfer-Encoding: chunked', b'X-Trace: ok\nContent-Length: 0', b'X-Trace: ok\rTransfer-Encoding: chunked']
    types = {False: b'application/json', True: b'text/event-stream'}
    for stream in (False, True):
        base = b'HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: ' + types[stream]
        check_http_head(base, stream)
        for field in fields:
            try:
                check_http_head(base + b'\r\n' + field, stream)
            except AssertionError:
                pass
            else:
                raise AssertionError(f'unexpected success for stream={stream}, field={field!r}')


def http_replay(command, root, tool_body, tool_sse, followup_body):
    def request(limit, stream, body=None):
        if body is None:
            body = json.dumps(dict(model='Nano', messages=[dict(role='user', content='aab')],
                                   stream=stream, max_tokens=limit)).encode()
        return (b'POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\n'
                b'Content-Type: application/json\r\nContent-Length: ' +
                str(len(body)).encode() + b'\r\n\r\n' + body)

    def exchange(case, limit, stream, body=None, *, end_request=False, selected=False):
        client, server = socket.socketpair()
        with client, server:
            client.settimeout(5)
            payload = request(limit, stream, body)
            if selected:
                # Queue the long request before starting the launcher even
                # on systems with an 8 KiB default socketpair buffer.
                client.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, len(payload) * 2)
            client.sendall(payload)
            if end_request:
                client.shutdown(socket.SHUT_WR)
            fd = server.fileno()
            args = [*command, '--http-fd', str(fd)]
            if selected:
                args.append('--selected-32k')
            env = selected_env() if selected else os.environ
            result = subprocess.run(args, pass_fds=(fd,), timeout=20, capture_output=True,
                                    env=dict(env, CHAT_FIXTURE=case, CHAT_ROOT=root, CHAT_LIMIT=str(limit)))
            server.close()
            wire = bytearray()
            while chunk := client.recv(4096):
                wire.extend(chunk)
        head, sep, data = bytes(wire).partition(b'\r\n\r\n')
        if case == 'reject-history':
            if (result.returncode or result.stdout or result.stderr or
                    wire != b'HTTP/1.1 400 Bad Request\r\nConnection: close\r\nContent-Length: 0\r\n\r\n'):
                raise AssertionError((wire, result))
            return result, data
        if result.stdout or not sep:
            raise AssertionError((head, result.stderr))
        check_http_head(head, stream)
        return result, data

    for stream in (False, True):
        for limit in (4, 5, 6):
            result, data = exchange('ok', limit, stream)
            result.check_returncode()
            reason = 'length' if limit == 4 else 'stop'
            if stream:
                frames = data.split(b'\n\n')
                if len(frames) != 5 or frames[-2:] != [b'data: [DONE]', b'']:
                    raise AssertionError(data)
                for frame, delta, stop in zip(frames, [{'role': 'assistant'}, {'content': 'a'}, {}],
                                              [None, None, reason]):
                    if not frame.startswith(b'data: ') or tool_choices(frame[6:]) != [
                            dict(index=0, delta=delta, finish_reason=stop)]:
                        raise AssertionError(frame)
            elif tool_choices(data) != [
                    dict(index=0, message=dict(role='assistant', content='a'), finish_reason=reason)]:
                raise AssertionError(data)
            prefix = b'\n\n'.join(frames[:2]) + b'\n\n' if stream else b''
            error = b'RuntimeError: unconfirmed resident HTTP reset (ack_match=False, worker_exit=0)'
            if limit in (4, 5):
                # The last token consumes the entire budget, whether it is
                # visible text or EOS. A cancelled ack cannot replace done.
                failed, partial = exchange('final-reset', limit, stream)
                if (failed.returncode != 1 or partial != prefix or
                        b'fixture final-reset' not in failed.stderr or not failed.stderr.rstrip().endswith(error)):
                    raise AssertionError((limit, partial, failed.stderr))
            failed, partial = exchange('long-tail', limit, stream)
            if (failed.returncode != 1 or partial != prefix or
                    b'fixture tail flushed' not in failed.stderr or not failed.stderr.rstrip().endswith(error)):
                raise AssertionError((limit, partial, failed.stderr))
        for case in ('reset', 'trailing', 'exit', 'eof', 'tool-reset', 'tool-reset-exit'):
            result, data = exchange(case, 6, stream)
            if (not result.returncode or ('fixture ' + case).encode() not in result.stderr or
                    data != prefix):
                raise AssertionError((case, data, result.stderr))
            if case != 'eof':
                matched = case == 'exit'
                status = 7 if case in ('exit', 'tool-reset-exit') else 0
                failure = ('RuntimeError: unconfirmed resident HTTP reset '
                           f'(ack_match={matched}, worker_exit={status})')
                if result.returncode != 1 or not result.stderr.rstrip().endswith(failure.encode()):
                    raise AssertionError((case, result.returncode, result.stderr))
            if case in ('tool-reset', 'tool-reset-exit'):
                # Malformed tool control, failed drain and process exit are
                # independent signals. Preserve the first error even on exit 7.
                if b'unexpected Tekken chat token; cancellation unconfirmed' not in result.stderr:
                    raise AssertionError((case, result.stderr))
    print('PASS isolated HTTP worker JSON/SSE (6), reset/trailing/exit/EOF rejection (12), '
          'cancelled after final text/EOS rejection (4), 160 KiB trailing rejection (6)')

    def disconnect(case, limit, tool_body=None, event_count=2, ack=b'cancelled', *, end_response=False):
        client, server = socket.socketpair()
        with client, server, tempfile.NamedTemporaryFile() as gate:
            fcntl.flock(gate, fcntl.LOCK_EX)
            client.settimeout(5)
            client.sendall(request(limit, True, tool_body))
            fd = server.fileno()
            env = dict(os.environ, CHAT_FIXTURE=case, CHAT_ROOT=root,
                       CHAT_LIMIT=str(limit), CHAT_GATE=gate.name)
            with subprocess.Popen([*command, '--http-fd', str(fd)], pass_fds=(fd,), env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
                if not end_response:
                    server.close()
                wire = bytearray()
                try:
                    while b'\r\n\r\n' not in wire or wire.count(b'\n\n') < event_count:
                        chunk = client.recv(4096)
                        if not chunk:
                            raise AssertionError('EOF before selected response boundary')
                        wire.extend(chunk)
                finally:
                    if end_response:
                        # A peer SHUT_RD need not reject sends on Darwin.
                        server.shutdown(socket.SHUT_WR)
                    else:
                        client.close()
                    fcntl.flock(gate, fcntl.LOCK_UN)
                out, err = proc.communicate(timeout=20)
            # The launcher reports delivery only after one reset and worker
            # exit 0. A failed reset must not mask the original socket error.
            expected = b'RuntimeError: resident HTTP delivery failed'
            if case == 'disconnect-reset-exit':
                ack = b'wrong ack'
                expected = b'RuntimeError: unconfirmed resident HTTP reset (ack_match=False, worker_exit=7)'
            elif case in ('followup-ack-exit', 'followup-pair-ack-exit'):
                expected = b'RuntimeError: unconfirmed resident HTTP reset (ack_match=True, worker_exit=7)'
            elif case in ('disconnect-reset-tail', 'last-arg-reset', 'finish-reset', 'followup-finish-reset',
                          'followup-short-ack', 'followup-double-ack',
                          'followup-pair-double-ack', 'followup-pair-short-ack',
                          'first-id-reset', 'second-id-reset', 'second-byte-reset', 'split-reset',
                          'followup-before-text-reset'):
                if case == 'disconnect-reset-tail':
                    ack = b'tail flushed'
                elif case == 'last-arg-reset':
                    ack = b'wrong final ack'
                expected = b'RuntimeError: unconfirmed resident HTTP reset (ack_match=False, worker_exit=0)'
            # Neither buffered JSON nor the SSE finish may be attempted
            # after a failed reset, even if the socket would reject it.
            write_expected = case not in ('finish-reset', 'followup-finish-reset')
            if (proc.returncode != 1 or out or b'fixture disconnect ' + ack not in err or
                    (b'chat write' in err) != write_expected or not err.rstrip().endswith(expected)):
                raise AssertionError((proc.returncode, out, err))
        head, sep, prefix = bytes(wire).partition(b'\r\n\r\n')
        if not sep:
            raise AssertionError(head)
        check_http_head(head, bool(event_count))
        return prefix

    prefix = disconnect('disconnect', 6)
    result, data = exchange('retry', 6, True)
    result.check_returncode()
    frames = data.split(b'\n\n')
    if (len(frames) != 6 or frames[-2:] != [b'data: [DONE]', b''] or
            prefix != b'\n\n'.join(frames[:2]) + b'\n\n'):
        raise AssertionError((prefix, data))
    for frame, delta, reason in zip(frames, [{'role': 'assistant'}, {'content': 'a'},
                                            {'content': 'b'}, {}], [None, None, None, 'stop']):
        if not frame.startswith(b'data: ') or tool_choices(frame[6:]) != [
                dict(index=0, delta=delta, finish_reason=reason)]:
            raise AssertionError(frame)
    print('PASS isolated SSE text disconnect, confirmed cancellation and clean retry')
    text_retry = data
    if disconnect('last-disconnect', 2, ack=b'done') != prefix:
        raise AssertionError('final-token disconnect changed the first text event')
    print('PASS isolated final-token write failure with done and no cancel')
    if disconnect('disconnect-reset-exit', 6) != prefix:
        raise AssertionError('failed reset changed the visible prefix')
    print('PASS isolated SSE write failure, wrong cancellation ack and worker exit 7')
    if disconnect('disconnect-reset-tail', 6) != prefix:
        raise AssertionError('extra worker output changed the visible prefix')
    print('PASS isolated SSE write failure, wrong cancellation ack and 160 KiB drained before exit 0')
    frames = tool_sse.split(b'\n\n')
    # Role, first ID, six argument pieces, second ID. Stop before the
    # selected call's first argument and require the exact prefix on wire.
    for index, (case, count) in enumerate([('tool-disconnect', 2), ('second-tool-disconnect', 9)]):
        call, = json.loads(frames[count - 1].removeprefix(b'data: '))['choices'][0]['delta']['tool_calls']
        if call['index'] != index or not call['id'] or call['function'] != dict(name='read', arguments=''):
            raise AssertionError(call)
        prefix = disconnect(case, 20, tool_body, count)
        result, data = exchange('calls', 20, True, tool_body)
        result.check_returncode()
        if data != tool_sse or prefix != b'\n\n'.join(frames[:count]) + b'\n\n':
            raise AssertionError((prefix, data))
    print('PASS isolated SSE disconnect after each read ID, confirmed cancellation and exact two-call retry')
    # The second [ARGS] token publishes its call ID. Close only the
    # response direction on either side of that ninth SSE frame.
    for case, count in [('before-second-id', 8), ('second-tool-disconnect', 9)]:
        prefix = disconnect(case, 20, tool_body, count, end_response=True)
        result, data = exchange('calls', 20, True, tool_body, end_request=True)
        result.check_returncode()
        if prefix != b'\n\n'.join(frames[:count]) + b'\n\n' or data != tool_sse:
            raise AssertionError((case, prefix, data))
    print('PASS isolated response half-close before and after second ID and request half-close on exact retry (2)')
    # Drop the socket before [ARGS] publishes the selected ID. A fresh
    # request without tools must deliver just its own role, text and stop.
    for case, count in [('before-first-id', 1), ('before-second-id', 8)]:
        prefix = disconnect(case, 20, tool_body, count)
        result, data = exchange('retry', 6, True)
        result.check_returncode()
        if prefix != b'\n\n'.join(frames[:count]) + b'\n\n' or data != text_retry:
            raise AssertionError((case, prefix, data))
    print('PASS isolated disconnect before either tool ID followed by exact tool-free text replay (2)')
    for case, count in [('first-id-reset', 1), ('second-id-reset', 8)]:
        prefix = disconnect(case, 20, tool_body, count, b'wrong ack', end_response=True)
        if prefix != b'\n\n'.join(frames[:count]) + b'\n\n':
            raise AssertionError((case, prefix))
    print('PASS isolated half-close before either tool ID preserves write and reset failures (2)')
    for index, (case, count) in enumerate([('arg-disconnect', 6), ('second-arg-disconnect', 13)]):
        prefix = disconnect(case, 20, tool_body, count)
        if prefix != b'\n\n'.join(frames[:count]) + b'\n\n':
            raise AssertionError(prefix)
        # The last four deltas open a path string but omit its value.
        pieces = []
        for frame in frames[count - 4:count]:
            piece, = json.loads(frame.removeprefix(b'data: '))['choices'][0]['delta']['tool_calls']
            if piece['index'] != index or 'id' in piece:
                raise AssertionError(piece)
            pieces.append(piece['function']['arguments'])
        if ''.join(pieces) != '{"path": "':
            raise AssertionError(pieces)
        result, data = exchange('calls', 20, True, tool_body)
        result.check_returncode()
        if data != tool_sse:
            raise AssertionError(data)
    print('PASS isolated SSE disconnect inside each read path and exact two-call retry (2)')
    body = json.dumps(dict(json.loads(tool_body), max_tokens=22)).encode()
    prefix = disconnect('second-byte-disconnect', 22, body, 13, end_response=True)
    result, data = exchange('second-byte-retry', 22, True, body, end_request=True)
    result.check_returncode()
    retry = data.split(b'\n\n')
    if (prefix != b'\n\n'.join(frames[:13]) + b'\n\n' or retry[:13] != frames[:13] or
            retry[14:] != frames[14:] or not retry[13].startswith(b'data: ') or
            tool_choices(retry[13][6:]) != [dict(index=0, finish_reason=None, delta=dict(
                tool_calls=[dict(index=1, function=dict(arguments='你'))]))]):
        raise AssertionError((prefix, data))
    print('PASS second path half-close before final UTF-8 byte and exact two-call retry')
    # The final byte can also be the very last step. A write error then
    # requires done without a cancel. Retry in JSON, with room for EOS.
    final = json.dumps(dict(json.loads(tool_body), max_tokens=19)).encode()
    if disconnect('second-byte-disconnect', 19, final, 13, b'done', end_response=True) != prefix:
        raise AssertionError('final byte write changed the visible prefix')
    # A swapped reset must report both the write error and the failed
    # reset, whether step 19 is final or the worker still expects cancel.
    for limit, payload, wrong in [(19, final, b'wrong final ack'), (22, body, b'wrong ack')]:
        if disconnect('second-byte-reset', limit, payload, 13, wrong, end_response=True) != prefix:
            raise AssertionError(('wrong reset changed the visible prefix', limit))
    print('PASS second UTF-8 path write and mismatched final or early reset reported together (2)')
    buffered = json.dumps(dict(json.loads(body), stream=False)).encode()
    result, data = exchange('second-byte-retry', 22, False, buffered, end_request=True)
    result.check_returncode()
    calls = [dict(id=f'{i:09d}', type='function', function=dict(
        name='read', arguments=json.dumps(dict(path=path), ensure_ascii=False)))
        for i, path in enumerate(('a', '你'), 1)]
    if tool_choices(data) != [dict(index=0, finish_reason='tool_calls', message=dict(
            role='assistant', content=None, tool_calls=calls))]:
        raise AssertionError(data)
    print('PASS final UTF-8 byte write failure with done and clean two-call JSON retry')
    # The last argument piece consumes the budget. Even after a failed
    # write the worker must receive EOF, and cancelled cannot replace done.
    body = json.dumps(dict(json.loads(tool_body), max_tokens=18)).encode()
    prefix = disconnect('last-arg-reset', 18, body, 14)
    if prefix != b'\n\n'.join(frames[:14]) + b'\n\n':
        raise AssertionError(prefix)
    print('PASS isolated final tool argument write failure with wrong reset and no cancel')
    # Both arguments are complete before the EOS. The failed write now
    # belongs to the finish event, after either type of worker reset.
    complete_arguments = b'\n\n'.join(frames[:-3]) + b'\n\n'
    for limit, ack in [(19, b'done'), (20, b'cancelled')]:
        body = json.dumps(dict(json.loads(tool_body), max_tokens=limit)).encode()
        for half_close in (False, True):
            prefix = disconnect('finish-disconnect', limit, body, len(frames) - 3, ack,
                                end_response=half_close)
            result, data = exchange('calls', limit, True, body, end_request=half_close)
            result.check_returncode()
            if prefix != complete_arguments or data != tool_sse:
                raise AssertionError((limit, half_close, prefix, data))
    print('PASS isolated tool finish disconnect or half-close before EOS and complete retry (4)')
    # With buffered JSON, the headers are the only visible bytes until
    # reset. Retry must match the exact two calls in the follow-up history.
    answer = json.loads(followup_body)['messages'][1]
    for limit, ack in [(19, b'done'), (20, b'cancelled')]:
        body = json.dumps(dict(json.loads(tool_body), max_tokens=limit, stream=False)).encode()
        prefix = disconnect('finish-disconnect', limit, body, 0, ack, end_response=True)
        result, data = exchange('calls', limit, False, body, end_request=True)
        result.check_returncode()
        if prefix or tool_choices(data) != [
                dict(index=0, message=answer, finish_reason='tool_calls')]:
            raise AssertionError((prefix, data))
    print('PASS isolated JSON header-only half-close and exact tool retry after done or cancelled (2)')
    for limit, ack in [(19, b'wrong final ack'), (20, b'wrong ack')]:
        body = json.dumps(dict(json.loads(tool_body), max_tokens=limit, stream=False)).encode()
        if disconnect('finish-reset', limit, body, 0, ack, end_response=True):
            raise AssertionError('published tool JSON before reset')
    print('PASS isolated JSON half-close plus wrong reset prevents any body write (2)')
    for limit, case in [(19, 'calls-reset'), (20, 'calls-reset'), (19, 'duplicate-ack'), (20, 'duplicate-ack')]:
        for stream in (False, True):
            body = json.dumps(dict(json.loads(tool_body), max_tokens=limit, stream=stream)).encode()
            result, data = exchange(case, limit, stream, body)
            failure = b'RuntimeError: unconfirmed resident HTTP reset (ack_match=False, worker_exit=0)'
            if (result.returncode != 1 or ('fixture ' + case).encode() not in result.stderr or
                    not result.stderr.rstrip().endswith(failure) or
                    data != (complete_arguments if stream else b'')):
                raise AssertionError((case, limit, data, result.stderr))
    print('PASS isolated wrong or duplicate reset withholds JSON and SSE completion after both read arguments (8)')
    # The 9- and 18-step budgets expire on the second byte, before EOS.
    # A confirmed done or cancelled cannot complete a truncated argument.
    for case, count, limit in [('first-path-eos', 7, 20), ('second-path-eos', 14, 20),
                               ('first-utf8-eos', 6, 20), ('second-utf8-eos', 13, 20),
                               ('first-utf8-eos', 6, 9), ('second-utf8-eos', 13, 18),
                               ('first-name-eos', 1, 20), ('second-name-eos', 8, 20)]:
        error = {'name': b'unexpected Tekken chat token', 'utf8': b'invalid UTF-8',
                 'path': b'expected a tool argument object'}[case.split('-')[1]]
        for stream in (False, True):
            body = json.dumps(dict(json.loads(tool_body), max_tokens=limit, stream=stream)).encode()
            result, data = exchange(case, limit, stream, body)
            visible = b'\n\n'.join(frames[:count]) + b'\n\n' if stream else b''
            if (result.returncode != 1 or data != visible or ('fixture ' + case).encode() not in result.stderr or
                    error not in result.stderr or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident HTTP delivery failed')):
                raise AssertionError((case, limit, stream, data, result.stderr))
    print('PASS early EOS or length inside read arguments withholds JSON and SSE completion (16)')
    # The launcher must confirm reset before finalizing the pending
    # character, whether stopping by length, final EOS or early EOS.
    for limit in (18, 19, 20):
        for stream in (False, True):
            body = json.dumps(dict(json.loads(tool_body), max_tokens=limit, stream=stream)).encode()
            result, data = exchange('second-utf8-reset', limit, stream, body)
            visible = b'\n\n'.join(frames[:13]) + b'\n\n' if stream else b''
            failure = b'RuntimeError: unconfirmed resident HTTP reset (ack_match=False, worker_exit=0)'
            if (result.returncode != 1 or data != visible or b'fixture second-utf8-reset' not in result.stderr or
                    b'invalid UTF-8' in result.stderr or not result.stderr.rstrip().endswith(failure)):
                raise AssertionError((limit, stream, data, result.stderr))
    print('PASS reset failure precedes truncated second tool UTF-8 validation at length or EOS (6)')
    # The first text delta is also the last one before EOS. Disconnect
    # before EOS, require its early-stop cancellation, then replay the
    # reverse-order results over a new connection without any tool deltas.
    prefix = disconnect('followup-disconnect', 20, followup_body)
    result, data = exchange('followup', 20, True, followup_body)
    result.check_returncode()
    frames = data.split(b'\n\n')
    if (len(frames) != 5 or frames[-2:] != [b'data: [DONE]', b''] or
            prefix != b'\n\n'.join(frames[:2]) + b'\n\n'):
        raise AssertionError((prefix, data))
    for frame, delta, reason in zip(frames, [{'role': 'assistant'}, {'content': 'a'}, {}],
                                    [None, None, 'stop']):
        if not frame.startswith(b'data: ') or tool_choices(frame[6:]) != [
                dict(index=0, delta=delta, finish_reason=reason)]:
            raise AssertionError(frame)
    print('PASS isolated reverse-result follow-up disconnect before EOS and text-only retry')

    # Later retries use this wire as the oracle. Validate the full envelope
    # first so a stale tool response cannot become the text-only baseline.
    followup_sse = data

    def retry_followup(body, limit, stream, *, end_request=False, case='followup', selected=False):
        result, retry = exchange(case, limit, stream, body, end_request=end_request, selected=selected)
        result.check_returncode()
        if stream:
            if retry != followup_sse:
                raise AssertionError(retry)
        elif tool_choices(retry) != [
                dict(index=0, finish_reason='stop', message=dict(role='assistant', content='a'))]:
            raise AssertionError(retry)

    # Swap only the two same-name calls' IDs. The new result order in
    # the prompt must follow the binding, not numeric ID or arrival order.
    reassigned = json.loads(followup_body)
    turns = reassigned['messages']
    left, right = turns[1]['tool_calls']
    left['id'], right['id'] = right['id'], left['id']
    reversed_results = turns.copy()
    reversed_results[2], reversed_results[3] = turns[3], turns[2]
    for arrival in (turns, reversed_results):
        for stream in (False, True):
            body = json.dumps(dict(reassigned, messages=arrival, stream=stream)).encode()
            retry_followup(body, 20, stream, end_request=True, case='followup-reassigned')
    print('PASS reassigned tool IDs bind exact result tokens in either arrival order, JSON and SSE (4)')

    # JSON escapes the NUL on the wire. The two IDs differ only after
    # that byte, and must still bind the original reverse-order results.
    binary = json.loads(followup_body)
    history = binary['messages']
    for i, call in enumerate(history[1]['tool_calls']):
        call['id'] = history[3 - i]['tool_call_id'] = 'read\0' + str(i)
    partial = disconnect('followup-before-text', 20, json.dumps(binary).encode(), 1, end_response=True)
    if partial != frames[0] + b'\n\n':
        raise AssertionError(partial)
    for stream in (False, True):
        truncated = history.copy()
        truncated[2] = dict(history[2], tool_call_id='read')
        bad = json.dumps(dict(binary, messages=truncated, stream=stream)).encode()
        exchange('reject-history', 20, stream, bad, end_request=True)
        retry_followup(json.dumps(dict(binary, stream=stream)).encode(), 20, stream, end_request=True)
    print('PASS NUL-bearing IDs survive half-close, reject truncated results and retry in JSON and SSE')

    # A declared tool is still illegal inside the hidden prefix. Only
    # the SSE role is visible, even at the worker's last step.
    for stream in (False, True):
        for limit in (3, 20):
            body = json.dumps(dict(json.loads(followup_body), max_tokens=limit, stream=stream)).encode()
            result, partial = exchange('followup-hidden-call', limit, stream, body, end_request=True)
            if (result.returncode != 1 or partial != (frames[0] + b'\n\n' if stream else b'') or
                    b'fixture followup-hidden-call' not in result.stderr or
                    b'unexpected Tekken chat token' not in result.stderr or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident HTTP delivery failed')):
                raise AssertionError((stream, limit, partial, result.stderr))
            retry_followup(body, limit, stream)
            # Preserve the illegal [TOOL_CALLS] token as the first failure
            # even when the reset is swapped and the worker also fails.
            for case, status in [('followup-hidden-reset', 0), ('followup-hidden-reset-exit', 7)]:
                failed, visible = exchange(case, limit, stream, body, end_request=True)
                reset = f'RuntimeError: unconfirmed resident HTTP reset (ack_match=False, worker_exit={status})'
                if (failed.returncode != 1 or visible != partial or ('fixture ' + case).encode() not in failed.stderr or
                        b'unexpected Tekken chat token; cancellation unconfirmed' not in failed.stderr or
                        not failed.stderr.rstrip().endswith(reset.encode())):
                    raise AssertionError((case, stream, limit, visible, failed.stderr))
    print('PASS illegal call inside hidden follow-up with confirmed reset and text-only retries (4)')
    print('PASS hidden call error survives wrong final or early reset and worker exit (8)')

    # Once the answer has started as text, a declared tool must not
    # change its type. The retry uses the other transport on a new socket.
    for stream in (False, True):
        for limit in (2, 20):
            payload = dict(json.loads(followup_body), max_tokens=limit, stream=stream)
            failed, partial = exchange('followup-mixed-call', limit, stream, json.dumps(payload).encode(),
                                       end_request=True)
            if (failed.returncode != 1 or partial != (prefix if stream else b'') or
                    b'fixture followup-mixed-call' not in failed.stderr or
                    b'unexpected Tekken chat token' not in failed.stderr or
                    not failed.stderr.rstrip().endswith(b'RuntimeError: resident HTTP delivery failed')):
                raise AssertionError((stream, limit, partial, failed.stderr))
            retry_followup(json.dumps(dict(payload, stream=not stream)).encode(), limit, not stream)
    print('PASS mixed text and tool after reverse results preserves only text before cross-format retry (4)')

    # Corrupt only the returned IDs of the two same-name calls. Neither a
    # partial history nor a duplicate or foreign result may reach generation.
    history = json.loads(followup_body)['messages']
    second, first = history[2:4]
    for stream in (False, True):
        for results in ([second], [second, dict(first, tool_call_id=second['tool_call_id'])],
                        [second, dict(first, tool_call_id='999999999')]):
            invalid = history[:2] + results + history[4:]
            body = json.dumps(dict(json.loads(followup_body), messages=invalid, stream=stream)).encode()
            exchange('reject-history', 20, stream, body, end_request=True)
        body = json.dumps(dict(json.loads(followup_body), stream=stream)).encode()
        retry_followup(body, 20, stream)
    print('PASS missing, duplicate and foreign tool results rejected before worker (6), exact retries (2)')
    # The budget includes every tool and result control ID. The worker
    # still needs exactly one cancel on the early EOS at the valid limit.
    budget = 2048 - len(TOOL_HISTORY)
    for stream in (False, True):
        turn = dict(json.loads(followup_body), stream=stream)
        overflow = json.dumps(dict(turn, max_tokens=budget + 1)).encode()
        exchange('reject-history', budget + 1, stream, overflow)
        body = json.dumps(dict(turn, max_tokens=budget)).encode()
        retry_followup(body, budget, stream, end_request=True)
    print('PASS reverse-result context overflow at 2049 rejected (2), exact 2048 and early EOS accepted (2)')
    # Keep both real tool results in reverse arrival order. Fill only the
    # final user turn, then reserve exactly two positions for text and EOS.
    for stream in (False, True):
        turn = dict(json.loads(followup_body), stream=stream, max_tokens=2)
        last = turn['messages'][-1]
        last['content'] += ' a' * (32766 - len(TOOL_HISTORY))
        exact = json.dumps(turn).encode()
        last['content'] += ' a'
        exchange('reject-history', 2, stream, json.dumps(turn).encode(), selected=True)
        retry_followup(exact, 2, stream, end_request=True, case='followup-selected', selected=True)
    print('PASS selected HTTP reverse results 32769 rejected, 32766+2 JSON and SSE retries (4)')
    # The role precedes generation. Cancel on the first attempted content
    # write and check that the retry delivers the entire text exactly once.
    for half_close in (False, True):
        role = disconnect('followup-before-text', 20, followup_body, 1, end_response=half_close)
        result, retry = exchange('followup', 20, True, followup_body, end_request=half_close)
        result.check_returncode()
        if role != frames[0] + b'\n\n' or retry != data:
            raise AssertionError((half_close, role, retry))
    print('PASS reverse-result follow-up disconnect or half-close before first text and exact retry (2)')
    # Unlike losing the finish, the first content write already failed
    # when the worker answers cancel with done. Preserve both errors.
    for half_close in (False, True):
        role = disconnect('followup-before-text-reset', 20, followup_body, 1,
                          b'wrong ack', end_response=half_close)
        if role != frames[0] + b'\n\n':
            raise AssertionError((half_close, role))
    print('PASS first follow-up write and wrong cancellation ack both reported (2)')
    for limit in (1, 20):
        body = json.dumps(dict(json.loads(followup_body), max_tokens=limit)).encode()
        for case in ('followup-short-ack', 'followup-double-ack', 'followup-ack-exit'):
            role = disconnect(case, limit, body, 1, case.encode(), end_response=True)
            if role != frames[0] + b'\n\n':
                raise AssertionError((limit, case, role))
    print('PASS half-close on first text rejects short, duplicate or failed-worker reset at both limits (6)')
    # Keep the request direction open at the first text delta, then use
    # a fresh socket with only the request direction closed for the retry.
    half = disconnect('followup-disconnect', 20, followup_body, end_response=True)
    result, retry = exchange('followup', 20, True, followup_body, end_request=True)
    result.check_returncode()
    if half != prefix or retry != data:
        raise AssertionError((half, retry))
    print('PASS isolated reverse-result follow-up half-close and exact text-only retry')
    for limit, ack in [(2, b'wrong final ack'), (20, b'wrong ack')]:
        body = json.dumps(dict(json.loads(followup_body), max_tokens=limit)).encode()
        half = disconnect('followup-finish-reset', limit, body, ack=ack, end_response=True)
        if half != prefix:
            raise AssertionError((limit, half))
    print('PASS follow-up half-close after first text and wrong reset withholds SSE finish (2)')
    # An accepted reverse-order tool history must not expose the buffered
    # answer if the peer stops reading after the HTTP headers. Compare the
    # next connection against the exact text-only turn, including final EOS.
    for limit, ack, bad in [(2, b'done', b'wrong final ack'), (20, b'cancelled', b'wrong ack')]:
        body = json.dumps(dict(json.loads(followup_body), stream=False, max_tokens=limit)).encode()
        for case, expected_ack in [('followup-disconnect', ack), ('followup-finish-reset', bad)]:
            if disconnect(case, limit, body, 0, expected_ack, end_response=True):
                raise AssertionError((case, limit, 'premature follow-up JSON'))
            retry_followup(body, limit, False, end_request=True)
    print('PASS JSON reverse-result half-close with correct or swapped reset and text-only retry (4)')
    for stream in (False, True):
        body = json.dumps(dict(json.loads(followup_body), stream=stream)).encode()
        for case, matched in [('followup-reset-exit', False), ('followup-exit', True)]:
            result, data = exchange(case, 20, stream, body)
            failure = f'RuntimeError: unconfirmed resident HTTP reset (ack_match={matched}, worker_exit=7)'
            if (result.returncode != 1 or ('fixture ' + case).encode() not in result.stderr or
                    not result.stderr.rstrip().endswith(failure.encode()) or data != (prefix if stream else b'')):
                raise AssertionError((case, stream, data, result.stderr))
    print('PASS failed follow-up worker withholds JSON and SSE completion with either acknowledgment (4)')
    # [TOOL_CALLS], four name bytes, [ARGS], nine ASCII bytes, two
    # incomplete UTF-8 bytes. Only role, call ID and ASCII may be visible.
    body = json.dumps(dict(json.loads(followup_body), max_tokens=32)).encode()
    prefix = disconnect('split-disconnect', 32, body, 11)
    result, data = exchange('split-name', 32, True, body)
    result.check_returncode()
    frames = data.split(b'\n\n')
    if prefix != b'\n\n'.join(frames[:11]) + b'\n\n':
        raise AssertionError((prefix, data))
    events = tool_events(frames)
    call, = events[1]['delta']['tool_calls']
    if call['index'] != 0 or not call['id'] or call['function'] != dict(name='read', arguments=''):
        raise AssertionError(call)
    deltas = [dict(tool_calls=[dict(index=0, function=dict(arguments=ch))]) for ch in '{"path":"你"}']
    if [event['delta'] for event in events[2:-1]] != deltas:
        raise AssertionError(events)
    print('PASS isolated split UTF-8 tool write failure and complete single-character replay')
    # Reassign the second historical ID and its reverse-order result.
    # The worker still sees the exact same 108 tokens. A failed SSE write
    # must not consume the only hole before the next occupied ID.
    sparse = json.loads(body)
    sparse['messages'][1]['tool_calls'][1]['id'] = '000000003'
    sparse['messages'][2]['tool_call_id'] = '000000003'
    wire = json.dumps(sparse).encode()
    partial = disconnect('split-disconnect', 32, wire, 11, end_response=True)
    for limit, wrong in [(18, b'wrong final ack'), (32, b'wrong ack')]:
        payload = json.dumps(dict(sparse, max_tokens=limit)).encode()
        if disconnect('split-reset', limit, payload, 11, wrong, end_response=True) != partial:
            raise AssertionError(('split-call reset changed the visible prefix', limit))
    print('PASS sparse call ID and UTF-8 write error preserved across wrong done or cancelled (2)')
    result, retry = exchange('split-name', 32, True, wire, end_request=True)
    result.check_returncode()
    expected = dict(id='000000002', type='function', function=dict(name='read', arguments=''))
    actual = retry.split(b'\n\n')
    if (partial != b'\n\n'.join(actual[:11]) + b'\n\n' or actual[:1] != frames[:1] or
            actual[2:] != frames[2:] or not actual[1].startswith(b'data: ') or
            tool_choices(actual[1][6:]) != [dict(index=0, finish_reason=None, delta=dict(
                tool_calls=[dict(expected, index=0)]))]):
        raise AssertionError((partial, retry))
    buffered = json.dumps(dict(sparse, stream=False)).encode()
    result, data = exchange('split-name', 32, False, buffered, end_request=True)
    result.check_returncode()
    expected['function']['arguments'] = '{"path":"你"}'
    if tool_choices(data) != [dict(index=0, finish_reason='tool_calls', message=dict(
            role='assistant', content=None, tool_calls=[expected]))]:
        raise AssertionError(data)
    print('PASS sparse history preserves free tool ID after half-close and SSE/JSON retries')
    # A second call in the same retry must skip the next occupied ID,
    # not just increment the first free one. Keep every other frame intact.
    pair = [dict(c, id=new_id) for c, new_id in zip(answer['tool_calls'], ('000000002', '000000004'))]
    expected_wire = tool_sse.replace(b'"000000002"', b'"000000004"').replace(b'"000000001"', b'"000000002"')
    for limit in (19, 20):
        for stream in (False, True):
            payload = json.dumps(dict(sparse, max_tokens=limit, stream=stream)).encode()
            result, data = exchange('followup-pair', limit, stream, payload, end_request=True)
            result.check_returncode()
            if stream:
                if data != expected_wire:
                    raise AssertionError(data)
            elif tool_choices(data) != [dict(index=0, finish_reason='tool_calls', message=dict(
                    role='assistant', content=None, tool_calls=pair))]:
                raise AssertionError(data)
    print('PASS two new tool IDs skip occupied IDs in reverse-result history at final or early EOS (4)')
    # Stop just before a new ID would be published after reverse-order
    # results. A fresh text-only reply must not inherit either pending call.
    for case, step, count in [('followup-pair-first', 3, 1), ('followup-pair-second', 12, 8)]:
        expected = b'\n\n'.join(expected_wire.split(b'\n\n')[:count]) + b'\n\n'
        for limit, ack in [(step, b'done'), (20, b'cancelled')]:
            payload = json.dumps(dict(sparse, max_tokens=limit)).encode()
            partial = disconnect(case, limit, payload, count, ack, end_response=True)
            if partial != expected:
                raise AssertionError((case, limit, partial))
            retry_followup(json.dumps(dict(sparse, max_tokens=limit, stream=False)).encode(),
                           limit, False, end_request=True)
    print('PASS sparse follow-up interrupted before either tool ID then clean JSON text retry (4)')
    # The first complete call is already visible. A missing newline or
    # repeated acknowledgement must not turn it into a completed reply.
    # A correct acknowledgement still requires a successful worker exit.
    for limit in (12, 20):
        payload = json.dumps(dict(sparse, max_tokens=limit)).encode()
        for case in ('followup-pair-double-ack', 'followup-pair-short-ack', 'followup-pair-ack-exit'):
            partial = disconnect(case, limit, payload, 8, case.encode(), end_response=True)
            if partial != b'\n\n'.join(expected_wire.split(b'\n\n')[:8]) + b'\n\n':
                raise AssertionError((case, limit, partial))
            retry_followup(payload, limit, True, end_request=True)
    print('PASS bad reset or failed worker at second sparse ID preserves half-close failure and first call (6)')
    print('PASS new SSE connection after bad reset or failed worker replays only the follow-up text (6)')

    # Re-enter tool mode with the pair from the successful retry as
    # history. IDs 2 and 4 are now occupied, while 1 and 3 are free.
    # The order, arguments and exact 108 prompt IDs must not change.
    next_turn = json.loads(followup_body)
    messages = next_turn['messages']
    messages[1]['tool_calls'] = pair
    messages[2]['tool_call_id'] = pair[1]['id']
    messages[3]['tool_call_id'] = pair[0]['id']
    next_pair = [dict(call, id=new_id) for call, new_id in zip(pair, ('000000001', '000000003'))]
    for stream in (False, True):
        # Delayed results from the old 1/3 history have the same names,
        # arguments and content. Neither ID is valid for this turn yet.
        for position in (2, 3):
            stale = messages.copy()
            stale[position] = sparse['messages'][position]
            invalid = json.dumps(dict(next_turn, messages=stale, stream=stream)).encode()
            exchange('reject-history', 20, stream, invalid, end_request=True)
        body = json.dumps(dict(next_turn, stream=stream)).encode()
        result, data = exchange('followup-pair', 20, stream, body, end_request=True)
        result.check_returncode()
        if stream:
            if data != tool_sse.replace(b'"000000002"', b'"000000003"'):
                raise AssertionError(data)
        elif tool_choices(data) != [dict(index=0, finish_reason='tool_calls', message=dict(
                role='assistant', content=None, tool_calls=next_pair))]:
            raise AssertionError(data)
    print('PASS delayed results for either previous sparse tool ID rejected before launch (4)')
    print('PASS tool mode after text retry allocates IDs from the new history in JSON and SSE (2)')


def check_request_tools(buffered, streamed, request, history):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bench'))
    from chat_resident import valid_json_object, valid_stream

    # A later valid JSON call can still name a function that this user
    # never offered. Check both replies against the same per-turn list.
    for stream, reply in ((False, buffered), (True, streamed)):
        def valid(payload, body):
            if stream:
                return valid_stream(payload, True, request=body)
            return valid_json_object(payload, request=body)

        body = dict(request, stream=stream)
        # Tekken closes the previous argument object at the next tool
        # marker. At a length stop only the last object may be incomplete.
        limited = reply.replace(b'"finish_reason":"tool_calls"', b'"finish_reason":"length"')
        # Both arguments end in a closing brace inside a JSON string.
        first, middle, last = limited.split(b'}"')
        partial = first + b'}"' + middle + b'"' + last
        broken = first + b'"' + middle + b'}"' + last
        unnamed = limited.replace(b'"name":"read",', b'')
        if (limited == reply or unnamed == limited or not valid(limited, body)
                or not valid(partial, body) or valid(broken, body)
                or valid(unnamed, dict(body, tools=[])) or not valid(broken, dict(stream=stream))):
            raise AssertionError('wrong native tool boundary on length stop')
        # A complete pair of calls is unusable as history if the native
        # assistant message lost its role or its initial SSE event.
        if stream:
            _, _, missing_role = reply.partition(b'\n\n')
        else:
            obj = json.loads(reply)
            del obj['choices'][0]['message']['role']
            missing_role = json.dumps(obj).encode()
        if (valid(missing_role, body) or not valid(missing_role, dict(stream=stream))
                or not valid(reply, body)):
            raise AssertionError('wrong role binding on a native tool response')
        # All frames may agree with each other and still belong to a
        # different model. Keep unbound framing replays independent.
        bound = dict(body, model='Nano')
        other = reply.replace(b'"Nano"', b'"Other"')
        if (valid(other, bound) or not valid(reply, bound) or not valid(other, body) or
                not valid(other, dict(model='Nano', stream=stream))):
            raise AssertionError('wrong model binding on a buffered tool response')
        # A clean reset and even [DONE] cannot make metadata alone a
        # reply. Keep standalone replays and usage after a real finish.
        for obj in (b'{}', b'{"usage":{"total_tokens":5}}', b'{"content":"lost"}',
                    b'{"choices":[{"finish_reason":"stop"}]}'):
            packet = b'data: ' + obj + b'\n\ndata: [DONE]\n\n' if stream else obj
            if valid(packet, body) or not valid(packet, dict(stream=stream)):
                raise AssertionError('wrong handling of a response without an assistant message')
        if stream:
            # A length stop can precede the first visible token, but
            # ChatResponse::start still emits the assistant role.
            role = b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            end = b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n'
            if valid(end, body) or not valid(role + end, body):
                raise AssertionError('lost the initial assistant delta on an empty answer')
            text = b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            native_end = end.replace(b'{"choices"', b'{"object":"chat.completion.chunk","choices"')
            if (valid(text + native_end, body) or valid(text + role + native_end, body) or
                    not valid(role + text + native_end, body) or not valid(text + end, body)):
                raise AssertionError('late completion header lost track of the initial assistant role')
            # A cancelled response can have the same headers as its retry.
            # Never prepend old text to the retry's complete tool calls.
            if (valid(role + text + reply, body) or valid(role + text + role + native_end, body)
                    or not valid(reply, body) or not valid(role + text + reply, dict(stream=True))):
                raise AssertionError('joined two assistant turns across a retry')
            # A delayed second introduction can precede the retry's first
            # one. Both calls still have valid IDs and complete arguments.
            frames = reply.split(b'\n\n')
            events = tool_events(frames)
            first, second = [i for i, event in enumerate(events)
                             if any('type' in call for call in event['delta'].get('tool_calls', []))]
            # Leave all arguments after both introductions.
            frames.insert(first, frames.pop(second))
            swapped = b'\n\n'.join(frames)
            truncated = swapped.replace(b'"finish_reason":"tool_calls"', b'"finish_reason":"length"')
            for wire in (swapped, truncated):
                if valid(wire, body) or not valid(wire, dict(stream=True)):
                    raise AssertionError('wrong tool declaration order on native SSE retry')
            partial = b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a"}]}}]}\n\n'
            for call in (dict(index=0), dict(index=0, function={}),
                         dict(index=0, type='function', function=dict(arguments=''))):
                fragment = dict(choices=[dict(delta=dict(tool_calls=[call]))])
                slot = b'data: ' + json.dumps(fragment).encode() + b'\n\n'
                if (valid(slot + end, body) or not valid(slot + end, dict(stream=True)) or
                        not valid(slot + partial + end, body)):
                    raise AssertionError('confused an empty tool slot with a partial call')
            trace = b': ping\n\ndata: {"trace":1}\n\n'
            usage = b'data: {"choices":[],"usage":{"total_tokens":5}}\n\n'
            done = b'data: [DONE]\n\n'
            retry = trace + reply.removesuffix(done) + usage + done
            if valid(b'data: {"model":"Other"}\n\n' + retry, bound):
                raise AssertionError('accepted the wrong model in SSE metadata')
            # A delayed usage record from the cancelled turn can arrive
            # before or after the retry, even without an empty choices list.
            for fields, matches in ((dict(id='previous'), False), (dict(created=2), False),
                                    (dict(id='id', created=1), True)):
                record = dict(usage=dict(total_tokens=5), **fields)
                event = b'data: ' + json.dumps(record).encode() + b'\n\n'
                for wire in (event + reply, reply.removesuffix(done) + event + done):
                    if valid(wire, body) != matches or not valid(wire, dict(stream=True)):
                        raise AssertionError('wrong usage binding on tool retry')
            if (valid_stream(trace, False, request=request) or
                    not valid_stream(retry, False, request=request) or not valid(retry, body)):
                raise AssertionError('inferred SSE lost a choice or rejected metadata')

        first, name, last = reply.rpartition(b'"read"')
        if not name or b'"read"' not in first:
            raise AssertionError('expected two read calls')
        changed = first + b'"write"' + last
        if (valid(changed, body) or valid(reply, dict(body, tools=[])) or
                valid(reply, dict(messages=body['messages'], stream=stream))):
            raise AssertionError('accepted an undeclared generated tool')
        write = dict(type='function', function=dict(name='write', description='Write',
                                                    parameters=dict(type='object')))
        if not valid(changed, dict(body, tools=[write, *body['tools']])) or not valid(reply, body):
            raise AssertionError('rejected declared tools on retry')

        # Keep the same names, arguments and reverse-order results. A
        # response replayed against its own history needs fresh IDs.
        followup = dict(body, messages=history)
        new = reply.replace(b'"000000001"', b'"000000003"').replace(b'"000000002"', b'"000000004"')
        for fresh, old in ((b'"000000003"', b'"000000001"'), (b'"000000004"', b'"000000002"')):
            if valid(new.replace(fresh, old), followup):
                raise AssertionError('accepted a historical tool ID')
        if not valid(new, followup) or not valid(reply, body):
            raise AssertionError('historical ID leaked into another request')


def tool_replay(command, root):
    check_duplicate_tool_fields()
    check_tool_choice_indices()
    check_tool_headers()
    check_tool_retry_frames()
    check_buffered_tool_headers()
    check_http_framing()
    tool = dict(type='function', function=dict(name='read', description='Read a file', parameters=dict(
        type='object', properties=dict(path=dict(type='string')), required=['path'])))
    first = dict(role='user', content='Read a and b.')

    def run(case, messages, stream):
        limit = 32 if case == 'split-name' else 20
        request = dict(model='Nano', messages=messages, tools=[tool], stream=stream, max_tokens=limit)
        result = subprocess.run(command, input=json.dumps(request).encode(), timeout=20, capture_output=True,
                                env=dict(os.environ, CHAT_FIXTURE=case, CHAT_ROOT=root, CHAT_LIMIT=str(limit)))
        if ('fixture ' + case).encode() not in result.stderr:
            raise ValueError((case, result.stderr))
        return result

    result = run('calls', [first], False)
    result.check_returncode()
    buffered = result.stdout
    choice, = tool_choices(buffered)
    answer = choice['message']
    calls = answer['tool_calls']
    if (choice['finish_reason'] != 'tool_calls' or answer['content'] is not None or
            len({c['id'] for c in calls}) != 2 or
            [c['function'] for c in calls] != [dict(name='read', arguments=json.dumps(dict(path=p)))
                                              for p in ('a', 'b')]):
        raise ValueError('wrong generated calls')
    result = run('calls', [first], True)
    result.check_returncode()
    tool_sse = result.stdout
    # Reuse the native two-call reply after reset. If stream was omitted,
    # a complete finish_reason cannot make up for a lost final [DONE].
    from test_chat_prompt import launch
    inferred = ': keepalive\n\n' + tool_sse.decode()
    truncated = inferred.removesuffix('data: [DONE]\n\n')
    result, data = launch(False, '2 0\n', 'json:' + truncated)
    if (result.returncode != 1 or result.stdout or data or
            not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
        raise AssertionError((result, data))
    result, data = launch(False, '2 0\n', 'json:' + inferred)
    if result.returncode or data or result.stdout != inferred.encode():
        raise AssertionError((result, data))
    frames = tool_sse.split(b'\n\n')
    events = tool_events(frames)
    # If both introductions disappear the argument fragments can still
    # parse, but no result can be matched to its original call ID.
    damaged = [frame for frame, event in zip(frames, events)
               if not any('id' in call for call in event['delta'].get('tool_calls', []))]
    if len(damaged) != len(events) - len(calls):
        raise AssertionError('wrong number of tool introductions')
    incomplete = b'\n\n'.join(damaged + frames[-2:]).decode()
    result, data = launch(False, '2 0\n', 'stream:' + incomplete, body=b'{"stream":true}')
    if (result.returncode != 1 or result.stdout or data or
            not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
        raise AssertionError('accepted stream that lost all tool introductions')
    result, data = launch(False, '2 0\n', 'stream:' + tool_sse.decode(), body=b'{"stream":true}')
    if result.returncode or data or result.stdout != tool_sse:
        raise AssertionError('changed complete tool stream on retry')
    merged = []
    for event in events[1:-1]:
        piece, = event['delta']['tool_calls']
        index = piece.pop('index')
        if 'id' in piece:
            if index != len(merged):
                raise ValueError('wrong tool index')
            merged.append(piece)
        else:
            merged[index]['function']['arguments'] += piece['function']['arguments']
    if merged != calls:
        raise ValueError('stream differs from complete calls')
    history = [first, answer, dict(role='tool', tool_call_id=calls[1]['id'], content='second'),
               dict(role='tool', tool_call_id=calls[0]['id'], content='first'),
               dict(role='user', content='What was in a?')]
    check_request_tools(buffered, tool_sse, dict(messages=[first], tools=[tool]), history)
    result = run('followup', history, False)
    result.check_returncode()
    if tool_choices(result.stdout) != [
            dict(index=0, finish_reason='stop', message=dict(role='assistant', content='a'))]:
        raise ValueError('tool history leaked into answer')
    result = run('split-name', history, False)
    result.check_returncode()
    choice, = tool_choices(result.stdout)
    call, = choice['message']['tool_calls']
    if (choice['finish_reason'] != 'tool_calls' or call['id'] in {c['id'] for c in calls} or
            call['function'] != dict(name='read', arguments='{"path":"你"}')):
        raise ValueError('split tool name, UTF-8 argument or previous call ID leaked')
    print('PASS split tool name and UTF-8 argument with fresh ID after reverse results (1)')
    for stream in (False, True):
        for case in ('wrong-name', 'bad-json'):
            result = run(case, [first], stream)
            if not result.returncode or result.stdout:
                raise ValueError('invalid tool generation accepted')
    print('PASS two same-name calls, JSON/SSE, reverse results and follow-up (3), rejection (4)')
    for stream in (False, True):
        for case, messages in [('calls-reset', [first]), ('followup-reset-exit', history)]:
            result = run(case, messages, stream)
            if (result.returncode != 1 or result.stdout or b'resident reset unconfirmed' not in result.stderr):
                raise AssertionError((case, stream, result.stdout, result.stderr))
        result = run('followup-exit', history, stream)
        if (result.returncode != 1 or result.stdout or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident worker failed')):
            raise AssertionError((stream, result.stdout, result.stderr))
    print('PASS CLI wrong reset or failed worker withholds complete calls and their follow-up (6)')
    body = dict(model='Nano', messages=[first], tools=[tool], stream=True, max_tokens=20)
    return json.dumps(body).encode(), tool_sse, json.dumps(dict(body, messages=history)).encode()


def premature_image_output():
    from test_resident_image import CASES, CHECKPOINT
    script = Path(__file__).resolve()
    command = [sys.executable, '-B', script.parents[1] / 'bench' / 'chat_resident.py',
               script.with_name('test_resident_image.py'), script, CHECKPOINT]
    case = next(i for i, (_, size, _) in enumerate(CASES) if size == 1 << 20)
    client, server = socket.socketpair()
    with client, server:
        result = subprocess.run([*command, '--http-fd', str(server.fileno())], stdin=subprocess.DEVNULL,
                                pass_fds=(server.fileno(),), capture_output=True, timeout=15,
                                env=dict(os.environ, IMAGE_CASE=str(case), CHAT_FIXTURE='premature-image-output'))
        server.close()
        client.settimeout(2)
        if (result.returncode != 1 or result.stdout or client.recv(1) or
                b'fixture image reader closed' not in result.stderr or
                not result.stderr.rstrip().endswith(b'ValueError: premature resident image reply')):
            raise AssertionError(result)
    print('PASS HTTP premature output during 1 MiB image submission rejected without blocking')


def replay_images(codec, root):
    premature_image_output()
    from resident_frames import image_request
    for stream in (False, True):
        for history in (False, True):
            body = image_request(stream, history=history)
            result = subprocess.run([codec, '--resident-step', root],
                                    input=body + b'\n1097\n2\ndone\n',
                                    capture_output=True, timeout=20, check=True)
            command = b'image 2 %d\n' % len(body) + body + b'next\nresponse\n'
            if not result.stdout.startswith(command):
                raise AssertionError('image prompt or final reset changed')
            reply = result.stdout[len(command):]
            if stream:
                if not reply.endswith(b'data: [DONE]\n\n'):
                    raise AssertionError('missing image SSE termination')
            elif json.loads(reply)['choices'][0]['finish_reason'] != 'stop':
                raise AssertionError('expected EOS after image prefill')
    print('PASS image framing and final EOS with the pinned vocabulary (4)')


if __name__ == '__main__':
    if sys.argv[1] == '--resident-step':
        worker()
    elif sys.argv[1] == '--images':
        replay_images(*sys.argv[2:])
    else:
        replay(*sys.argv[1:])
