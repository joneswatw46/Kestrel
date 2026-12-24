#!/usr/bin/env python3
"""Exercise both launcher entry points with local codec and worker stand-ins."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def split_command(line):
    # Write each byte separately, including the final LF. Only protocol
    # outcomes are asserted, independent of the pipe's actual read sizes.
    for i in range(len(line)):
        os.write(1, line[i:i+1])
        time.sleep(0.002)


def token_case():
    name, _, value = os.environ['TOKEN'].partition(':')
    if name in ('json', 'nonstream', 'premature', 'premature-final', 'premature-step'):
        return 'eof-reset'
    return value if name in ('tail', 'exit', 'cr', 'empty', 'utf8', 'utf8-exit', 'misordered',
                             'sse', 'sse-exit', 'sse-both-exit', 'sse-done-exit',
                             'ack-tail-exit', 'ack-nul', 'ack-crlf', 'ack-split',
                             'ack-split-exit', 'ack-overlong', 'extra-next', 'extra-cancel') else os.environ['TOKEN']


def codec(http):
    expected = b'{}'.ljust(1 << 20) if os.environ['TOKEN'] == 'max-body' else b'{}'
    if os.environ['TOKEN'].startswith('stream:'):
        expected = b'{"stream":true}'
    elif os.environ['TOKEN'].startswith('nonstream:'):
        expected = b'{"stream":false}'
    if not http and sys.stdin.buffer.readline() != expected + b'\n':
        raise ValueError('missing request')
    if http and os.environ['TOKEN'] in ('rejected', 'rejected-exit'):
        # The codec answers admission failures directly on the inherited
        # socket. No prompt on stdout must also mean no worker launch.
        os.write(int(sys.argv[3]), b'400 Bad Request')
        if os.environ['TOKEN'] == 'rejected-exit':
            raise SystemExit(7)
        return
    if os.environ['PROMPT'] == 'oversize':
        # Never terminate the line. A bounded launcher must close its
        # reader without waiting for the producer to finish writing.
        try:
            os.write(1, b'1')
            for _ in range(128):
                os.write(1, b' 0' * 4096)
        except BrokenPipeError:
            if sys.stdin.buffer.read():
                raise ValueError('reply to incomplete prompt')
            print('codec drained', file=sys.stderr)
        return
    sys.stdout.buffer.write(os.environ['PROMPT'].encode())
    sys.stdout.buffer.flush()
    if not os.environ['PROMPT'].endswith('\n'):
        return
    token = sys.stdin.buffer.readline(10)
    if os.environ['TOKEN'] == 'blank-action':
        if token != b'42\n':
            raise ValueError('missing initial ID')
        os.write(1, b'next\n\ncancel\n')
        if sys.stdin.buffer.read() == b'2\n':
            print('codec EOF after second ID', file=sys.stderr)
        return
    if os.environ['TOKEN'] == 'bad-action-exit':
        if token != b'42\n':
            raise ValueError('missing initial ID')
        os.write(1, b'skip\n')
        if not sys.stdin.buffer.read():
            print('codec EOF after skip', file=sys.stderr)
        return
    if os.environ['TOKEN'] in ('early-response', 'early-clean', 'after-cancel', 'after-final', 'double-cancel'):
        if token != b'42\n':
            raise ValueError('missing initial ID')
        # A response marker cannot replace the action owed to the worker.
        actions = {'after-cancel': b'cancel\nnext\n', 'after-final': b'next\n',
                   'double-cancel': b'cancel\ncancel\n'}
        os.write(1, actions.get(os.environ['TOKEN'], b'') + b'response\ninvalid')
        return
    if os.environ['TOKEN'].startswith(('action:', 'action-exit:')):
        if token != b'42\n':
            raise ValueError('missing initial ID')
        try:
            os.write(1, os.environ['TOKEN'].partition(':')[2].encode())
            for _ in range(128):
                os.write(1, b'x' * 8192)
        except BrokenPipeError:
            if not sys.stdin.buffer.read():
                print('codec drained after action', file=sys.stderr)
        return
    if os.environ['TOKEN'].startswith('next:'):
        if token != b'262143\n':
            raise ValueError('missing initial ID')
        print('next', flush=True)
        if not sys.stdin.buffer.read():
            print('codec EOF after next', file=sys.stderr)
        return
    case = token_case()
    if case == 'eof-reset':
        count = int(os.environ['PROMPT'].split()[0])
        if token != b'42\n':
            raise ValueError('missing initial ID')
        if count == 2:
            print('next', flush=True)
            if sys.stdin.buffer.readline() != b'2\n':
                raise ValueError('missing final ID')
        if count == 3:
            print('cancel', flush=True)
        if os.environ['TOKEN'].startswith('extra-'):
            # This command arrives before the reset, but no step remains.
            print(os.environ['TOKEN'].split(':')[0].removeprefix('extra-'), flush=True)
        ack = b'cancelled\n' if count == 3 else b'done\n'
    elif case in ('full', 'one-extra', 'one-short', 'final-cancel'):
        if token != b'0\n':
            raise ValueError('missing first ID')
        for step in range(1, 2046 if case == 'one-short' else 2047):
            print('next', flush=True)
            if sys.stdin.buffer.readline() != f'{step}\n'.encode():
                raise ValueError('wrong step')
        if case == 'one-short':
            # One next is still owed, even though 2,046 IDs were received.
            os.write(1, b'response\ninvalid')
            return
        if case in ('one-extra', 'final-cancel'):
            action = b'next' if case == 'one-extra' else b'cancel'
            os.write(1, action + b'\nresponse\ninvalid')
            return
        ack = b'done\n'
    elif case in ('split', 'paired') or case.startswith('partial:'):
        if token != b'42\n':
            raise ValueError('missing initial ID')
        if case == 'paired':
            os.write(1, b'next\ncancel\n')
        else:
            split_command(b'next\n')
        if sys.stdin.buffer.readline() != b'2\n':
            raise ValueError('missing second EOS')
        if case.startswith('partial:') and case != 'partial:response':
            os.write(1, case.removeprefix('partial:').encode())
            print('partial action sent', file=sys.stderr)
            return
        if case != 'paired':
            split_command(b'cancel\n')
        ack = b'cancelled\n'
    elif case in ('eos', 'double-response', 'response-content') or case.startswith(('second:', 'stream:')):
        if token != b'2\n':
            raise ValueError('missing EOS')
        print('cancel', flush=True)
        ack = b'cancelled\n'
    elif token and case not in ('42', 'final-double-response', 'max-body'):
        print('forwarded', file=sys.stderr)
        return
    elif token == b'42\n':
        ack = b'done\n'
    else:
        return
    received = sys.stdin.buffer.read()
    if os.environ['TOKEN'].startswith(('ack-tail-exit:', 'ack-nul:', 'ack-crlf:',
                                       'ack-split-exit:', 'ack-overlong:')):
        if received:
            raise ValueError('forwarded unconfirmed reset')
        print('codec EOF without reset', file=sys.stderr)
        return
    if received == ack:
        if os.environ['TOKEN'].startswith('extra-'):
            print('codec saw exact reset after extra action', file=sys.stderr)
        elif os.environ['TOKEN'].startswith('tail:'):
            # HTTP has no stdout payload after either reset. The launcher
            # must reject the first stray byte and release a blocked writer.
            try:
                for _ in range(128):
                    os.write(1, b'x' * 8192)
            except BrokenPipeError:
                print('codec closed after reset', file=sys.stderr)
        elif os.environ['TOKEN'].startswith('cr:'):
            os.write(1, b'\r' if http else b'response\n\r')
            print('stray CR after reset', file=sys.stderr)
        elif os.environ['TOKEN'].startswith('empty:'):
            os.write(1, b'response')
            time.sleep(0.002)
            os.write(1, b'\n')
            print('split marker without body', file=sys.stderr)
        elif os.environ['TOKEN'].startswith(('utf8:', 'utf8-exit:')):
            os.write(1, b'response\n{"content":"\xf0\x9f')
            if os.environ['PROMPT'].startswith('1 '):
                print('truncated UTF-8 after done', file=sys.stderr)
            else:
                os.write(1, b'\x99\x82"}')
            if os.environ['TOKEN'].startswith('utf8-exit:'):
                print('codec failed after done', file=sys.stderr)
                raise SystemExit(7)
        elif os.environ['TOKEN'].startswith('misordered:'):
            os.write(1, 'response\n{"content":"你'.encode())
            os.write(1, b'\xa5\xe5\xbd"}')
            print('misordered UTF-8 after reset', file=sys.stderr)
        elif os.environ['TOKEN'].startswith(('sse:', 'sse-exit:', 'sse-both-exit:', 'sse-done-exit:')):
            os.write(1, b'response\ndata: {"content":"[DONE]"}\n\ndata: {"content":"\xe4\xbd')
            if os.environ['TOKEN'].startswith(('sse-exit:', 'sse-both-exit:')):
                print('failed inside SSE character', file=sys.stderr)
                raise SystemExit(7)
            os.write(1, b'\xa0"}\n\ndata: [DONE]\n')
            os.write(1, b'\n')
            if os.environ['TOKEN'].startswith('sse-done-exit:'):
                print('codec failed after SSE terminator', file=sys.stderr)
                raise SystemExit(7)
        elif os.environ['TOKEN'].startswith(('json:', 'nonstream:')):
            os.write(1, b'response\n' + os.environ['TOKEN'].partition(':')[2].encode())
        elif case.startswith(('second:', 'stream:')):
            os.write(1, b'response\n' + case.partition(':')[2].encode())
            if case.startswith('second:'):
                print('partial second marker after reset', file=sys.stderr)
        elif http:
            os.write(int(sys.argv[3]), b'ok')
        elif case == 'split':
            split_command(b'response\n')
            os.write(1, b'ok')
        elif case == 'partial:response':
            os.write(1, b'response')
            print('partial response after reset', file=sys.stderr)
        elif case in ('double-response', 'final-double-response'):
            os.write(1, b'response\nresponse\ninvalid')
            print('two markers after reset', file=sys.stderr)
        elif case == 'response-content':
            os.write(1, b'response\n{"content":"response"}')
        else:
            sys.stdout.buffer.write(b'response\nok')


def worker():
    print('worker started', file=sys.stderr, flush=True)
    fields = os.environ['PROMPT'].split()
    if int(fields[0]) + len(fields) - 1 > 2048:
        if sys.argv[2:] != [fields[0], 'fixture', '--stdin-prompt']:
            raise ValueError('long prompt must not be passed in argv')
        if os.environ['TOKEN'] == 'premature-final':
            # A sole ID causes no next/cancel. Even a correct reset after
            # draining the pending prompt must not salvage this early ID.
            print(42, flush=True)
            if sys.stdin.buffer.readline() == os.environ['PROMPT'].partition(' ')[2].encode():
                print('done', flush=True)
            return
        if os.environ['TOKEN'] == 'premature':
            print(42, flush=True)
            # Do not drain the prompt first. Both launchers must close
            # the worker pipe before waiting for this write to finish.
            try:
                sys.stdout.buffer.write(b'1' * (1 << 20))
            except BrokenPipeError:
                pass
            return
        if sys.stdin.buffer.readline() != os.environ['PROMPT'].partition(' ')[2].encode():
            raise ValueError('wrong stdin prompt')
    elif sys.argv[2:] != [fields[0], 'fixture', *fields[1:]]:
        raise ValueError('prompt arguments changed')
    if os.environ['TOKEN'] == 'premature-step':
        # One atomic write: the reply to next/cancel already exists
        # before the codec can see the first ID and request that action.
        os.write(1, b'42\n2\ndone\n' if fields[0] == '2' else b'42\ncancelled\n')
        print('worker received', repr(sys.stdin.buffer.read()), file=sys.stderr)
        return
    token = token_case()
    if token == 'eof-reset':
        # A worker may verify the command pipe before confirming reset.
        # Require EOF after a lone final ID, a final next, or a cancel.
        print(42, flush=True)
        if fields[0] == '2':
            if sys.stdin.buffer.readline() != b'next\n':
                raise ValueError('expected next')
            print(2, flush=True)
        elif fields[0] == '3' and sys.stdin.buffer.readline() != b'cancel\n':
            raise ValueError('expected cancel')
        if sys.stdin.buffer.read():
            raise ValueError('unexpected command after reset')
        ack = b'cancelled' if fields[0] == '3' else b'done'
        if os.environ['TOKEN'].startswith('ack-overlong:'):
            # The first line itself is too long. It has no terminating LF
            # and must drain to EOF without being accepted as a reset.
            sys.stdout.buffer.write(ack + b'x' * (160 << 10))
            sys.stdout.buffer.flush()
            print('overlong reset flushed', file=sys.stderr)
            return
        if os.environ['TOKEN'].startswith(('ack-split:', 'ack-split-exit:')):
            split_command(ack + b'\n')
            if os.environ['TOKEN'].startswith('ack-split-exit:'):
                raise SystemExit(7)
            return
        if os.environ['TOKEN'].startswith(('ack-nul:', 'ack-crlf:')):
            suffix = b'\0\n' if os.environ['TOKEN'].startswith('ack-nul:') else b'\r\n'
            sys.stdout.buffer.write(ack + suffix)
            return
        sys.stdout.buffer.write(ack + b'\n')
        if os.environ['TOKEN'].startswith('ack-tail-exit:'):
            # A valid line followed by a full pipe and a failed exit must
            # be drained before wait, without forwarding the initial line.
            sys.stdout.flush()
            sys.stdout.buffer.write(b'1097\n' * 32768)
            sys.stdout.buffer.flush()
            print('worker tail flushed', file=sys.stderr)
            raise SystemExit(7)
        if os.environ['TOKEN'].startswith('sse-both-exit:'):
            print('worker failed after reset', file=sys.stderr)
            raise SystemExit(8)
        return
    if token == 'bad-action-exit' or token.startswith('action-exit:'):
        print(42, flush=True)
        if sys.stdin.buffer.read():
            raise ValueError('unexpected forwarded command')
        print('worker failed after EOF', file=sys.stderr)
        raise SystemExit(7)
    if token in ('full', 'one-extra', 'one-short', 'final-cancel'):
        count = int(fields[0])
        for step in range(count - 1 if token == 'one-short' else count):
            if step and sys.stdin.buffer.readline() != b'next\n':
                raise ValueError('expected next')
            print(step, flush=True)
        if token == 'full':
            print('done')
        else:
            print('worker received', repr(sys.stdin.buffer.read()), file=sys.stderr)
        return
    if token in ('early-response', 'early-clean', 'after-cancel', 'after-final', 'double-cancel'):
        print(42, flush=True)
        print('worker received', repr(sys.stdin.buffer.read()), file=sys.stderr)
        if token != 'early-response':
            return
        print('worker missing action', file=sys.stderr)
        raise SystemExit(7)
    if token.startswith('action:'):
        print(42, flush=True)
        if not sys.stdin.buffer.read():
            print('worker EOF before action', file=sys.stderr)
        return
    if token.startswith('next:'):
        print(262143, flush=True)
        if sys.stdin.buffer.readline() != b'next\n':
            raise ValueError('missing next')
        print(token.removeprefix('next:'), flush=True)
        if sys.stdin.buffer.read():
            raise ValueError('action after invalid ID')
        print('worker EOF after invalid ID', file=sys.stderr)
        return
    if token in ('split', 'paired', 'blank-action') or token.startswith('partial:'):
        print(42, flush=True)
        if sys.stdin.buffer.readline() != b'next\n':
            raise ValueError('missing next')
        if token == 'blank-action' or (token.startswith('partial:') and token != 'partial:response'):
            print(2, flush=True)
            if not sys.stdin.buffer.read():
                print('worker EOF after next', file=sys.stderr)
            return
        token = 'eos'
    if token in ('eos', 'double-response', 'response-content') or token.startswith(('second:', 'stream:')):
        print(2, flush=True)
        if sys.stdin.buffer.readline() != b'cancel\n':
            raise ValueError('missing early cancel')
        print('cancelled', flush=True)
        if os.environ['TOKEN'].startswith('exit:'):
            print('worker failed after cancel ack', file=sys.stderr)
            raise SystemExit(7)
        return
    if token == 'oversize':
        # Exceed the pipe capacity. On failure both launchers must close
        # their channels before waiting, even on the final step.
        try:
            for _ in range(128):
                os.write(1, b'1' * 8192)
        except BrokenPipeError:
            pass
        if sys.stdin.buffer.read():
            raise ValueError('action after final ID')
        print('worker drained', file=sys.stderr)
        return
    if token in ('final-double-response', 'max-body'):
        token = '42'
    sys.stdout.buffer.write(token.encode() + b'\ndone\n')


def launch(http, prompt, token='42', *, body=b'{}', selected=False, changes=None):
    script = Path(__file__).resolve()
    launcher = script.parents[1]/'bench'/'chat_resident.py'
    command = [sys.executable, '-B', launcher, script, script, 'fixture']
    env = dict(os.environ, PROMPT=prompt, TOKEN=token)
    client, server = socket.socketpair()
    with client, server:
        if http:
            command.extend(['--http-fd', str(server.fileno())])
        if selected:
            command.append('--selected-32k')
            env['EXPECT_SELECTED'] = '1'
            for flag in ('KV', 'INDEX_KEYS', 'INDEX_CHECK', 'INDEX_RANK', 'SELECTED'):
                env['KESTREL_FP8_' + flag] = '1'
            env.pop('KESTREL_FP8_PROJECTION_TRACE', None)
            env.update(changes or {})
        result = subprocess.run(command, input=body, capture_output=True, timeout=5,
                                pass_fds=(server.fileno(),) if http else (),
                                env=env)
        server.close()
        client.settimeout(2)
        data = client.recv(16)
    return result, data


def check_prompt(http, prompt, accepted, token='42', *, selected=False):
    result, data = launch(http, prompt, token, selected=selected)
    if accepted:
        if (result.returncode or result.stderr != b'worker started\n' or
                (result.stdout, data) != ((b'', b'ok') if http else (b'ok', b''))):
            raise AssertionError((http, result, data))
    else:
        error = b'invalid resident HTTP prompt' if http else b'missing resident prompt'
        if (not result.returncode or result.stdout or data or b'worker started' in result.stderr
                or error not in result.stderr):
            raise AssertionError((http, result, data))


def check_selected_prompt():
    for http in (False, True):
        # Reserve N positions. Exercise one final ID, next and cancel on
        # the same pipe after a prompt larger than a typical pipe buffer.
        for count, length, token in ((1, 2047, '42'), (1, 2048, '42'),
                                     (1, 32767, 'eof-reset'), (2, 32766, 'eof-reset'),
                                     (3, 32765, 'eof-reset'), (2048, 30720, 'eos')):
            check_prompt(http, f'long:{count}:{length}', True, token, selected=True)
        for prompt in ('long:1:32768', 'long:2:32767', '2049 1\n',
                       '1' + ' 0' * 2047 + ' 262144\n', '1' + ' 0' * 2048):
            check_prompt(http, prompt, False, selected=True)
        check_prompt(http, 'long:1:2048', False)
        for flag in ('KV', 'INDEX_KEYS', 'INDEX_CHECK', 'INDEX_RANK', 'SELECTED', 'PROJECTION_TRACE'):
            result, data = launch(http, '1 1\n', selected=True,
                                  changes={'KESTREL_FP8_' + flag: '' if flag == 'PROJECTION_TRACE' else '0'})
            if (not result.returncode or result.stdout or data or b'worker started' in result.stderr or
                    b'--selected-32k requires' not in result.stderr):
                raise AssertionError((http, flag, result, data))
        for prompt, token in (('long:2:32766', 'premature'), ('long:1:32767', 'premature-final')):
            result, data = launch(http, prompt, token, selected=True)
            if not result.returncode or data or result.stdout or b'premature resident prompt reply' not in result.stderr:
                raise AssertionError((http, result, data))
        check_prompt(http, 'long:1:32767', True, 'eof-reset', selected=True)
        for prompt in ('long:2:32766', 'long:3:32765'):
            result, data = launch(http, prompt, 'premature-step', selected=True)
            if (result.returncode != 1 or data or result.stdout or b"worker received b''" not in result.stderr
                    or b'premature resident step reply' not in result.stderr):
                raise AssertionError((http, prompt, result, data))
            check_prompt(http, prompt, True, 'eof-reset', selected=True)
    print('PASS selected 32K CLI/HTTP premature ID and cancellation withheld, clean retries (4)')
    print('PASS selected 32K CLI/HTTP stdin prompt, actions, early output and admission')


def check_misplaced_choice_payload():
    def frame(choice):
        return 'data: ' + json.dumps({'choices': [choice]}) + '\n\n'

    def reply_with_middle(middle):
        return ''.join([
            frame({'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '{"n":1'}}]}}),
            frame(middle),
            frame({'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '2}'}}]}}),
            frame({'finish_reason': 'tool_calls'}),
            'data: [DONE]\n\n',
        ])

    bad_middles = [
        {'tool_calls': [{'index': 0, 'function': {'arguments': '3'}}]},
        {'arguments': '3'},
        {'content': '3'},
    ]
    for middle in bad_middles:
        reply = reply_with_middle(middle)
        result, data = launch(False, '2 0\n', 'stream:' + reply, body=b'{"stream":true}')
        if result.returncode != 1:
            raise AssertionError('bad payload must return code 1')
        if result.stdout != b'':
            raise AssertionError('bad payload must have empty stdout')
        if data:
            raise AssertionError('bad payload must have empty data')
        if not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed'):
            raise AssertionError('bad payload must report resident response failure')

    reply = reply_with_middle({'delta': {'tool_calls': [{'index': 0, 'function': {'arguments': '3'}}]}})
    result, data = launch(False, '2 0\n', 'stream:' + reply, body=b'{"stream":true}')
    if result.returncode != 0:
        raise AssertionError('valid payload must return code 0')
    if data:
        raise AssertionError('valid payload must have empty data')
    if result.stdout != reply.encode():
        raise AssertionError('valid payload must preserve buffered SSE output')

    print('PASS')


def check_choice_framing():
    for streaming in (False, True):
        prompt = '2 0\n' if streaming else '1 0\n'
        token_prefix = 'stream:' if streaming else 'nonstream:'
        body = b'{"stream":true}' if streaming else b'{"stream":false}'
        good = 'delta' if streaming else 'message'
        bad = 'delta' if not streaming else 'message'
        invalid = [
            {bad: {'content': 'ok'}},
            {good: {'role': 'assistant'}, bad: {'content': 'ok'}},
            {good: False},
            {good: []},
            {good: None},
        ]
        for index, extra in enumerate(invalid):
            payload = {'choices': [{'finish_reason': 'stop', **extra}]}
            reply = ('data: ' + json.dumps(payload) + '\n\ndata: [DONE]\n\n') if streaming else json.dumps(payload)
            result, data = launch(False, prompt, token_prefix + reply, body=body)
            if result.returncode != 1 or result.stdout != b'' or data or not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed'):
                raise AssertionError(f'{token_prefix} invalid case {index}: code={result.returncode}, stdout={result.stdout!r}, data={data!r}, stderr={result.stderr!r}')
        payload = {'choices': [{'finish_reason': 'stop', good: {'content': 'ok'}}]}
        reply = ('data: ' + json.dumps(payload) + '\n\ndata: [DONE]\n\n') if streaming else json.dumps(payload)
        result, data = launch(False, prompt, token_prefix + reply, body=body)
        if result.returncode != 0 or data or result.stdout != reply.encode():
            raise AssertionError(f'{token_prefix} valid retry: code={result.returncode}, stdout={result.stdout!r}, expected={reply.encode()!r}, data={data!r}, stderr={result.stderr!r}')


def check_late_usage_role():
    from chat_resident import valid_stream

    request = {"messages": []}
    role = {"choices": [{"index": 0, "delta": {"role": "assistant"}}]}
    text = {"choices": [{"index": 0, "delta": {"content": "héllo ☃"}}]}
    stop = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    usage = {
        "object": "chat.completion.chunk",
        "choices": [],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    shorthand_usage = {
        "choices": [],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }

    def stream_bytes(frames):
        return b"".join(
            [b"data: " + json.dumps(frame, ensure_ascii=False).encode("utf-8") + b"\r\n\r\n"
             for frame in frames]
            + [b"data: [DONE]\r\n\r\n"]
        )

    missing_role_stream = stream_bytes([text, stop, usage])
    late_role_stream = stream_bytes([text, role, stop, usage])
    valid_stream_bytes = stream_bytes([role, text, stop, usage])
    shorthand_stream = stream_bytes([text, stop, shorthand_usage])

    if valid_stream(missing_role_stream, True, request=request):
        raise AssertionError("late completion declaration accepted missing initial role")
    if valid_stream(late_role_stream, True, request=request):
        raise AssertionError("late completion declaration accepted role after text")

    duplicate_role_stream = stream_bytes([role, text, role, text, stop, usage])
    duplicate_shorthand_stream = stream_bytes([role, text, role, text, stop, shorthand_usage])
    if valid_stream(duplicate_role_stream, True, request=request):
        raise AssertionError("duplicate initial assistant role accepted with late usage declaration")
    if not valid_stream(duplicate_role_stream, True):
        raise AssertionError("standalone replay rejected duplicate initial assistant role")
    if not valid_stream(duplicate_shorthand_stream, True, request=request):
        raise AssertionError("shorthand without completion object rejected duplicate initial assistant role")

    if not valid_stream(valid_stream_bytes, True, request=request):
        raise AssertionError("valid retry with initial assistant role was rejected")
    if not valid_stream(missing_role_stream, True):
        raise AssertionError("standalone replay rejected missing role without request")
    if not valid_stream(shorthand_stream, True, request=request):
        raise AssertionError("shorthand without completion object rejected missing role")


def check_tool_restart():
    from chat_resident import valid_json_object, valid_stream

    request = dict(messages=[], tools=[dict(type='function', function=dict(name='read'))])

    def event(delta, reason=None, native=False):
        frame = dict(choices=[dict(index=0, delta=delta, finish_reason=reason)])
        if native:
            frame['object'] = 'chat.completion.chunk'
        return b'data: ' + json.dumps(frame).encode() + b'\n\n'

    start = dict(role='assistant')
    call = dict(index=0, id='a', type='function', function=dict(name='read', arguments=''))
    intro = event(dict(tool_calls=[call]))
    part = event(dict(tool_calls=[dict(index=0, function=dict(name='read', arguments='{}'))]))
    second = event(dict(tool_calls=[dict(call, index=1, id='b')]))
    prefix = event(dict(tool_calls=[dict(index=1, function=dict(arguments='{"path":"'))]))
    suffix = event(dict(tool_calls=[dict(index=1, function=dict(arguments='b"}'))]))
    for reason in ('tool_calls', 'length'):
        # Keep the retry's role but splice in visible text from the cancelled
        # response. Tekken cannot switch from text to a tool marker.
        message = dict(role='assistant', content='stale', tool_calls=[
            dict(id='a', type='function', function=dict(name='read', arguments='{}'))])
        reply = dict(object='chat.completion', choices=[dict(message=message, finish_reason=reason)])
        for content in ('stale', ''):
            message['content'] = content
            mixed = json.dumps(reply).encode()
            if valid_json_object(mixed, request=request) or not valid_json_object(mixed):
                raise AssertionError('wrong handling of text before native JSON tool calls')
        message['content'] = None
        if not valid_json_object(json.dumps(reply).encode(), request=request):
            raise AssertionError('rejected clean JSON tool retry')
        for late in (False, True):
            role = event(start, native=not late)
            end = event({}, reason, native=late) + b'data: [DONE]\n\n'
            mixed = role + event(dict(content='stale')) + intro + part + end
            if valid_stream(mixed, True, request=request) or not valid_stream(mixed, True):
                raise AssertionError('wrong handling of text before native SSE tool calls')
            if not valid_stream(role + event(dict(content='')) + intro + part + end, True, request=request):
                raise AssertionError('an empty delta must not contaminate the retry')
            stale = role + intro + part + intro + end
            if valid_stream(stale, True, request=request):
                raise AssertionError('restarted a native tool with arguments from the cancelled turn')
            if not valid_stream(role + intro + part + end, True, request=request):
                raise AssertionError('rejected a repeated name without a second declaration')
            if not valid_stream(stale, True):
                raise AssertionError('changed standalone tool replay')
            # A delayed fragment from the previous turn can precede the
            # second introduction yet leave a valid JSON argument object.
            early = role + intro + prefix + part + second + suffix + end
            if valid_stream(early, True, request=request):
                raise AssertionError('accepted arguments before the second tool declaration')
            if not valid_stream(role + intro + second + prefix + part + suffix + end, True, request=request):
                raise AssertionError('rejected interleaved arguments after both declarations')
            if not valid_stream(early, True):
                raise AssertionError('changed standalone argument replay')
        shorthand = event(start) + intro + part + intro + event({}, reason) + b'data: [DONE]\n\n'
        if not valid_stream(shorthand, True, request=request):
            raise AssertionError('changed shorthand tool replay')
        early = event(start) + intro + prefix + part + second + suffix + event({}, reason) + b'data: [DONE]\n\n'
        if not valid_stream(early, True, request=request):
            raise AssertionError('changed shorthand argument replay')


def replay():
    from io import BytesIO
    from resident_frames import invalid_image_frames
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'bench'))
    from chat_resident import launch_fields
    check_selected_prompt()
    frames = invalid_image_frames()
    for header, payload in frames:
        try:
            launch_fields(header, BytesIO(payload), 'invalid frame')
        except ValueError as error:
            if str(error) != 'invalid frame':
                raise
        else:
            raise AssertionError(header)
    print('PASS rejected image headers and short payloads', len(frames))

    # Count only the JSON line itself. An optional trailing LF must not
    # consume one of its bytes or hide an extra byte of JSON whitespace.
    for ending in (b'', b'\n'):
        body = b'{}'.ljust(1 << 20)
        result, data = launch(False, '1 0\n', 'max-body', body=body + ending)
        if result.returncode or result.stderr != b'worker started\n' or result.stdout != b'ok' or data:
            raise AssertionError((ending, result, data))
        result, data = launch(False, '1 0\n', 'max-body', body=body + b' ' + ending)
        if (result.returncode != 1 or result.stdout or data or b'worker started' in result.stderr or
                not result.stderr.rstrip().endswith(b'ValueError: expected one bounded JSON line')):
            raise AssertionError((ending, result, data))
    print('PASS CLI 1 MiB JSON body with and without LF accepted=2 overflow=2')
    result, data = launch(True, '', 'rejected')
    if result.returncode or result.stdout or result.stderr or data != b'400 Bad Request':
        raise AssertionError((result, data))
    result, data = launch(True, '', 'rejected-exit')
    if (result.returncode != 1 or result.stdout or data != b'400 Bad Request' or
            b'worker started' in result.stderr or
            not result.stderr.rstrip().endswith(b'RuntimeError: resident HTTP admission failed')):
        raise AssertionError((result, data))
    # A single count byte distinguishes a broken prompt from clean EOF.
    check_prompt(True, '1', False)
    check_prompt(False, '', False)
    print('PASS no worker on HTTP rejection, failed rejection, partial prompt or empty CLI prompt (4)')
    for http in (False, True):
        check_prompt(http, '1 0 262143\n', True)
        for prompt in ('1 -1\n', '1 262144\n', '1 0 262144 2\n'):
            check_prompt(http, prompt, False)
    print('PASS Nano prompt IDs CLI/HTTP accepted=2 rejected=6')
    longest = '1' + ' 262143' * 2047
    invalid = ('0 1\n', '2048 0\n', '1\n', '1 0', '1  2\n', '1 0\r\n',
               '1\t2\n', '1 2 \n', '01 0\n', '1 01\n', '-1 0\n', '9' * 5000 + ' 1\n',
               longest + ' 0\n')
    for http in (False, True):
        check_prompt(http, longest + '\n', True)
        for prompt in invalid:
            check_prompt(http, prompt, False)
    print(f'PASS short resident protocol CLI/HTTP accepted=2 rejected={2*len(invalid)}')
    for http in (False, True):
        check_prompt(http, '2047 0\n', True, 'eos')
        check_prompt(http, '2047 0 1\n', False, 'eos')
    print('PASS maximum resident steps CLI/HTTP early_EOS=2 overflow=2')
    for http in (False, True):
        for count in (1, 2, 3):
            check_prompt(http, f'{count} 0\n', True, 'eof-reset')
    print('PASS CLI/HTTP close action pipe before reset on lone ID, final next or cancel (6)')
    for http in (False, True):
        for prompt in ('2 0\n', '3 0\n'):
            result, data = launch(http, prompt, 'premature-step')
            if (result.returncode != 1 or data or result.stdout or b"worker received b''" not in result.stderr
                    or b'premature resident step reply' not in result.stderr):
                raise AssertionError((http, prompt, result, data))
            check_prompt(http, prompt, True, 'eof-reset')
    print('PASS short CLI/HTTP premature ID and cancellation withheld, clean retries (4)')
    for count in (2, 3):
        result, data = launch(False, f'{count} 0\n', 'ack-overlong:eof-reset')
        if (result.returncode != 1 or result.stdout or data or
                not result.stderr.rstrip().endswith(b'ValueError: incomplete resident exchange')):
            raise AssertionError((count, result, data))
    print('PASS short CLI overlong worker tail after final next or cancel rejected (2)')
    for count in (1, 2, 3):
        result, data = launch(True, f'{count} 0\n', 'ack-tail-exit:eof-reset')
        if (result.returncode != 1 or result.stdout or data or
                b'worker tail flushed' not in result.stderr or
                b'codec EOF without reset' not in result.stderr or not result.stderr.rstrip().endswith(
                    b'RuntimeError: unconfirmed resident HTTP reset (ack_match=False, worker_exit=7)')):
            raise AssertionError((count, result, data))
    print('PASS HTTP 160 KiB tail and failed exit withhold valid ack after lone ID, final next or cancel (3)')
    for count in (1, 2, 3):
        result, data = launch(True, f'{count} 0\n', 'ack-overlong:eof-reset')
        if (result.returncode != 1 or result.stdout or data or
                b'overlong reset flushed' not in result.stderr or
                b'codec EOF without reset' not in result.stderr or not result.stderr.rstrip().endswith(
                    b'RuntimeError: unconfirmed resident HTTP reset (ack_match=False, worker_exit=0)')):
            raise AssertionError((count, result, data))
    print('PASS HTTP unterminated 160 KiB reset drained without delivery on clean exit (3)')
    for count in (1, 2, 3):
        for kind in ('ack-nul', 'ack-crlf'):
            result, data = launch(True, f'{count} 0\n', kind + ':eof-reset')
            if (result.returncode != 1 or result.stdout or data or
                    b'codec EOF without reset' not in result.stderr or not result.stderr.rstrip().endswith(
                        b'RuntimeError: unconfirmed resident HTTP reset (ack_match=False, worker_exit=0)')):
                raise AssertionError((count, kind, result, data))
    print('PASS HTTP NUL and CRLF reset lines withheld despite clean worker exit (6)')
    for http in (False, True):
        for count in (1, 2, 3):
            check_prompt(http, f'{count} 0\n', True, 'ack-split:eof-reset')
    print('PASS CLI/HTTP byte-wise worker reset after lone ID, final next or cancel (6)')
    for count in (1, 2, 3):
        result, data = launch(True, f'{count} 0\n', 'ack-split-exit:eof-reset')
        if (result.returncode != 1 or result.stdout or data or
                b'codec EOF without reset' not in result.stderr or not result.stderr.rstrip().endswith(
                    b'RuntimeError: unconfirmed resident HTTP reset (ack_match=True, worker_exit=7)')):
            raise AssertionError((count, result, data))
    print('PASS HTTP withholds a complete fragmented reset if the worker then fails (3)')
    for count in (1, 2, 3):
        for command in ('next', 'cancel'):
            result, data = launch(True, f'{count} 0\n', f'extra-{command}:eof-reset')
            if (result.returncode != 1 or result.stdout or data or
                    b'codec saw exact reset after extra action' not in result.stderr or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident HTTP delivery failed')):
                raise AssertionError((count, command, result, data))
    print('PASS HTTP commands after final ID or cancel rejected without forwarding to worker (6)')
    for http in (False, True):
        result, data = launch(http, 'oversize')
        error = b'invalid resident HTTP prompt' if http else b'missing resident prompt'
        if (not result.returncode or result.stdout or data or b'worker started' in result.stderr
                or error not in result.stderr or b'codec drained' not in result.stderr):
            raise AssertionError((http, result, data))
    print('PASS overlong prompt CLI/HTTP codec_drains=2 worker_starts=0')
    for http in (False, True):
        error = b'incomplete resident HTTP exchange' if http else b'incomplete resident exchange'
        for action in ('next', 'cancel', 'response'):
            result, data = launch(http, '2 0\n', 'action:' + action)
            if (not result.returncode or result.stdout or data or error not in result.stderr or
                    b'codec drained after action' not in result.stderr or
                    b'worker EOF before action' not in result.stderr):
                raise AssertionError((http, action, result, data))
    print('PASS overlong action CLI/HTTP codec_drains=6 worker_drains=6')
    for http in (False, True):
        error = b'incomplete resident HTTP exchange' if http else b'incomplete resident exchange'
        for action in ('next', 'cancel', 'response'):
            result, data = launch(http, '2 0\n', 'action-exit:' + action)
            if (result.returncode != 1 or result.stdout or data or
                    b'codec drained after action' not in result.stderr or
                    b'worker failed after EOF' not in result.stderr or
                    not result.stderr.rstrip().endswith(b'ValueError: ' + error)):
                raise AssertionError((http, action, result, data))
    print('PASS overlong unterminated action stays first error despite worker failure on CLI/HTTP (6)')
    for http in (False, True):
        check_prompt(http, '3 0\n', True, 'split')
    print('PASS split commands CLI/HTTP next=2 cancel=2 CLI_response=1')
    for http in (False, True):
        check_prompt(http, '3 0\n', True, 'paired')
    print('PASS single-write next then cancel in token order CLI/HTTP (2)')
    for http in (False, True):
        result, data = launch(http, '3 0\n', 'blank-action')
        error = b'incomplete resident HTTP exchange' if http else b'incomplete resident exchange'
        if (result.returncode != 1 or result.stdout or data or
                b'codec EOF after second ID' not in result.stderr or b'worker EOF after next' not in result.stderr
                or not result.stderr.rstrip().endswith(b'ValueError: ' + error)):
            raise AssertionError((http, result, data))
    print('PASS blank line between next and cancel stops CLI/HTTP before cancel (2)')
    for http in (False, True):
        error = b'incomplete resident HTTP exchange' if http else b'incomplete resident exchange'
        # The resident pipe uses LF even behind the HTTP entry point.
        for partial in ('ne', 'next', 'can', 'cancel', 'next\r\n', 'cancel\r\n'):
            result, data = launch(http, '3 0\n', 'partial:' + partial)
            if (not result.returncode or result.stdout or data or error not in result.stderr or
                    b'partial action sent' not in result.stderr or
                    b'worker EOF after next' not in result.stderr):
                raise AssertionError((http, partial, result, data))
    result, data = launch(False, '3 0\n', 'partial:response')
    if (not result.returncode or result.stdout or data or
            b'partial response after reset' not in result.stderr or
            b'incomplete resident exchange' not in result.stderr):
        raise AssertionError((result, data))
    print('PASS after next CLI/HTTP partial_actions=8 CRLF_actions=4 CLI_partial_response=1')
    result, data = launch(False, '2 0\n', 'early-response')
    if (result.returncode != 1 or result.stdout or data or
            b'worker missing action' not in result.stderr or
            not result.stderr.rstrip().endswith(b'RuntimeError: resident worker failed')):
        raise AssertionError((result, data))
    print('PASS premature CLI response withheld after missing worker action')
    for http in (False, True):
        check_prompt(http, '2047 0\n', True, 'full')
    print('PASS CLI/HTTP 2046 next actions and done after 2047 distinct IDs (2)')
    for count, case, allowed in [(2, 'early-clean', b''), (3, 'after-cancel', b'cancel\n'),
                                 (3, 'double-cancel', b'cancel\n'), (1, 'after-final', b''),
                                 (2047, 'one-extra', b''), (2047, 'one-short', b''),
                                 (2047, 'final-cancel', b'')]:
        result, data = launch(False, f'{count} 0\n', case)
        if (result.returncode != 1 or result.stdout or data or
                b'worker received ' + repr(allowed).encode() not in result.stderr or
                not result.stderr.rstrip().endswith(b'ValueError: incomplete resident exchange')):
            raise AssertionError((case, result, data))
    print('PASS CLI clean exit cannot validate early response or actions after cancel or final ID (7)')
    result, data = launch(False, '2 0\n', 'response-content')
    if result.returncode or data or result.stdout != b'{"content":"response"}':
        raise AssertionError((result, data))
    for count, case in [(2, 'double-response'), (1, 'final-double-response')]:
        result, data = launch(False, f'{count} 0\n', case)
        if (result.returncode != 1 or result.stdout or data or b'two markers after reset' not in result.stderr or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((case, result, data))
    print('PASS CLI duplicate response marker after cancel or done rejected, JSON content preserved')
    for http in (False, True):
        reason = b'resident HTTP delivery failed' if http else b'resident response failed'
        for partial in ('r', 'resp', 'response'):
            result, data = launch(http, '2 0\n', 'second:' + partial)
            if (result.returncode != 1 or result.stdout or data or
                    b'partial second marker after reset' not in result.stderr or
                    not result.stderr.rstrip().endswith(b'RuntimeError: ' + reason)):
                raise AssertionError((http, partial, result, data))
    print('PASS incomplete duplicate marker after cancel withheld on CLI and HTTP (6)')
    for tail in ('\r\nresponse\n{}', '\r\nresp', 'response\r\n{}', '\r\nresponse\r'):
        result, data = launch(False, '2 0\n', 'second:' + tail)
        if (result.returncode != 1 or result.stdout or data or
                b'partial second marker after reset' not in result.stderr or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((tail, result, data))
    for tail in ('\r\n{"content":"response"}\n', '\r\ndata: {"content":"response"}\r\n\r\n'):
        result, data = launch(False, '2 0\n', 'second:' + tail)
        if result.returncode or data or result.stdout != tail.encode():
            raise AssertionError((tail, result, data))
    print('PASS CRLF around duplicate CLI markers rejected (4), JSON/SSE bytes intact (2)')
    # A complete reset and valid UTF-8 do not imply one complete JSON object.
    for count in (1, 3):
        for reply in ('{', ' \n{"content":"你"', '{}{}', '{}\r\n{}', '{}x', '{"count":NaN}'):
            result, data = launch(False, f'{count} 0\n', 'json:' + reply)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((count, reply, result, data))
        reply = ' \n{ "content": "你}{", "nested": {} }\r\n'
        result, data = launch(False, f'{count} 0\n', 'json:' + reply)
        if result.returncode or data or result.stdout != reply.encode():
            raise AssertionError((count, result, data))
    print('PASS after done and cancel withhold malformed JSON (12), preserve exact bytes (2)')
    # An explicit non-streaming request requires a JSON object, even if
    # the codec emitted an otherwise complete SSE response.
    for count in (1, 3):
        for reply in ('[]', 'null', '"text"', 'broken', 'data: {}\n\ndata: [DONE]\n\n'):
            result, data = launch(False, f'{count} 0\n', 'nonstream:' + reply, body=b'{"stream":false}')
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((count, reply, result, data))
        reply = ' \n{"content":"data: [DONE]"}\r\n'
        result, data = launch(False, f'{count} 0\n', 'nonstream:' + reply, body=b'{"stream":false}')
        if result.returncode or data or result.stdout != reply.encode():
            raise AssertionError((count, result, data))
    print('PASS explicit non-streaming mode rejects non-objects (10), preserves JSON bytes (2)')
    # A partial control line fails before worker validation. Once the
    # marker is complete, the worker exit must be checked before the body.
    for case, marker, error in [
        ('partial:response', b'partial response after reset', b'ValueError: incomplete resident exchange'),
        ('double-response', b'two markers after reset', b'RuntimeError: resident worker failed'),
    ]:
        result, data = launch(False, '3 0\n', 'exit:' + case)
        if (result.returncode != 1 or result.stdout or data or marker not in result.stderr or
                b'worker failed after cancel ack' not in result.stderr or
                not result.stderr.rstrip().endswith(error)):
            raise AssertionError((case, result, data))
    print('PASS CLI partial marker before worker failure, worker failure before invalid body (2)')
    for http in (False, True):
        result, data = launch(http, '2 0\n', 'bad-action-exit')
        error = b'incomplete resident HTTP exchange' if http else b'incomplete resident exchange'
        if (result.returncode != 1 or result.stdout or data or
                b'codec EOF after skip' not in result.stderr or b'worker failed after EOF' not in result.stderr or
                not result.stderr.rstrip().endswith(b'ValueError: ' + error)):
            raise AssertionError((http, result, data))
    print('PASS CLI/HTTP invalid command preserved despite worker failure during teardown (2)')
    for prompt, token in (('1 0\n', 'tail:42'), ('2 0\n', 'tail:eos')):
        result, data = launch(True, prompt, token)
        if (not result.returncode or result.stdout or data or
                b'codec closed after reset' not in result.stderr or
                b'resident HTTP delivery failed' not in result.stderr):
            raise AssertionError((token, result, data))
    print('PASS HTTP overlong codec tail done=1 cancelled=1')
    for http in (False, True):
        reason = b'resident HTTP delivery failed' if http else b'resident response failed'
        for prompt, token in (('1 0\n', 'cr:42'), ('2 0\n', 'cr:eos')):
            result, data = launch(http, prompt, token)
            if (result.returncode != 1 or result.stdout or data or
                    b'stray CR after reset' not in result.stderr or
                    not result.stderr.rstrip().endswith(b'RuntimeError: ' + reason)):
                raise AssertionError((http, token, result, data))
    print('PASS CLI/HTTP lone CR after done or cancelled withheld (4)')
    for prompt, token in (('1 0\n', 'empty:42'), ('2 0\n', 'empty:eos')):
        result, data = launch(False, prompt, token)
        if (result.returncode != 1 or result.stdout or data or
                b'split marker without body' not in result.stderr or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((token, result, data))
    print('PASS split CLI response marker with EOF instead of body after done or cancelled (2)')
    result, data = launch(False, '1 0\n', 'utf8:eof-reset')
    if (result.returncode != 1 or result.stdout or data or
            b'truncated UTF-8 after done' not in result.stderr or
            not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
        raise AssertionError((result, data))
    result, data = launch(False, '2 0\n', 'utf8:eof-reset')
    if result.returncode or data or result.stdout != '{"content":"🙂"}'.encode():
        raise AssertionError((result, data))
    print('PASS after final done CLI rejects half UTF-8 and preserves both halves together (2)')
    for count in (1, 2):
        result, data = launch(False, f'{count} 0\n', 'utf8-exit:eof-reset')
        if (result.returncode != 1 or result.stdout or data or
                b'codec failed after done' not in result.stderr or
                (b'truncated UTF-8 after done' in result.stderr) != (count == 1) or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((count, result, data))
    print('PASS nonzero codec exit withholds truncated and complete UTF-8 after done (2)')
    for prompt, token in (('1 0\n', 'misordered:42'), ('2 0\n', 'misordered:eos')):
        result, data = launch(False, prompt, token)
        if (result.returncode != 1 or result.stdout or data or
                b'misordered UTF-8 after reset' not in result.stderr or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((token, result, data))
    print('PASS malformed second code point withholds valid CLI prefix for both resets (2)')
    # A literal [DONE] in the content is not the terminal SSE line.
    expected = 'data: {"content":"[DONE]"}\n\ndata: {"content":"你"}\n\ndata: [DONE]\n\n'.encode()
    for prompt, token in (('1 0\n', '42'), ('2 0\n', 'eos')):
        result, data = launch(False, prompt, 'sse:' + token)
        if result.returncode or data or result.stdout != expected:
            raise AssertionError((token, result, data))
        result, data = launch(False, prompt, 'sse-exit:' + token)
        if (result.returncode != 1 or result.stdout or data or
                b'failed inside SSE character' not in result.stderr or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((token, result, data))
    print('PASS buffered SSE exact terminal line (2), no prefix after mid-character codec failure (2)')
    # A clean codec exit after cancellation cannot authorize truncated or
    # repeated terminal events, even when the last content mentions [DONE].
    chunk = 'data: {"content":"[DONE]"}\n\n'
    done = 'data: [DONE]\n\n'
    compact = 'data:[DONE]\n\n'
    for reply in ('da', chunk, chunk + done[:-4], chunk + done[:-1],
                  chunk + done + done, chunk + done + chunk, chunk + done + 'x',
                  chunk + compact + done, chunk + done + compact,
                  'data: {\n\n' + done, chunk[:-1] + done,
                  'data: {"count":NaN}\n\n' + done, 'data: []\n\n' + done):
        result, data = launch(False, '2 0\n', 'stream:' + reply, body=b'{"stream":true}')
        if (result.returncode != 1 or result.stdout or data or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((reply, result, data))
    multiline = ': keepalive\n\nevent: message\ndata: {"content":\ndata:"[DONE]"}\n\n'
    for reply in (chunk + done, ('\n' + chunk + done).replace('\n', '\r\n'),
                  chunk + compact, multiline + compact):
        result, data = launch(False, '2 0\n', 'stream:' + reply, body=b'{"stream":true}')
        if result.returncode or data or result.stdout != reply.encode():
            raise AssertionError((reply, result, data))
    print('PASS buffered SSE rejects invalid chunks or terminators (13), LF/CRLF and multiline retry (4)')
    # A transport terminator does not replace a choice's finish event.
    delta = 'data: {"choices":[{"delta":{"content":"finish_reason"},"finish_reason":null}]}\n\n'
    final = 'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
    usage = 'data: {"choices":[],"usage":{"total_tokens":5}}\n\n'
    duplicate = final.replace('"stop"', '"stop","finish_\\u0072eason":"length"')
    for reply in (delta + done, usage + done, delta + usage + done, final + final + done,
                  final + delta + done, delta + duplicate + done):
        result, data = launch(False, '2 0\n', 'stream:' + reply, body=b'{"stream":true}')
        if (result.returncode != 1 or result.stdout or data or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((reply, result, data))
    reply = delta + final + usage + done
    result, data = launch(False, '2 0\n', 'stream:' + reply, body=b'{"stream":true}')
    if result.returncode or data or result.stdout != reply.encode():
        raise AssertionError((reply, result, data))
    message = '{"choices":[{"message":{"content":"stop"},"finish_reason":"stop"}]}'
    for reply in ('{"choices":[],"usage":{}}', message.replace(':"stop"}]', ':null}]'),
                  message.replace(':"stop"}]', ':"stop","finish_reason":"length"}]')):
        result, data = launch(False, '1 0\n', 'nonstream:' + reply, body=b'{"stream":false}')
        if (result.returncode != 1 or result.stdout or data or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((reply, result, data))
    result, data = launch(False, '1 0\n', 'nonstream:' + message, body=b'{"stream":false}')
    if result.returncode or data or result.stdout != message.encode():
        raise AssertionError((result, data))
    print('PASS reject missing, repeated or out-of-order choice finish (9), JSON and SSE retry with usage (2)')
    # A native completion cannot act as metadata if its choices are lost.
    # Surround the damaged chunk with valid start and finish events.
    for stream in (False, True):
        kind = 'chat.completion.chunk' if stream else 'chat.completion'
        frame = delta.removeprefix('data: ') if stream else message
        choice = json.loads(frame)['choices']
        for key in (None, 'choice', 'choices'):
            obj = {'object': kind}
            if key:
                obj[key] = choice
            reply = json.dumps(obj)
            if stream:
                reply = delta + 'data: ' + reply + '\n\n' + final + usage + done
            token, body = (('stream:', b'{"stream":true}') if stream else
                           ('nonstream:', b'{"stream":false}'))
            for mode, request in ((token, body), ('json:', b'{}')):
                result, data = launch(False, '2 0\n' if stream else '1 0\n', mode + reply, body=request)
                if key == 'choices':
                    if result.returncode or data or result.stdout != reply.encode():
                        raise AssertionError((reply, result, data))
                elif (result.returncode != 1 or result.stdout or data or
                      not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                    raise AssertionError((reply, result, data))
    print('PASS reject native completions missing choices (8), preserve explicit and inferred retries (4)')
    error = '{"error":{"message":"worker failed","type":"server_error"}}'
    failure = 'data: ' + error + '\n\n'
    for token, body, prompt, invalid, good in (
            ('nonstream:', b'{"stream":false}', '1 0\n',
             (error, error[:-1] + ',' + message[1:]), message.replace('content":"stop', 'content":"error')),
            ('stream:', b'{"stream":true}', '2 0\n',
             (failure + done, delta + failure + final + done, delta + final + failure + done),
             delta.replace('content":"finish_reason', 'content":"error') + final + done)):
        for bad in invalid:
            result, data = launch(False, prompt, token + bad, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((bad, result, data))
        result, data = launch(False, prompt, token + good, body=body)
        if result.returncode or data or result.stdout != good.encode():
            raise AssertionError((good, result, data))
    print('PASS withhold error documents even after finish (5), preserve literal error text (2)')
    # A transport reset or a misspelled reason cannot complete a text answer.
    for token, body, prompt, answer in (
            ('nonstream:', b'{"stream":false}', '1 0\n', message),
            ('stream:', b'{"stream":true}', '2 0\n', delta + final + done)):
        for reason in ('cancelled', 'stop ', 'Length', 'tool_call'):
            bad = answer.replace('"finish_reason":"stop"', f'"finish_reason":"{reason}"')
            result, data = launch(False, prompt, token + bad, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((bad, result, data))
        retry = answer.replace('"finish_reason":"stop"', '"finish_reason":"length"')
        result, data = launch(False, prompt, token + retry, body=body)
        if result.returncode or data or result.stdout != retry.encode():
            raise AssertionError((retry, result, data))
    print('PASS reject invalid text finishes (8), preserve length retries (2)')
    # Assistant text can be empty after a hidden turn, but the resulting
    # message must still be usable as history on the next request.
    for reason in ('stop', 'length'):
        for fields in ({}, {'content': None}, {'content': 'x', 'tool_calls': []},
                       {'content': 'x', 'tool_call_id': 'a'}, {'content': ''}):
            choice = dict(message=dict(role='assistant', **fields), finish_reason=reason)
            reply = json.dumps({'choices': [choice]})
            result, data = launch(False, '1 0\n', 'nonstream:' + reply, body=b'{"stream":false}')
            if fields == {'content': ''}:
                if result.returncode or data or result.stdout != reply.encode():
                    raise AssertionError((reply, result, data))
            elif (result.returncode != 1 or result.stdout or data or
                  not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((reply, result, data))
    print('PASS reject unreplayable assistant text (8), preserve empty string retries (2)')
    # A second tool may use index 1, but it still belongs to choice 0.
    tools = ('data: {"choices":[{"index":0,"delta":{"tool_calls":['
             '{"index":0,"function":{"arguments":"{}"}},'
             '{"index":1,"function":{"arguments":"{}"}}]},"finish_reason":null}]}\n\n')
    end = 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
    for reply in (tools.replace('"index":0', '"index":1', 1) + end + done,
                  tools + end.replace('"index":0', '"index":1') + done):
        result, data = launch(False, '2 0\n', 'stream:' + reply, body=b'{"stream":true}')
        if (result.returncode != 1 or result.stdout or data or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((reply, result, data))
    reply = tools + end + done
    result, data = launch(False, '2 0\n', 'stream:' + reply, body=b'{"stream":true}')
    if result.returncode or data or result.stdout != reply.encode():
        raise AssertionError((reply, result, data))
    for index in ('1', '-1', 'false', '0.0', 'null', '"0"'):
        reply = message.replace('"message":', '"index":' + index + ',"message":')
        result, data = launch(False, '1 0\n', 'nonstream:' + reply, body=b'{"stream":false}')
        if (result.returncode != 1 or result.stdout or data or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((reply, result, data))
    print('PASS reject foreign or mistyped choice indices (8), preserve both tool indices on retry')
    # A valid first tool must not hide a malformed second delta. Check
    # explicit streaming and the CLI's inferred SSE framing after reset.
    for field in ('', '"index":true,', '"index":false,', '"index":1.0,',
                  '"index":-1,', '"index":null,', '"index":"1",'):
        reply = tools.replace('"index":1,', field) + end + done
        for token, body in (('stream:', b'{"stream":true}'), ('json:', b'{}')):
            result, data = launch(False, '2 0\n', token + reply, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((reply, result, data))
    # Later arguments may resume tool 1 before tool 0. A buffered message
    # instead carries whole calls in array order, without delta indices.
    arguments = ('data: {"choices":[{"index":0,"delta":{"tool_calls":['
                 '{"index":1,"function":{"arguments":" "}},'
                 '{"index":0,"function":{"arguments":" "}}]},"finish_reason":null}]}\n\n')
    reply = tools + arguments + end + usage + done
    result, data = launch(False, '2 0\n', 'json:' + reply)
    if result.returncode or data or result.stdout != reply.encode():
        raise AssertionError((result, data))
    message = '{"choices":[{"message":{"tool_calls":[{"id":"a"},{"id":"b"}]},"finish_reason":"tool_calls"}]}'
    result, data = launch(False, '1 0\n', 'nonstream:' + message, body=b'{"stream":false}')
    if result.returncode or data or result.stdout != message.encode():
        raise AssertionError((result, data))
    print('PASS reject malformed second tool index (14), preserve interleaved and buffered calls (2)')
    # A result keyed by one ID cannot be paired with two calls. Compare
    # decoded IDs, even if separate SSE frames use different JSON escapes.
    first = 'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a"}]}}]}\n\n'
    second = 'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"id":"b"}]}}]}\n\n'
    separate = first + second + tools + arguments + end + done
    together = tools.replace('"index":0,"function"', '"index":0,"id":"a","function"').replace(
        '"index":1,"function"', '"index":1,"id":"b","function"') + end + done
    for good, token, body, prompt in ((message, 'nonstream:', b'{"stream":false}', '1 0\n'),
                                      (separate, 'stream:', b'{"stream":true}', '2 0\n'),
                                      (together, 'stream:', b'{"stream":true}', '2 0\n')):
        for mode, request in ((token, body), ('json:', b'{}')):
            invalid = [good.replace('"b"', duplicate) for duplicate in ('"a"', r'"\u0061"')]
            if good != message:
                invalid.append(good.replace('"index":1', '"index":0', 1))
            for bad in invalid:
                result, data = launch(False, prompt, mode + bad, body=request)
                if (result.returncode != 1 or result.stdout or data or
                        not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                    raise AssertionError((bad, result, data))
            result, data = launch(False, prompt, mode + good, body=request)
            if result.returncode or data or result.stdout != good.encode():
                raise AssertionError((good, result, data))
    print('PASS reject conflicting IDs and indices across calls (16), preserve distinct IDs on retry (6)')
    # A completed pair cannot be replayed by ID if just one call has
    # one. Defer this check until the finish event, after all fragments.
    for token, body in (('stream:', b'{"stream":true}'), ('json:', b'{}')):
        for bad in (first + tools + arguments + end + done,
                    tools + second + arguments + end + usage + done,
                    together.replace(',"id":"b"', '')):
            result, data = launch(False, '2 0\n', token + bad, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((bad, result, data))
        for good in (first + tools + arguments + second + end + done,
                     first + tools + end.replace('"tool_calls"', '"length"') + done):
            result, data = launch(False, '2 0\n', token + good, body=body)
            if result.returncode or data or result.stdout != good.encode():
                raise AssertionError((good, result, data))
    print('PASS reject partial tool ID bindings (6), preserve late IDs and length truncation (4)')
    # The completed stream must map to the same nonempty array as JSON.
    # An absent first or middle call is only detectable at finish.
    for token, body, prompt, invalid, good in (
            ('stream:', b'{"stream":true}', '2 0\n',
             (end + done, second + end + done,
              first + second.replace('"index":1', '"index":2') + end + done,
              first + final + done),
             second + first + end + done),
            ('nonstream:', b'{"stream":false}', '1 0\n',
             (message.replace('{"id":"a"},{"id":"b"}', ''),
              message.replace('"finish_reason":"tool_calls"', '"finish_reason":"stop"')),
             message)):
        for bad in invalid:
            result, data = launch(False, prompt, token + bad, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((bad, result, data))
        result, data = launch(False, prompt, token + good, body=body)
        if result.returncode or data or result.stdout != good.encode():
            raise AssertionError((good, result, data))
    print('PASS reject missing calls and inconsistent tool termination (6), preserve completed retries (2)')
    # Each index must independently reconstruct a JSON object that the
    # next turn can read. Test reversed fragment order across two calls.
    def argument_frame(index, part):
        delta = {'tool_calls': [{'index': index, 'function': {'arguments': part}}]}
        return 'data: ' + json.dumps({'choices': [{'delta': delta}]}) + '\n\n'

    def whole_calls(argument):
        calls = [{'id': name, 'function': {'name': name, 'arguments': value}}
                 for name, value in (('a', '{}'), ('b', argument))]
        return json.dumps({'choices': [{'message': {'tool_calls': calls}, 'finish_reason': 'tool_calls'}]})

    prefix = first + second + argument_frame(0, '{')
    for value in ('{', '[]', 'null', '{"x":[{"a":1,"a":2}]}', {},
                  r'{"x":"\ud800"}', r'{"x":[{"\udcff":"v"}]}', '{"x":1e999}',
                  '{"x":18446744073709551616}', '{"x":-9223372036854775809}'):
        for token, body, prompt, bad in (
                ('nonstream:', b'{"stream":false}', '1 0\n', whole_calls(value)),
                ('stream:', b'{"stream":true}', '2 0\n',
                 prefix + argument_frame(1, value) + argument_frame(0, '}') + end + done)):
            result, data = launch(False, prompt, token + bad, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((bad, result, data))
    partial = prefix + argument_frame(1, '{"x":') + argument_frame(0, '}')
    # A misspelled termination must not bypass argument validation.
    for token, body, prompt, truncated in (
            ('stream:', b'{"stream":true}', '2 0\n', partial + end + done),
            ('nonstream:', b'{"stream":false}', '1 0\n', whole_calls('{"x":'))):
        before, _, after = truncated.rpartition('"tool_calls"')
        for reason in ('tool_call', 'tool_calls ', 'Length'):
            bad = before + json.dumps(reason) + after
            result, data = launch(False, prompt, token + bad, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((bad, result, data))
        good = before + '"length"' + after
        result, data = launch(False, prompt, token + good, body=body)
        if result.returncode or data or result.stdout != good.encode():
            raise AssertionError((good, result, data))
    print('PASS reject unsupported tool termination (6), preserve length retries (2)')
    bounds = r'[-9223372036854775808,18446744073709551615,"\ud83d\ude80",true,null]}'
    for token, body, prompt, good in (
            ('stream:', b'{"stream":true}', '2 0\n', partial + argument_frame(1, bounds) + end + done),
            ('stream:', b'{"stream":true}', '2 0\n', partial + end.replace('"tool_calls"', '"length"') + done),
            ('nonstream:', b'{"stream":false}', '1 0\n', whole_calls('{"x":' + bounds))):
        result, data = launch(False, prompt, token + good, body=body)
        if result.returncode or data or result.stdout != good.encode():
            raise AssertionError((good, result, data))
    print('PASS reject malformed second tool arguments (20), preserve interleaving, truncation and retry (3)')
    # Escaped UTF-16 surrogates can also appear in the function name or
    # the outer string holding an argument fragment, despite ASCII framing.
    for token, body, prompt, good in (
            ('nonstream:', b'{"stream":false}', '1 0\n', whole_calls('{"x":"台北"}')),
            ('stream:', b'{"stream":true}', '2 0\n',
             prefix + argument_frame(1, '{"x":"台北"}').replace(
                 '"arguments":', '"name": "b", "arguments":') + argument_frame(0, '}') + end + done)):
        invalid = [good.replace('"name": "b"', '"name": ' + name)
                   for name in ('""', 'true', r'"b\ud800"')]
        invalid.append(good.replace(r'\u53f0', r'\udc00'))
        for bad in invalid:
            result, data = launch(False, prompt, token + bad, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((bad, result, data))
        result, data = launch(False, prompt, token + good, body=body)
        if result.returncode or data or result.stdout != good.encode():
            raise AssertionError((good, result, data))
    print('PASS reject invalid tool names and undecodable argument text (8), preserve Unicode retries (2)')
    # ChatResponse introduces a function once, then interleaves argument
    # fragments. A second name on the same index cannot change the target.
    typed = whole_calls('{}').replace('"function":', '"type":"function","function":')
    introduction = second.replace('"id":"b"', '"id":"b","type":"function"')
    name = 'data: {"choices":[{"delta":{"tool_calls":[{"index":1,"function":{"name":"read"}}]}}]}\n\n'
    complete = first + introduction + tools
    for token, body, prompt, invalid, good in (
            ('nonstream:', b'{"stream":false}', '1 0\n',
             (typed.replace('"name": "b", ', ''),
              typed.replace('"type":"function","function": {"name": "b", "arguments": "{}"}', '"type":"function"'),
              typed.replace('"type":"function",', '', 1),
              typed.replace('"type":"function"', '"type":"other"', 1)),
             typed),
            ('stream:', b'{"stream":true}', '2 0\n',
             (complete + end + done,
              complete + name + name.replace('read', 'write') + end + done),
             complete + name + name.replace('read', r'r\u0065ad') + end + done)):
        for bad in invalid:
            result, data = launch(False, prompt, token + bad, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((bad, result, data))
        result, data = launch(False, prompt, token + good, body=body)
        if result.returncode or data or result.stdout != good.encode():
            raise AssertionError((good, result, data))
    print('PASS reject missing or conflicting tool metadata (6), preserve late and repeated names (2)')
    # One fully assembled function cannot stand in for an ID-only peer.
    # Until finish, either call may still receive its function.
    functions = [argument_frame(i, '{}').replace('"arguments":', '"name": "read", "arguments":')
                 for i in (0, 1)]
    for token, body in (('stream:', b'{"stream":true}'), ('json:', b'{}')):
        for i in (0, 1):
            incomplete = first + second + functions[i]
            result, data = launch(False, '2 0\n', token + incomplete + end + done, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((i, result, data))
            for good in (incomplete + functions[1 - i] + end + done,
                         incomplete + end.replace('"tool_calls"', '"length"') + done):
                result, data = launch(False, '2 0\n', token + good, body=body)
                if result.returncode or data or result.stdout != good.encode():
                    raise AssertionError((good, result, data))
    print('PASS reject missing interleaved functions (4), preserve late functions and length (8)')
    # Even a syntactically complete argument object is invalid if one
    # fragment came from another request using the same tool index.
    def identified(frame, **changes):
        obj = json.loads(frame.removeprefix('data: '))
        obj.update(id='chatcmpl-current', model='Nano', created=4294967297)
        obj.update(changes)
        return 'data: ' + json.dumps(obj) + '\n\n'

    start = identified(first) + identified(argument_frame(0, '{"file":'))
    fragment = argument_frame(0, '"a"}')
    finish = identified(end) + done
    for token, body in (('stream:', b'{"stream":true}'), ('json:', b'{}')):
        for changes in (dict(id='chatcmpl-other'), dict(model='Other'), dict(created=1),
                        dict(created=4294967297.0), dict(id=''), dict(model='\ud800')):
            bad = start + identified(fragment, **changes) + finish
            result, data = launch(False, '2 0\n', token + bad, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((bad, result, data))
        good = start + identified(fragment).replace('Nano', r'N\u0061no') + finish
        result, data = launch(False, '2 0\n', token + good, body=body)
        if result.returncode or data or result.stdout != good.encode():
            raise AssertionError((good, result, data))
    print('PASS reject mismatched completion headers (12), preserve escaped metadata on retry (2)')
    # Dropping a misplaced middle fragment would still leave {"file":""}.
    # Reject it at each nesting level before releasing the buffered reply.
    start = first + argument_frame(0, '{"file":"')
    finish = argument_frame(0, '"}') + end + done
    for token, body in (('stream:', b'{"stream":true}'), ('json:', b'{}')):
        for misplaced in ({'arguments': 'a'}, {'tool_calls': [{'index': 0, 'arguments': 'a'}]},
                          {'tool_calls': [{'index': 0, 'function': {'argument': 'a'}}]}):
            middle = 'data: ' + json.dumps({'choices': [{'delta': misplaced}]}) + '\n\n'
            result, data = launch(False, '2 0\n', token + start + middle + finish, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((misplaced, result, data))
        # A bare fragment is not metadata, even without a completion header.
        # The legacy standalone format must not mix with native choices.
        bare = json.loads(argument_frame(0, 'a').removeprefix('data: '))['choices'][0]
        for payload in (bare, bare['delta'], {'arguments': 'a'}):
            middle = 'data: ' + json.dumps(payload) + '\n\n'
            for bad in (middle + start + finish, start + middle + finish):
                result, data = launch(False, '2 0\n', token + bad, body=body)
                if (result.returncode != 1 or result.stdout or data or
                        not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                    raise AssertionError((bad, result, data))
        for metadata in ('', 'data: {"trace":1}\n\n'):
            good = start + metadata + argument_frame(0, 'a') + finish
            result, data = launch(False, '2 0\n', token + good, body=body)
            if result.returncode or data or result.stdout != good.encode():
                raise AssertionError((good, result, data))
    print('PASS reject misplaced tool fragments (18), preserve complete argument retries (4)')
    # Tool history rejects delta indices and unknown fields. A message
    # cannot replace an SSE delta, nor can text resume after tool output.
    for token, body, prompt, invalid, good in (
            ('nonstream:', b'{"stream":false}', '1 0\n',
             (typed.replace('"id": "b"', '"id": "b", "index": 1'),
              typed.replace('"id": "b"', '"id": "b", "extra": 1'),
              typed.replace('"name": "b"', '"name": "b", "extra": 1'),
              typed.replace('"message"', '"delta"').replace('"id": "a"', '"id": "a", "index": 0')
                   .replace('"id": "b"', '"id": "b", "index": 1')),
             typed),
            ('stream:', b'{"stream":true}', '2 0\n',
             ('data: ' + typed + '\n\n' + done, separate.replace(end, delta + end)),
             delta + separate)):
        for bad in invalid:
            result, data = launch(False, prompt, token + bad, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((bad, result, data))
        result, data = launch(False, prompt, token + good, body=body)
        if result.returncode or data or result.stdout != good.encode():
            raise AssertionError((good, result, data))
    print('PASS reject wrong tool framing, late text and unreplayable fields (6), preserve retries (2)')
    # A valid call cannot make a malformed assistant prefix replayable.
    # In streaming mode that prefix arrives before the first call ID.
    for stream in (False, True):
        def with_prefix(**fields):
            if stream:
                return 'data: ' + json.dumps({'choices': [{'delta': fields}]}) + '\n\n' + separate
            obj = json.loads(typed)
            obj['choices'][0]['message'].update(fields)
            return json.dumps(obj)

        token, body, prompt = (('stream:', b'{"stream":true}', '2 0\n') if stream else
                               ('nonstream:', b'{"stream":false}', '1 0\n'))
        invalid = [with_prefix(role='user'), with_prefix(content=123), with_prefix(content='\ud800')]
        if not stream:
            invalid.append(with_prefix(tool_call_id='a'))
        for bad in invalid:
            result, data = launch(False, prompt, token + bad, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((bad, result, data))
        for good in (with_prefix(role='assistant', content='查詢'), with_prefix(content=None)):
            result, data = launch(False, prompt, token + good, body=body)
            if result.returncode or data or result.stdout != good.encode():
                raise AssertionError((good, result, data))
    print('PASS reject invalid assistant tool prefixes (7), preserve Unicode and null retries (4)')
    # The outer reply can be entirely ASCII while the ID itself is
    # impossible to encode for the next tool result.
    for good, token, body, prompt in ((message, 'nonstream:', b'{"stream":false}', '1 0\n'),
                                      (separate, 'stream:', b'{"stream":true}', '2 0\n')):
        for invalid_id in (r'"x\ud83d"', r'"x\ude80"'):
            bad = good.replace('"b"', invalid_id)
            result, data = launch(False, prompt, token + bad, body=body)
            if (result.returncode != 1 or result.stdout or data or
                    not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
                raise AssertionError((bad, result, data))
        valid = good.replace('"b"', r'"x\u0000\ud83d\ude80"')
        result, data = launch(False, prompt, token + valid, body=body)
        if result.returncode or data or result.stdout != valid.encode():
            raise AssertionError((valid, result, data))
    print('PASS reject lone surrogates in tool IDs (4), preserve NUL and surrogate pair (2)')
    check_choice_framing()
    check_late_usage_role()
    check_tool_restart()
    check_misplaced_choice_payload()
    # A leading keepalive or metadata field must not disable SSE validation
    # when the request omitted stream.
    for prefix in (': keepalive\n\n', 'event: message\n', 'id: 1\n', 'retry: 30\n',
                   'id\n', 'event\r\n', 'retry\r'):
        reply = prefix + tools.replace('"index":1,', '"index":true,') + end + done
        result, data = launch(False, '2 0\n', 'json:' + reply)
        if (result.returncode != 1 or result.stdout or data or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((reply, result, data))
        reply = prefix + tools + end + done
        result, data = launch(False, '2 0\n', 'json:' + reply)
        if result.returncode or data or result.stdout != reply.encode():
            raise AssertionError((result, data))
    print('PASS inferred SSE checks indices after metadata and preserves valid bytes (14)')
    for count in (1, 2, 3):
        result, data = launch(False, f'{count} 0\n', 'sse-done-exit:eof-reset')
        if (result.returncode != 1 or result.stdout or data or
                b'codec failed after SSE terminator' not in result.stderr or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident response failed')):
            raise AssertionError((count, result, data))
    print('PASS buffered SSE withheld despite complete [DONE] on codec failure after either reset (3)')
    # Once the response marker has arrived, a worker failure takes
    # precedence even if the codec also exits halfway through a character.
    for count in (1, 2, 3):
        result, data = launch(False, f'{count} 0\n', 'sse-both-exit:eof-reset')
        if (result.returncode != 1 or result.stdout or data or
                b'worker failed after reset' not in result.stderr or
                b'failed inside SSE character' not in result.stderr or
                not result.stderr.rstrip().endswith(b'RuntimeError: resident worker failed')):
            raise AssertionError((count, result, data))
    print('PASS failed worker before failed partial SSE body on lone ID, final next and cancel (3)')
    for count in (2, 3):
        for token in ('262144', '0042', '-1'):
            result, data = launch(True, f'{count} 0\n', 'next:' + token)
            if (not result.returncode or result.stdout or data or
                    b'codec EOF after next' not in result.stderr or
                    b'worker EOF after invalid ID' not in result.stderr or
                    b'missing resident token' not in result.stderr):
                raise AssertionError((count, token, result, data))
    print('PASS HTTP invalid ID after next final=3 nonfinal=3')
    for token in ('262144', '0000042', 'oversize'):
        result, data = launch(True, '1 1\n', token)
        if (not result.returncode or result.stdout or data or b'forwarded' in result.stderr or
                b'missing resident token' not in result.stderr or
                (token == 'oversize' and b'worker drained' not in result.stderr)):
            raise AssertionError((token, result, data))
    # CLI connects worker stdout to the codec directly, which closes the
    # pipe on an overlong line. No response is permitted after that EOF.
    result, data = launch(False, '1 1\n', 'oversize')
    if (not result.returncode or result.stdout or data or b'forwarded' not in result.stderr or
            b'worker drained' not in result.stderr or b'incomplete resident exchange' not in result.stderr):
        raise AssertionError((result, data))
    print('PASS invalid final token HTTP=3 CLI=1 pipe_drains=2')


if __name__ == '__main__':
    # Expand inside each stand-in: a full line can exceed exec's limit
    # for a single argument or environment variable.
    if len(sys.argv) > 1 and os.environ['PROMPT'].startswith('long:'):
        _, count, length = os.environ['PROMPT'].split(':')
        os.environ['PROMPT'] = count + ' 262143' * int(length) + '\n'
    if len(sys.argv) == 1:
        replay()
    elif sys.argv[1] == '--resident-step' and len(sys.argv) > 3 and sys.argv[2] != 'fixture':
        worker()
    else:
        options = sys.argv[3:] if sys.argv[1] == '--resident-step' else sys.argv[4:]
        if os.environ.get('EXPECT_SELECTED') and options != ['--selected-32k']:
            raise ValueError('wrong codec mode')
        codec(sys.argv[1] == '--resident-http')
