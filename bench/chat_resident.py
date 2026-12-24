"""One offline Nano request. Feed a single JSON line on stdin.

python3 -B bench/chat_resident.py KESTREL_CHAT_ENCODE_TEST KESTREL_PREFIX CHECKPOINT [--http-fd FD] [--selected-32k]
"""
import json
import math
import os
import select
import subprocess
import sys


# ResidentChatStep emits one decimal count, then the Nano prompt IDs.
SHORT_CONTEXT = 2048
SELECTED_CONTEXT = 32768
# A field without a colon has an empty value. A leading colon is a comment.
SSE_METADATA = (b'event', b'id', b'retry')
SSE_PREFIXES = (b':',) + tuple(name + sep for name in (b'data', *SSE_METADATA)
                              for sep in (b':', b'\r', b'\n'))


def nano_id(field):
    return (1 <= len(field) <= 6 and field.isdigit() and
            (field == b'0' or not field.startswith(b'0')) and int(field) < 262144)


def codec_command(command, selected):
    if selected:
        flags = ('KV', 'INDEX_KEYS', 'INDEX_CHECK', 'INDEX_RANK', 'SELECTED')
        if (any(os.environ.get('KESTREL_FP8_' + key) != '1' for key in flags) or
                'KESTREL_FP8_PROJECTION_TRACE' in os.environ):
            raise ValueError('--selected-32k requires selected FP8 without projection capture')
        return [*command, '--selected-32k']
    return command


def read_prompt(source, selected):
    context = SELECTED_CONTEXT if selected else SHORT_CONTEXT
    # The longest line reserves a single output and uses six-digit IDs.
    max_bytes = len(b'1\n') + (context - 1) * len(b' 262143')
    return source.readline(max_bytes + 1)


def prompt_fields(line, error, selected=False):
    # Match generate_prompt's exact single-space, LF-terminated protocol.
    count, *ids = line.removesuffix(b'\n').split(b' ')
    if (not line.endswith(b'\n') or not ids or not 1 <= len(count) <= 4
            or not count.isdigit() or count.startswith(b'0')
            or int(count) > SHORT_CONTEXT
            or int(count) + len(ids) > (SELECTED_CONTEXT if selected else SHORT_CONTEXT)
            or not all(map(nano_id, ids))):
        raise ValueError(error)
    return count, ids


def launch_fields(line, source, error, selected=False):
    """Keep long prompts and image JSON out of argv. Leave control bytes unread."""
    if not line.startswith(b'image '):
        count, ids = prompt_fields(line, error, selected)
        if int(count) + len(ids) > SHORT_CONTEXT:
            return count, ['--stdin-prompt'], line[len(count) + 1:]
        return count, ids, b''
    fields = line.removesuffix(b'\n').split(b' ')
    if len(fields) != 3 or not line.endswith(b'\n'):
        raise ValueError(error)
    _, count, length = fields
    if (not 1 <= len(count) <= 4 or not count.isdigit() or count.startswith(b'0')
            or int(count) >= SHORT_CONTEXT or not 1 <= len(length) <= 7
            or not length.isdigit() or length.startswith(b'0') or int(length) > 1 << 20):
        raise ValueError(error)
    body = source.read(int(length))
    if len(body) != int(length):
        raise ValueError(error)
    return count, ['--stdin-image', length], body


def submit_payload(destination, replies, payload, mode):
    # No reply is legal before the complete payload. If the worker writes
    # first, a blocking write can leave both ends waiting on full pipes.
    ready = select.poll()
    ready.register(replies, select.POLLIN)
    ready.register(destination, select.POLLOUT)
    pending = memoryview(payload)
    while pending:
        if any(fd == replies.fileno() for fd, _ in ready.poll()):
            raise ValueError(f'premature resident {mode.removeprefix("--stdin-")} reply')
        # A ready pipe accepts at least PIPE_BUF bytes without blocking.
        sent = os.write(destination.fileno(), pending[:select.PIPE_BUF])
        pending = pending[sent:]


def relay_token(api, worker):
    token = worker.stdout.readline(len(b'262143\n'))
    if not token.endswith(b'\n') or not nano_id(token[:-1]):
        raise ValueError('missing resident token')
    api.stdin.write(token)
    api.stdin.flush()


def send_action(worker, action):
    replies = select.poll()
    replies.register(worker.stdout, select.POLLIN)
    if replies.poll(0):
        raise ValueError('premature resident step reply')
    worker.stdin.write(action)


def relay_worker(api, args, count, payload, mode, transport):
    # Read the worker directly during a large upload. A codec waiting
    # for a one-step reset will never send next/cancel for an early ID.
    # Do not read ahead into a Python buffer: poll must see any bytes
    # the worker sent before the corresponding next/cancel command.
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0) as worker:
        if payload:
            submit_payload(worker.stdin, worker.stdout, payload, mode)
        ack = b'done\n'
        for step in range(int(count)):
            relay_token(api, worker)
            if step + 1 == int(count):
                break
            # Reject an unterminated command at the longest legal line.
            action = api.stdout.readline(len(b'cancel\n'))
            if action not in (b'next\n', b'cancel\n'):
                raise ValueError(f'incomplete resident {transport} exchange')
            send_action(worker, action)
            if action == b'cancel\n':
                ack = b'cancelled\n'
                break
        worker.stdin.close()
        # Streaming deltas may already be visible. Withhold the reset
        # until the worker has exited cleanly with exactly one ack.
        ack_match = worker.stdout.readline(len(ack)) == ack
        # Drain unexpected output in bounded chunks before waiting.
        # A full pipe must not prevent the worker from reporting its exit.
        while worker.stdout.read(65536):
            ack_match = False
        worker_exit = worker.wait()
        if not ack_match or worker_exit:
            raise RuntimeError(f'unconfirmed resident {transport} reset '
                               f'(ack_match={ack_match}, worker_exit={worker_exit})')
    api.stdin.write(ack)
    api.stdin.close()


def serve_http(codec, prefix, checkpoint, fd, *, selected=False):
    """Serve one connected socket. The caller owns the socket and deadlines."""
    command = codec_command([codec, '--resident-http', checkpoint, str(fd)], selected)
    with subprocess.Popen(command, pass_fds=(fd,),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as api:
        prompt = read_prompt(api.stdout, selected)
        if not prompt:
            # Rejected HTTP requests finish without launching a worker.
            if api.wait():
                raise RuntimeError('resident HTTP admission failed')
            return
        count, fields, payload = launch_fields(prompt, api.stdout, 'invalid resident HTTP prompt', selected)
        args = [prefix, '--resident-step', count, checkpoint, *fields]
        relay_worker(api, args, count, payload, fields[0], 'HTTP')
        # The HTTP response goes to the socket. A single stdout byte is
        # already an error. Exit the context to close the pipe before wait.
        if api.stdout.read(1) or api.wait():
            raise RuntimeError('resident HTTP delivery failed')


def tool_text(value, *, allow_empty=False):
    # json.loads accepts escaped lone surrogates that cannot be written
    # back as UTF-8 for the next assistant/tool turn.
    if not isinstance(value, str) or (not value and not allow_empty):
        raise ValueError('invalid tool text')
    value.encode('utf-8')
    return value


def check_argument_values(value):
    # The inner JSON can hide another layer of escapes. Match the UTF-8
    # and numeric ranges of the native simdjson DOM used for tool history.
    if isinstance(value, dict):
        for key, child in value.items():
            key.encode('utf-8')
            check_argument_values(child)
    elif isinstance(value, list):
        for child in value:
            check_argument_values(child)
    elif isinstance(value, str):
        value.encode('utf-8')
    elif type(value) is int and not -(1 << 63) <= value < (1 << 64):
        raise ValueError('tool integer out of range')
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError('tool number out of range')


class ToolBindings:
    def __init__(self, request=None):
        # A standalone framing replay has no request vocabulary. For an
        # admitted chat, omitted tools means no function may be generated.
        self.allowed = None
        self.history_ids = set()
        if request is not None and ('messages' in request or 'tools' in request):
            self.allowed = {tool['function']['name'] for tool in request.get('tools', [])}
            # ChatCodec reserves IDs even after their results have arrived.
            self.history_ids = {call['id'] for message in request.get('messages', [])
                                for call in message.get('tool_calls', [])}
        self.completion = {}
        self.native_completion = False
        self.standalone_payload = False
        self.admitted = request is not None and 'messages' in request
        self.needs_assistant = self.admitted
        self.has_text = False
        self.expect_role = True if self.needs_assistant else None
        self.invalid_role = False
        self.request_model = request.get('model') if self.needs_assistant else None
        self.index_by_id = {}
        self.id_by_index = {}
        self.arguments = {}
        self.names = {}
        self.declared = set()
        self.invalid_tool_order = False
        self.truncated_calls = False

    def check_completion(self, frame, *, streaming):
        # ChatResponse reuses one header for every delta. Bind each
        # supplied field before appending any fragments to this request.
        kind = 'chat.completion.chunk' if streaming else 'chat.completion'
        if frame.get('object', kind) != kind:
            raise ValueError('wrong completion object')
        if 'object' in frame:
            self.native_completion = True
        if self.native_completion and self.invalid_role:
            raise ValueError('missing or repeated assistant role')
        self.check_identity(frame)

    def check_identity(self, frame):
        for key in ('id', 'model', 'created'):
            if key not in frame:
                continue
            value = frame[key]
            if key == 'created':
                if type(value) is not int or not 0 <= value < (1 << 63):
                    raise ValueError('invalid completion time')
            else:
                tool_text(value)
            if self.completion.setdefault(key, value) != value:
                raise ValueError('conflicting completion metadata')


def checked_json(text):
    def invalid_number(value):
        raise ValueError(value)

    def unique_fields(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError('duplicate chat field')
        return obj

    return json.loads(text, parse_constant=invalid_number, object_pairs_hook=unique_fields)


def choice_finished(payload, *, allow_usage=False, tool_bindings=None, request=None):
    """Return None for a frame without a choice, or the single choice's end state."""
    obj = checked_json(payload.decode('utf-8'))
    if not isinstance(obj, dict):
        raise ValueError('expected a JSON object')
    # An error document is never a successful response or SSE metadata,
    # even if the codec also supplied a finish event and [DONE].
    if obj.get('error') is not None:
        raise ValueError('resident error response')
    streaming = tool_bindings is not None
    if not streaming:
        tool_bindings = ToolBindings(request)
    # ChatEndpoint admits and replies with the same model. A whole reply
    # from another model can still have internally consistent headers.
    if (tool_bindings.request_model is not None and 'model' in obj and
            obj['model'] != tool_bindings.request_model):
        raise ValueError('wrong response model')
    payload_fields = {'content', 'tool_calls', 'function', 'arguments'}
    has_payload = not payload_fields.isdisjoint(obj) or 'delta' in obj or 'message' in obj
    if 'choices' not in obj:
        # A declared completion is never standalone metadata. Otherwise
        # an omitted choices field silently drops even a middle delta.
        if obj.get('object') in ('chat.completion', 'chat.completion.chunk'):
            raise ValueError('missing chat choices')
        # A usage record may omit choices entirely. Bind its header to
        # the same turn as choices=[] without binding unrelated traces.
        if streaming and tool_bindings.admitted and 'usage' in obj:
            tool_bindings.check_identity(obj)
        if has_payload and streaming:
            tool_bindings.standalone_payload = True
        return None
    # Never skip a misplaced fragment, even if the remaining arguments
    # still parse. Keep unrelated metadata and finish-only choices legal.
    if has_payload:
        raise ValueError('misplaced completion payload')
    if allow_usage and obj['choices'] == [] and 'usage' in obj:
        tool_bindings.check_completion(obj, streaming=streaming)
        return None
    choices = obj['choices']
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError('expected one chat choice')
    # ChatResponse::start emits the role once. A second start can splice
    # a cancelled turn into its retry even when both headers match.
    # Remember violations until a later frame identifies a native reply.
    if tool_bindings.expect_role is not None:
        part = choices[0].get('delta' if streaming else 'message')
        has_role = isinstance(part, dict) and 'role' in part
        if has_role != tool_bindings.expect_role:
            tool_bindings.invalid_role = True
        tool_bindings.expect_role = False
    tool_bindings.check_completion(obj, streaming=streaming)
    if payload_fields.intersection(choices[0]):
        raise ValueError('misplaced choice payload')
    # A single choice is implicitly zero. Never join a different choice's
    # tool deltas with its finish event, even if each frame has one entry.
    index = choices[0].get('index', 0)
    if type(index) is not int or index != 0:
        raise ValueError('invalid chat choice index')
    # Tool deltas may interleave. Each needs its own integer index, unlike
    # complete message.tool_calls whose order is given by the array.
    # The next request pairs results by ID. Keep a one-to-one mapping
    # throughout this response, including frames that repeat an ID.
    index_by_id, id_by_index = tool_bindings.index_by_id, tool_bindings.id_by_index
    reason = choices[0].get('finish_reason')
    for field in ('delta', 'message'):
        # A finish-only choice may omit the payload. Never discard text
        # carried in the wrong envelope or mistake null for an omission.
        if field not in choices[0]:
            continue
        part = choices[0][field]
        if streaming != (field == 'delta') or not isinstance(part, dict):
            raise ValueError('invalid chat choice framing')
        # The assistant prefix can arrive before the first tool delta.
        # Validate it even if no ID has been assigned yet.
        if part.get('role', 'assistant') != 'assistant':
            raise ValueError('unexpected response role')
        # read_messages accepts null or omitted assistant content only
        # with nonempty calls. A role-only SSE delta is still valid.
        if part.keys() - {'role', 'content', 'tool_calls'}:
            raise ValueError('unsupported assistant field')
        content = part.get('content')
        if content is not None:
            if not isinstance(content, str):
                raise ValueError('expected assistant text')
            content.encode('utf-8')
            if field == 'delta' and id_by_index and content:
                raise ValueError('unexpected text after tool calls')
            # A complete tool history requires absent or null content,
            # even though an empty SSE fragment adds no text.
            if content or field == 'message':
                tool_bindings.has_text = True
        # A native empty answer still carries message.content="" or
        # the initial assistant role delta before its finish event.
        if 'role' in part or content is not None:
            tool_bindings.needs_assistant = False
        if 'tool_calls' not in part:
            if field == 'message' and content is None:
                raise ValueError('missing assistant text')
            continue
        calls = part['tool_calls']
        if not isinstance(calls, list) or (field == 'message' and not calls):
            raise ValueError('expected a list of tool calls')
        # Tekken cannot switch from visible text to a tool marker. An SSE
        # stream may identify itself as native only on a later frame.
        if calls and tool_bindings.has_text:
            if streaming:
                tool_bindings.invalid_tool_order = True
            elif tool_bindings.admitted and tool_bindings.native_completion:
                raise ValueError('unexpected tool calls after text')
        # Preserve ID-only messages. If any function is present, the
        # complete array must be replayable, including its last call.
        whole = field == 'message' and reason == 'tool_calls' and any(
            isinstance(call, dict) and ('function' in call or 'type' in call) for call in calls)
        for position, call in enumerate(calls):
            if not isinstance(call, dict):
                raise ValueError('invalid tool call')
            owner = call.get('index') if field == 'delta' else position
            if type(owner) is not int or owner < 0:
                raise ValueError('invalid tool call index')
            if 'type' in call:
                if call['type'] != 'function':
                    raise ValueError('unsupported tool type')
                # Native ChatResponse::tool appends in index order. A
                # complete set at finish cannot detect swapped introductions.
                if owner != len(tool_bindings.declared):
                    tool_bindings.invalid_tool_order = True
                tool_bindings.declared.add(owner)
            if whole and 'function' not in call:
                raise ValueError('missing tool function')
            # An ignored argument fragment can leave valid JSON with a
            # different value. Only deltas may add an assembly index to
            # the fields accepted by read_call on the following turn.
            allowed = {'id', 'type', 'function'}
            if streaming:
                allowed.add('index')
            if call.keys() - allowed:
                raise ValueError('unsupported tool call field')
            if 'function' in call:
                function = call['function']
                if not isinstance(function, dict):
                    raise ValueError('invalid tool function')
                if function.keys() - {'name', 'arguments'}:
                    raise ValueError('unsupported tool function field')
                if whole or 'name' in function:
                    name = tool_text(function.get('name'))
                    if tool_bindings.allowed is not None and name not in tool_bindings.allowed:
                        raise ValueError('undeclared generated tool')
                    if tool_bindings.names.setdefault(owner, name) != name:
                        raise ValueError('conflicting tool name')
                parts = tool_bindings.arguments.setdefault(owner, [])
                if 'arguments' in function:
                    fragment = tool_text(function['arguments'], allow_empty=True)
                    if fragment and owner not in tool_bindings.declared:
                        tool_bindings.invalid_tool_order = True
                    parts.append(fragment)
                # A length stop may cut a tool short. An index or type
                # alone identifies a slot, not a generated fragment.
                if 'name' in function or function.get('arguments'):
                    tool_bindings.needs_assistant = False
            if field == 'delta' and 'id' not in call:
                # Arguments can precede their ID or resume after it.
                id_by_index.setdefault(owner, None)
                continue
            call_id = tool_text(call.get('id'))
            if call_id in tool_bindings.history_ids:
                raise ValueError('reused historical tool ID')
            if (index_by_id.setdefault(call_id, owner) != owner or
                    id_by_index.get(owner) not in (None, call_id)):
                raise ValueError('conflicting tool call ID')
            id_by_index[owner] = call_id
            tool_bindings.needs_assistant = False
        # Untyped shorthand is supported, but a typed message must carry
        # type=function on every complete call for chat_input::read_call.
        if whole and tool_bindings.declared and any('type' not in call for call in calls):
            raise ValueError('missing tool type')
    # A worker's cancellation acknowledgement is not a choice finish.
    # Match the terminal values emitted by ChatResponse::finish.
    if reason is not None and reason not in ('stop', 'length', 'tool_calls'):
        raise ValueError('invalid finish reason')
    if reason is not None and tool_bindings.needs_assistant:
        raise ValueError('missing assistant response')
    if reason == 'tool_calls':
        check_tool_calls(tool_bindings)
    elif id_by_index and reason is not None:
        if reason != 'length':
            raise ValueError('unexpected tool finish reason')
        # For SSE a trailing usage record may identify the native codec.
        tool_bindings.truncated_calls = True
        if not streaming and tool_bindings.admitted and tool_bindings.native_completion:
            check_tool_calls(tool_bindings)
    return reason is not None


def check_tool_calls(tool_bindings):
    # Completed deltas must reconstruct a nonempty message.tool_calls
    # array without holes. Check only at finish: calls may interleave.
    index_by_id, id_by_index = tool_bindings.index_by_id, tool_bindings.id_by_index
    if not id_by_index or max(id_by_index) != len(id_by_index) - 1:
        raise ValueError('missing completed tool call')
    # ChatResponse introduces each call as a function. If every
    # introduction was lost, argument-only shorthand must not mask it.
    if ((tool_bindings.native_completion or tool_bindings.allowed is not None) and
            tool_bindings.declared != id_by_index.keys()):
        raise ValueError('missing native tool declaration')
    # Preserve argument-only streams. Once IDs are used, every
    # completed call needs one for the next turn's result lookup.
    if (index_by_id or tool_bindings.declared) and None in id_by_index.values():
        raise ValueError('missing tool call ID')
    # A typed SSE introduction can arrive separately from the name.
    if not tool_bindings.declared.issubset(tool_bindings.names):
        raise ValueError('missing tool name')
    # As in a complete message, an ID-only call cannot accompany
    # another call with a function. Deltas may supply it up to finish.
    if tool_bindings.arguments and tool_bindings.arguments.keys() != id_by_index.keys():
        raise ValueError('missing tool function')
    # Tekken checks the previous argument object before introducing a new
    # tool. A length stop may leave only the final object incomplete.
    for owner, parts in tool_bindings.arguments.items():
        if tool_bindings.truncated_calls and owner == len(id_by_index) - 1:
            continue
        args = checked_json(''.join(parts))
        if not isinstance(args, dict):
            raise ValueError('expected a tool argument object')
        check_argument_values(args)


def valid_choice_end(finished, request):
    # Only a standalone framing replay can consist of metadata or bare
    # payloads alone. A chat needs a finished choice, even with [DONE].
    if request is not None and 'messages' in request:
        return finished is True
    return finished is not False


def valid_json_object(payload, *, request=None):
    try:
        return valid_choice_end(choice_finished(payload, request=request), request)
    except (ValueError, RecursionError):
        return False


def valid_stream(response, require_done, *, request=None):
    """Check complete SSE events without rewriting the original wire bytes."""
    fields = []
    tool_bindings = ToolBindings(request)
    seen = done = False
    finished = None
    for line in response.splitlines():
        if done:
            return False
        if line:
            name, _, value = line.partition(b':')
            if name == b'data':
                fields.append(value.removeprefix(b' '))
            elif name and name not in SSE_METADATA:
                return False
            continue
        if not fields:
            continue
        # SSE joins data lines within an event with LF. A blank line
        # dispatches it, even if the next event arrives in the same write.
        payload = b'\n'.join(fields)
        fields.clear()
        if payload == b'[DONE]':
            done = True
            continue
        try:
            state = choice_finished(payload, allow_usage=finished, tool_bindings=tool_bindings)
        except (ValueError, RecursionError):
            return False
        if state is not None:
            # Inferred SSE can carry standalone metadata. A chat choice
            # still requires [DONE], even when its finish reason arrived.
            require_done = True
            # Only metadata may follow the terminal choice before [DONE].
            if finished:
                return False
            finished = state
        # Legacy payload-only streams are valid on their own. Mixing the two
        # formats would silently drop unwrapped fragments from a chat choice.
        if finished is not None and tool_bindings.standalone_payload:
            return False
        seen = True
    # ChatResponse introduces each index once, before its arguments.
    # Otherwise stale fragments can survive a retry. The native object
    # header may arrive after the fragments, even on the usage record.
    if tool_bindings.admitted and tool_bindings.native_completion:
        if tool_bindings.invalid_tool_order:
            return False
        if tool_bindings.truncated_calls:
            try:
                check_tool_calls(tool_bindings)
            except (ValueError, RecursionError):
                return False
    return seen and valid_choice_end(finished, request) and not fields and (done or not require_done)


def generate(codec, prefix, checkpoint, body, *, selected=False):
    if not body or b'\n' in body or len(body) > 1 << 20:
        raise ValueError('expected one bounded JSON line')
    command = codec_command([codec, '--resident-step', checkpoint], selected)
    with subprocess.Popen(command,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as api:
        api.stdin.write(body + b'\n')
        api.stdin.flush()
        line = read_prompt(api.stdout, selected)
        count, fields, payload = launch_fields(line, api.stdout, 'missing resident prompt', selected)
        args = [prefix, '--resident-step', count, checkpoint, *fields]
        marker = b'response\n'
        if payload:
            relay_worker(api, args, count, payload, fields[0], 'CLI')
            if api.stdout.readline(len(marker)) != marker:
                raise ValueError('incomplete resident exchange')
        else:
            # Only a single-step reply can go straight to the codec. With
            # more steps, its buffered ID reader could hide an early reply.
            remaining = int(count) - 1
            output = subprocess.PIPE if remaining else api.stdin
            with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=output, bufsize=0) as worker:
                if not remaining:
                    api.stdin.close()
                # The first ID needs no action. Each next consumes one more
                # step, and cancel ends the exchange before the last step.
                while remaining:
                    relay_token(api, worker)
                    action = api.stdout.readline(len(marker))
                    if action == marker:
                        break
                    if action not in (b'next\n', b'cancel\n'):
                        raise ValueError('incomplete resident exchange')
                    send_action(worker, action)
                    remaining = 0 if action == b'cancel\n' else remaining - 1
                # No further commands are legal. A worker may wait for EOF
                # before its reset, and the codec waits for that reset.
                worker.stdin.close()
                if worker.stdout is not None:
                    # Preserve native CLI diagnostics for a wrong reset.
                    # A matching prefix cannot justify pumping arbitrary
                    # trailing bytes into a codec that may no longer read.
                    if not remaining:
                        limit = len(b'262143\ndone\n')
                        while chunk := worker.stdout.read(limit + 1):
                            limit -= len(chunk)
                            if limit < 0:
                                raise ValueError('incomplete resident exchange')
                            api.stdin.write(chunk)
                    else:
                        # Early response marker: no worker action follows.
                        worker.stdout.close()
                    api.stdin.close()
                if not remaining and api.stdout.readline(len(marker)) != marker:
                    raise ValueError('incomplete resident exchange')
                if worker.wait():
                    raise RuntimeError('resident worker failed')
                if remaining:
                    raise ValueError('incomplete resident exchange')
        response = api.stdout.read()
        # Ignore blank lines only for control detection. Return the original
        # bytes, including any leading JSON whitespace or blank SSE lines.
        body_start = response.lstrip()
        if (api.wait() or not body_start or body_start.startswith((marker, b'response\r')) or
                marker.startswith(body_start)):
            raise RuntimeError('resident response failed')
        # A clean reset cannot make a truncated UTF-8 body fit for delivery.
        # Validate after EOF so a code point may span multiple pipe writes.
        try:
            response.decode('utf-8')
        except UnicodeDecodeError:
            raise RuntimeError('resident response failed') from None
        # With implicit framing a comment or SSE field may precede data.
        # Validate the entire reply in that case, including the first line.
        request = json.loads(body)
        stream = request.get('stream')
        if stream is True or (stream is None and body_start.startswith(SSE_PREFIXES)):
            if not valid_stream(response, stream is True, request=request):
                raise RuntimeError('resident response failed')
        elif stream is False or body_start.startswith(b'{') or 'messages' in request:
            if not valid_json_object(response, request=request):
                raise RuntimeError('resident response failed')
        return response


if __name__ == '__main__':
    args = sys.argv[1:]
    selected = len(args) > 3 and args[-1] == '--selected-32k'
    if selected:
        args.pop()
    if len(args) == 5 and args[3] == '--http-fd':
        serve_http(*args[:3], int(args[4]), selected=selected)
        sys.exit(0)
    codec, prefix, checkpoint = args
    body = sys.stdin.buffer.read((1 << 20) + 2).removesuffix(b'\n')
    sys.stdout.buffer.write(generate(codec, prefix, checkpoint, body, selected=selected))
