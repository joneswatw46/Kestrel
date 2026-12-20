"""Check Kestrel's host tokenizer against the official v15 encoder, without CUDA."""
import argparse
import hashlib
from importlib.metadata import version
import itertools
from pathlib import Path
import random
import string
import subprocess
import tempfile

from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


def compare(exe, root, mode, inputs, reference):
    out = subprocess.check_output([exe, mode, root, *inputs])
    rows = [list(map(int, line.split())) for line in out.splitlines()]
    assert len(rows) == len(inputs)
    for text, got in zip(inputs, rows):
        expected = reference(text)
        assert got == expected, (mode, repr(text), got, expected)
    print(f'PASS {mode} inputs={len(inputs)} ids={sum(map(len, rows))}', flush=True)


def audit(exe, root):
    assert version('mistral-common') == '1.13.1' and version('tiktoken') == '0.12.0'
    path = root / 'tekken.json'
    data = bytearray(path.read_bytes())
    assert hashlib.sha256(data).hexdigest() == '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c'
    model = MistralTokenizer.from_file(str(path))

    def plain(text):
        return model.instruct_tokenizer.tokenizer.encode(text, bos=True, eos=False)

    def chat(text):
        request = ChatCompletionRequest(messages=[UserMessage(content=text)])
        return model.encode_chat_completion(request).tokens

    assert plain('aab') == [1, 1097, 1419]
    assert plain('The capital of France is') == [1, 2599, 9056, 1398, 10188, 1460]
    assert chat('aab') == [1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418,
                           34037, 23665, 37, 3, 1097, 1419, 4]
    triples = [''.join(s) for s in itertools.product(string.ascii_lowercase, repeat=3)]
    compare(exe, root, '--encode', triples, plain)
    edge = ['', 'aab', 'aaa', 'aaab', 'ababab', 'The capital of France is', '你好', ' Aab ',
            'reset', '[INST]', '[/INST]', '<s>', '</s>', '[MODEL_SETTINGS]', 'a\r\nb\n\n',
            '12345', 'a1234567b', '１２３４５６７８', 'Ẹe\u0301ß🙂', '🌍👩‍💻', 'a\t \u00a0b',
            'HelloWORLD', "we're", '  ', 'x' * 1025, '123' * 80, ' ' * 1024]
    rng = random.Random(37)
    alphabet = string.ascii_letters + string.digits + ' 我好é\u0301😂\n\r\t._/+-'
    mixed = [''.join(rng.choices(alphabet, k=rng.randint(1, 60))) for _ in range(512)]
    compare(exe, root, '--encode', edge + mixed, plain)
    compare(exe, root, '--encode-chat', edge + mixed, chat)

    def reject(*args):
        result = subprocess.run([exe, *args], capture_output=True, timeout=30)
        assert result.returncode == 1 and not result.stdout and result.stderr, result

    reject('--encode', root)
    reject('--encode-chat', root, 'valid', b'\xff')
    reject('--chat', '2', root, 'valid', b'\xc3')
    reject('--chat', '2048', root, 'aab')
    reject('--chat', '1', root, 'a ' * 2049)
    with tempfile.TemporaryDirectory() as temp:
        bad = Path(temp) / 'tekken.json'
        bad.write_bytes(data[:-1])
        reject('--encode', temp, 'aab')
        data[-1] ^= 1
        bad.write_bytes(data)
        reject('--encode', temp, 'aab')
    print('PASS invalid=7')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('exe')
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    audit(args.exe, args.checkpoint)
