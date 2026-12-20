"""Offline byte-exact PNG and batch admission checks. No image library or model."""
from io import BytesIO
import struct
import subprocess
import sys
import zlib

MAGIC = b'\x89PNG\r\n\x1a\n'
END = b'\x00\x00\x00\x00IEND\xaeB`\x82'


def chunk(kind, data=b''):
    return (struct.pack('>I', len(data)) + kind + data +
            struct.pack('>I', zlib.crc32(kind + data)))


def header(width, height, mode=2, depth=8, interlace=0):
    return MAGIC + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, depth, mode, 0, 0, interlace))


def filters(w, h, c, pixels, first):
    result = bytearray()
    for y in range(h):
        tag = (first + y) % 5
        result.append(tag)
        for x in range(w * c):
            i = y * w * c + x
            a = pixels[i - c] if x >= c else 0
            b = pixels[i - w * c] if y else 0
            d = pixels[i - w * c - c] if y and x >= c else 0
            closest = min((a, b, d), key=lambda value: abs(value - (a + b - d)))
            result.append((pixels[i] - [0, a, b, (a + b) // 2, closest][tag]) % 256)
    return bytes(result)


def frame(files, limits):
    return ((' '.join(map(str, (len(files), *limits))) + '\n').encode() +
            b''.join(str(len(raw)).encode() + b'\n' + raw for raw in files))


def run(exe):
    requests = []
    expected = []
    generous = [3, 1 << 20, 1 << 20, 1 << 20]

    def send(files, reply, limits=generous):
        requests.append(frame(files, limits))
        expected.append(reply)

    def ok(w, h, c, pixels):
        return f'{w} {h} {c}\n'.encode() + pixels

    for w, h in [(1, 1), (1, 9), (2, 7), (29, 28), (33, 11)]:
        for c in [3, 4]:
            pixels = bytes((i * 41 + i // 7 * 93) % 256 for i in range(w * h * c))
            for start in range(5):
                data = zlib.compress(filters(w, h, c, pixels, start))
                split = b''.join(chunk(b'IDAT', bytes([byte])) for byte in data)
                png = header(w, h, 2 if c == 3 else 6) + split + chunk(b'IDAT') + END
                send([png], b'1\n' + ok(w, h, c, pixels))
    # Paeth ties between left/diagonal, then above/diagonal.
    tie = bytes([2, 2, 0, 3, 0, 3, 0, 3, 1, 7, 7, 7])
    send([header(2, 2) + chunk(b'IDAT', zlib.compress(filters(2, 2, 3, tie, 3))) + END],
         b'1\n' + ok(2, 2, 3, tie))
    rgb = bytes([20, 100, 199])
    head = header(29, 28)
    rows = (b'\0' + rgb * 29) * 28
    stream = zlib.compress(rows)
    body = chunk(b'IDAT', stream)
    png = head + body + END
    rgba = header(1, 1, 6) + chunk(b'IDAT', zlib.compress(b'\0' + rgb + b'\0')) + END
    batch = [png, rgba]
    reply = b'2\n' + ok(29, 28, 3, rgb * 812) + ok(1, 1, 4, rgb + b'\0')
    limits = [2, sum(map(len, batch)), 29 * 28 * 3 + 4, (56 * 28 + 28 * 28) * 12]
    send(batch, reply, limits)
    for i in range(4):
        short = limits.copy()
        short[i] -= 1
        send(batch, b'limit\n', short)
        send(batch, reply, limits)
    invalid = [
        b'', png[1:], png[:-12], png[:-1], png + b'x', head + END,
        head + body[:-1] + bytes([body[-1] ^ 1]) + END,
        head + body + chunk(b'IEND', b'x'), head + body + END + END,
        head + head[8:] + body + END, head + b'\xff' * 4 + body,
        head + chunk(b'XBAD') + body + END, head + chunk(b'acTL') + body + END,
        head + chunk(b'tRNS', bytes(5)) + body + END,
        head + body + chunk(b'tRNS', bytes(6)) + END,
        head + chunk(b'IDAT', stream[:1]) + chunk(b'tEXt', b'a\0b') +
        chunk(b'IDAT', stream[1:]) + END,
    ]
    for wrong in [header(0, 1), header(1, 0), header(2**31, 1), header(29, 28, 3),
                  header(29, 28, depth=16), header(29, 28, interlace=1)]:
        invalid.append(wrong + body + END)
    for compressed in [b'', stream[:-4], stream[:-1], stream[:-1] + bytes([stream[-1] ^ 1]),
                       stream + b'x', stream + stream, zlib.compress(rows[:-1]),
                       zlib.compress(rows + b'x'), zlib.compress(rows + rows[:88]),
                       zlib.compress(b'\x05' + rows[1:]), zlib.compress(bytes(2**20))]:
        invalid.append(head + chunk(b'IDAT', compressed) + END)
    invalid.append(head + body + chunk(b'IDAT', stream) + END)
    for bad in invalid:
        send([png, bad], b'invalid\n')
        send(batch, reply, limits)
    send([], b'invalid\n')
    # Invalid deflate in file 1 must not be reached before file 2's budget check.
    huge = header(2**31 - 1, 2**31 - 1, 6) + body + END
    send([head + chunk(b'IDAT', b'!') + END, huge], b'limit\n')
    send(batch, reply, limits)
    output = BytesIO(subprocess.check_output([exe], input=b''.join(requests)))
    for index, want in enumerate(expected):
        got = output.read(len(want))
        assert got == want, (index, got[:32], want[:32])
    assert output.read() == b''
    print(f'PASS PNG batches={len(requests)} bad_second={len(invalid)} exact_limits=4 fragmented=50')


if __name__ == '__main__':
    run(sys.argv[1])
