def invalid_image_frames():
    return (
        (b'image 0 1\n', b'a'),
        (b'image 2048 1\n', b'a'),
        (b'image 01 1\n', b'a'),
        (b'image +1 1\n', b'a'),
        (b'image -1 1\n', b'a'),
        (b'image \xb2 1\n', b'a'),
        (b'image 1 0\n', b''),
        (b'image 1 1048577\n', b'a'),
        (b'image 1 01\n', b'a'),
        (b'image 1 +1\n', b'a'),
        (b'image 1 -1\n', b'a'),
        (b'image  1 1\n', b'a'),
        (b'image 1  1\n', b'a'),
        (b'image\t1\t1\n', b'a'),
        (b'image1 1\n', b'a'),
        (b'image 1 1 extra\n', b'a'),
        (b' image 1 1\n', b'a'),
        (b'image 1 1\r\n', b'a'),
        (b'image 1 1', b'a'),
        (b'image 1 \xb2\n', b'a'),
        (b'image\x001 1\n', b'a'),
        (b'image 1 5\n', b'abcd'),
    )


def image_request(stream, *, history=False):
    import json
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "aab"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
                    },
                },
            ],
        }
    ]
    if history:
        messages.append({"role": "assistant", "content": "red"})
        messages.append({"role": "user", "content": "再說一次"})
    payload = {
        "model": "Nano",
        "stream": stream,
        "max_tokens": 2,
        "messages": messages,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def paired_image_request(stream, *, reverse=False):
    import base64
    import json
    import struct
    import zlib

    obj = json.loads(image_request(stream).decode("utf-8"))
    content = obj["messages"][0]["content"]

    raw = b"\x00\x00\x00\xff"
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw)

    png = b"\x89PNG\r\n\x1a\n"
    for chunk_type, chunk_data in (
        (b"IHDR", ihdr),
        (b"IDAT", idat),
        (b"IEND", b""),
    ):
        png += (
            struct.pack(">I", len(chunk_data))
            + chunk_type
            + chunk_data
            + struct.pack(">I", zlib.crc32(chunk_type + chunk_data) & 0xFFFFFFFF)
        )

    url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    content.append({"type": "image_url", "image_url": {"url": url}})

    if reverse:
        content[1], content[2] = content[2], content[1]

    return json.dumps(obj, separators=(",", ":")).encode("utf-8")
