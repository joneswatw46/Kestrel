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
