import json

import numpy as np

from qiroocr.validation.client import OneJevClient


def test_image_format_is_png_by_default_and_jpeg_is_opt_in(tmp_path):
    image = np.zeros((24, 48, 3), dtype=np.uint8)
    seen = []
    for enabled in (False, True):
        client = OneJevClient({"cache_dir": str(tmp_path / str(enabled)), "speed_jpeg": enabled,
                               "language_check": False})
        def fetch(request):
            seen.append(json.loads(request.data)["media"][0]["data"])
            return {"answers": {"has_text": {"noul": 1},
                                "reading": {"probabilities": {"c0": 1, "none": 0}},
                                "kind": {"probabilities": {"dialogue": 1, "sign": 0, "empty": 0}}}}
        client._fetch_retry = fetch
        assert client.inspect(image, ["abc"])["text"] == "abc"
    assert seen[0].startswith("data:image/png;base64,")
    assert seen[1].startswith("data:image/jpeg;base64,")
