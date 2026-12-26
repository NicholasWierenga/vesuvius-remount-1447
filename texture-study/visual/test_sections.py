"""Prove every rendered strip equals the selected 33×65 values after byte display.

Run locally with python test_sections.py. No CT files, model, external data or annotations.
"""

import io

import numpy as np
import sections
from PIL import Image


def fake(records=None):
    data = np.arange(6 * 33 * 65, dtype=np.uint16).reshape(6, 33, 65) % 256
    return dict(
        source=data.astype("f4"),
        average=((data + 43) % 256).astype("f4"),
        phase=((data + 86) % 256).astype("f4"),
        ids=np.arange(6, dtype=np.int64) * 20 + 2,
        mesh_ids=np.array(
            [f"2026011902030{i}-auto_grown_20260606123456" for i in range(6)]
        ),
        **(records or {}),
    )


def buffer(params):
    buf = io.BytesIO()
    np.savez(buf, **params)
    buf.seek(0)
    return buf


def test_bytes():
    a = fake()
    images, names, ids = sections.load(buffer(a))
    assert names == list(a["mesh_ids"]) and np.array_equal(ids, a["ids"])
    with sections.mpl.rc_context({"image.composite_image": False}):
        fig = sections.draw(images, names, ids, demo=True)
        stream = io.BytesIO()
        fig.canvas.print_png(stream)
        stream.seek(0)
        with Image.open(stream) as out:
            rgb = np.asarray(out)
        assert rgb.shape == (sections.HEIGHT, sections.WIDTH, 4), rgb.shape
        blocks = 0
        for k in range(6):
            for i, image in enumerate(images):
                x, y = sections.rect(k, i)
                raw = rgb[y : y + sections.H, x : x + sections.W, :3]
                expected = image[k].astype(np.uint8)[:, :, None]
                tiled = raw.reshape(33, 8, 65, 8, 3).transpose(0, 2, 1, 3, 4)
                assert np.all(tiled == expected[:, :, None, None, :]), (k, i)
                blocks += 1
        assert blocks == 18
        fig.clear()


def test_bad_inputs():
    for key, value in [
        ("phase", np.zeros((6, 65, 33), "f4")),
        ("source", np.full((6, 33, 65), np.nan, "f4")),
        ("average", np.full((6, 33, 65), 256.0, "f4")),
        ("average", np.full((6, 33, 65), 0.0, "f8")),
        ("mesh_ids", np.array(["a"] * 6)),
        ("ids", np.arange(7)),
        ("unexpected", np.array([1])),
    ]:
        updated = fake()
        updated[key] = value
        try:
            sections.load(buffer(updated))
        except ValueError:
            pass
        else:
            raise AssertionError(key)


if __name__ == "__main__":
    test_bytes()
    test_bad_inputs()
    print(
        "PASS: all 18 strips exact after 8x8 integer enlargement; 7 bad schemas rejected"
    )
