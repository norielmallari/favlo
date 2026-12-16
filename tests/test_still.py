"""Shared still decoder. No device."""

from __future__ import annotations

import io

import numpy as np

from favlo.png import Writer
from favlo.still import as_rgb, decode_still


def _encoded(writer: Writer, rows: list[list[int]]) -> bytes:
    buf = io.BytesIO()
    writer.write(buf, rows)
    return buf.getvalue()


def test_png_color_types_decode_to_rgb_or_rgba() -> None:
    cases = [
        (
            Writer(2, 2, greyscale=False),
            [[10, 20, 30, 40, 50, 60], [70, 80, 90, 100, 110, 120]],
            (2, 2, 3),
            [10, 20, 30],
        ),
        (
            Writer(2, 2, greyscale=False, alpha=True),
            [[10, 20, 30, 128, 40, 50, 60, 200], [1, 2, 3, 4, 5, 6, 7, 8]],
            (2, 2, 4),
            [10, 20, 30, 128],
        ),
        (Writer(2, 2, greyscale=True), [[40, 50], [60, 70]], (2, 2, 3), [40, 40, 40]),
        (
            Writer(2, 2, greyscale=True, alpha=True),
            [[40, 10, 50, 20], [60, 30, 70, 40]],
            (2, 2, 4),
            [40, 40, 40, 10],
        ),
        (Writer(2, 2, greyscale=True, bitdepth=1), [[0, 1], [1, 0]], (2, 2, 3), [0, 0, 0]),
        (
            Writer(2, 2, greyscale=False, bitdepth=16),
            [[0, 0, 65535, 65535, 0, 0], [0, 65535, 0, 0, 0, 65535]],
            (2, 2, 3),
            [0, 0, 255],
        ),
        (
            Writer(2, 2, greyscale=False, palette=[(10, 20, 30), (40, 50, 60)]),
            [[0, 1], [1, 0]],
            (2, 2, 3),
            [10, 20, 30],
        ),
        (
            Writer(2, 2, greyscale=False, interlace=True),
            [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]],
            (2, 2, 3),
            [1, 2, 3],
        ),
    ]
    for writer, rows, shape, pixel in cases:
        image = decode_still(_encoded(writer, rows))
        assert image.shape == shape
        assert image.dtype == np.uint8
        assert image[0, 0].tolist() == pixel
        assert as_rgb(image).shape == (2, 2, 3)