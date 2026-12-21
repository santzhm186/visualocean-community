"""Generate synthetic inputs for train and feed smoke tests.

SPDX-License-Identifier: LicenseRef-NoClaude-Apache-1.0
All pixel values are computed from constants and geometry below. No input
images, fonts, downloaded materials, or user data are read.
"""

from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw


def generate(root: Path) -> None:
    for i in range(10):
        folder = root / ("train" if i < 8 else "feed")
        folder.mkdir(exist_ok=True, parents=True)
        x = np.linspace(0, 1, 384)[None, :, None]
        y = np.linspace(0, 1, 288)[:, None, None]
        phase = i * np.pi / 5
        colors = np.array([0, 2, 4]) + phase
        data = np.cos(colors + 1.7 * y + 0.3 * x) * 70 + 135
        im = Image.fromarray(data.astype(np.uint8))
        d = ImageDraw.Draw(im)
        horizon = 180 + i % 3 * 12
        d.rectangle((0, horizon, 384, 288), tuple(int(c) for c in 73 + 32 * np.cos(colors)))
        sx = 90 + i * 23
        d.ellipse((sx - 31, 30, sx + 31, 92), fill=(255, 239, 166))
        for j in range(3):
            left = 14 + j * 121
            top = horizon - 46 - (i * 19 + j * 63) % 84
            base = horizon + 17 + j * 15
            fill = tuple(int(c) for c in 154 + 76 * np.cos(colors + j))
            d.rectangle((left, top, left + 98, base), fill)
            d.polygon([(left, top), (left + 49, top - 33), (left + 98, top)], fill=(52, 41, 61))
            d.rectangle((left + 30, base - 32, left + 54, base), fill=(33, 34, 52))
            for dx in (16, 64):
                d.rectangle((left + dx, top + 6, left + dx + 18, top + 24), fill=(253, 219, 135))
        im.save(folder / f"scene-{i:02}.png")


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
