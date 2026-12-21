"""Pack site/frames/ian/NNN.png into WebP sheets for the page's storm player. Reads no data/ and runs no model.

Each sheet holds COLS x ROWS frames in time order, left to right and top to bottom. The page loads the sheets in
order and only when the player is needed, instead of one PNG per hour. COLS, ROWS and SIZE are repeated in
site/player.js.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

FRAMES = Path(__file__).resolve().parent.parent / "site" / "frames"
COLS, ROWS, SIZE, QUALITY = 8, 5, 224, 82


def main():
    n = len(json.loads((FRAMES / "ian.json").read_text(encoding="utf-8"))["frames"])
    pngs = sorted((FRAMES / "ian").glob("*.png"))
    assert len(pngs) == n, f"{len(pngs)} PNGs, {n} frames in ian.json"
    per, total, worst = COLS * ROWS, 0, 0.0
    for s in range(0, n, per):
        sheet = Image.new("L", (COLS * SIZE, ROWS * SIZE))
        for i, png in enumerate(pngs[s:s + per]):
            sheet.paste(Image.open(png), (i % COLS * SIZE, i // COLS * SIZE))
        out = FRAMES / f"ian-{s // per}.webp"
        sheet.save(out, quality=QUALITY, method=6)
        back = np.asarray(Image.open(out).convert("L"), dtype=float)
        worst = max(worst, float(np.abs(back - np.asarray(sheet, dtype=float)).mean()))
        total += out.stat().st_size
    print(f"{n} frames in {(n + per - 1) // per} sheets, {total / 1024:.0f} KiB (PNGs: "
          f"{sum(p.stat().st_size for p in pngs) / 1024:.0f} KiB); largest mean error {worst:.2f} of 255 gray levels")


if __name__ == "__main__":
    main()
