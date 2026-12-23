#!/usr/bin/env python3
"""Build a side-by-side montage (input | GPU edge map) as visual proof of execution.

Usage: python3 scripts/make_montage.py --input data/input --output data/output \
           --out proof/montage.jpg [--count 8]
"""
import argparse
import pathlib

from PIL import Image, ImageDraw

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".pgm", ".ppm", ".tga"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/input")
    ap.add_argument("--output", default="data/output")
    ap.add_argument("--out", default="proof/montage.jpg")
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--thumb", type=int, default=320, help="thumbnail width in px")
    args = ap.parse_args()

    inputs = sorted(p for p in pathlib.Path(args.input).iterdir() if p.suffix.lower() in EXTS)
    pairs = []
    for p in inputs:
        e = pathlib.Path(args.output) / f"{p.stem}_edges.png"
        if e.exists():
            pairs.append((p, e))
    if not pairs:
        raise SystemExit("No processed images found - run the GPU program first.")

    # spread the selection evenly over the whole dataset
    step = max(1, len(pairs) // args.count)
    pairs = pairs[::step][: args.count]

    tw = args.thumb
    rows = []
    for src, edge in pairs:
        a = Image.open(src).convert("RGB")
        b = Image.open(edge).convert("RGB")
        th = round(a.height * tw / a.width)
        rows.append((src.name, a.resize((tw, th)), b.resize((tw, th))))

    label_h, pad = 18, 6
    width = 2 * tw + 3 * pad
    height = sum(r[1].height + label_h + pad for r in rows) + pad
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    y = pad
    for name, a, b in rows:
        draw.text((pad, y + 2), f"{name}  (input  |  GPU Sobel edges)", fill="black")
        y += label_h
        canvas.paste(a, (pad, y))
        canvas.paste(b, (2 * pad + tw, y))
        y += a.height + pad

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=90)
    print(f"Montage with {len(rows)} image pairs written to {out}")


if __name__ == "__main__":
    main()
