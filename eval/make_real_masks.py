"""Derive approximate product masks for your own photos by thresholding (no ML model, no src/ import).

These masks are *declared inputs* to the verifier (like an agent-supplied mask); they are not ground
truth for segmentation quality. Three simple modes:

  distance  product = pixels whose colour differs from the median border colour by more than --threshold
            (plain or studio backgrounds)
  dark      product = pixels whose blurred luminance is below --threshold (dark product, light background)
  chroma    product = pixels whose colour saturation (max-min of R,G,B) exceeds --threshold, plus pixels whose
            blurred luminance is below --dark-below if given (coloured product on a neutral background)

Optional clean-up, applied in this order: --close R, --fill-holes, --open R, --keep-largest.

Usage:
    uv run python eval/make_real_masks.py PHOTO [PHOTO ...] [--mode distance|dark|chroma] [--threshold N]
                                          [--min-hole PX] [--min-obj PX] [--max-side PX]
                                          [--dark-below L] [--close R] [--open R] [--fill-holes]
                                          [--keep-largest]
                                          [--out-dir DIR] [--overlay-dir DIR]

--max-side downscales the photo (LANCZOS, long side = PX, never upscaled) before masking, so the mask
matches a working-resolution copy of a large photo; use the same value as the fixture generator.
--overlay-dir writes <stem>_overlay.png (mask outline in red) for a visual check.

Writes <out-dir>/<photo-stem>_mask.png (grayscale, 255 = product); without --out-dir the mask is written
next to its photo. Review every mask by eye before using it; thresholds are per photo.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

DEFAULT_THRESHOLD = {"distance": 45.0, "dark": 62.0, "chroma": 40.0}


def load(path: Path, max_side: int = 0) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = im.size
    if max_side and max(w, h) > max_side:
        k = max_side / max(w, h)
        im = im.resize((round(w * k), round(h * k)), Image.LANCZOS)
    return np.asarray(im).astype(np.float32)


def overlay(a: np.ndarray, m: np.ndarray) -> Image.Image:
    edge = m & ~ndi.binary_erosion(m, iterations=2)
    out = a.copy()
    out[edge] = (255, 0, 0)
    return Image.fromarray(out.astype(np.uint8))


def clean(m: np.ndarray, min_hole: int = 300, min_obj: int = 150) -> np.ndarray:
    """Fill background holes smaller than min_hole and drop product specks smaller than min_obj."""
    lab, n = ndi.label(~m)
    sizes = ndi.sum(~m, lab, range(1, n + 1))
    for i, s in enumerate(sizes, 1):
        if s < min_hole:
            m[lab == i] = True
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    sizes = ndi.sum(m, lab, range(1, n + 1))
    for i, s in enumerate(sizes, 1):
        if s < min_obj:
            m[lab == i] = False
    return m


def bg_distance(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    border = np.concatenate(
        [a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)]
    )
    bg = np.median(border, axis=0)
    return np.sqrt(((a - bg) ** 2).sum(2)), bg


def disk(r: int) -> np.ndarray:
    y, x = np.ogrid[-r : r + 1, -r : r + 1]
    return x * x + y * y <= r * r


def make_mask(
    a: np.ndarray,
    mode: str,
    threshold: float,
    min_hole: int,
    min_obj: int,
    *,
    dark_below: float | None = None,
    close: int = 0,
    open_: int = 0,
    fill_holes: bool = False,
    keep_largest: bool = False,
) -> np.ndarray:
    if mode == "distance":
        d, _ = bg_distance(a)
        m = d > threshold
    elif mode == "dark":
        m = ndi.gaussian_filter(a.mean(2), 0.7) < threshold
    else:
        m = (a.max(2) - a.min(2)) > threshold
        if dark_below is not None:
            m |= ndi.gaussian_filter(a.mean(2), 0.7) < dark_below
    m = clean(m, min_hole, min_obj)
    if close:
        m = ndi.binary_closing(np.pad(m, close), structure=disk(close))[close:-close, close:-close]
    if fill_holes:
        m = ndi.binary_fill_holes(m)
    if open_:
        m = ndi.binary_opening(m, structure=disk(open_))
    if keep_largest:
        lab, n = ndi.label(m, structure=np.ones((3, 3)))
        if n > 1:
            sizes = ndi.sum(m, lab, range(1, n + 1))
            m = lab == (1 + int(np.argmax(sizes)))
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path, help="photo files to mask")
    ap.add_argument("--mode", choices=("distance", "dark", "chroma"), default="distance")
    ap.add_argument("--threshold", type=float, default=None, help="default: 45 (distance), 62 (dark) or 40 (chroma)")
    ap.add_argument("--min-hole", type=int, default=300)
    ap.add_argument("--min-obj", type=int, default=150)
    ap.add_argument("--dark-below", type=float, default=None, help="chroma mode: also include luminance below this")
    ap.add_argument("--close", type=int, default=0, help="morphological closing radius (px)")
    ap.add_argument("--open", type=int, default=0, dest="open_", help="morphological opening radius (px)")
    ap.add_argument("--fill-holes", action="store_true", help="fill all enclosed holes")
    ap.add_argument("--keep-largest", action="store_true", help="keep only the largest connected component")
    ap.add_argument("--max-side", type=int, default=0, help="downscale so the long side is at most this (0 = off)")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--overlay-dir", type=Path, default=None)
    args = ap.parse_args()
    threshold = args.threshold if args.threshold is not None else DEFAULT_THRESHOLD[args.mode]

    for photo in args.photos:
        a = load(photo, args.max_side)
        m = make_mask(
            a, args.mode, threshold, args.min_hole, args.min_obj,
            dark_below=args.dark_below, close=args.close, open_=args.open_,
            fill_holes=args.fill_holes, keep_largest=args.keep_largest,
        )
        if args.overlay_dir:
            args.overlay_dir.mkdir(parents=True, exist_ok=True)
            overlay(a, m).save(args.overlay_dir / f"{photo.stem}_overlay.png")
        out_dir = args.out_dir or photo.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / f"{photo.stem}_mask.png"
        Image.fromarray((m * 255).astype(np.uint8)).save(dest)
        print(dest, m.shape, "product px:", int(m.sum()), f"({m.mean():.1%})")


if __name__ == "__main__":
    main()
