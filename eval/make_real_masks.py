"""Derive approximate product masks for your own photos by thresholding (no ML model, no src/ import).

These masks are *declared inputs* to the verifier (like an agent-supplied mask); they are not ground
truth for segmentation quality. Two simple modes:

  distance  product = pixels whose colour differs from the median border colour by more than --threshold
            (plain or studio backgrounds)
  dark      product = pixels whose blurred luminance is below --threshold (dark product, light background)

Usage:
    uv run python eval/make_real_masks.py PHOTO [PHOTO ...] [--mode distance|dark] [--threshold N]
                                          [--min-hole PX] [--min-obj PX] [--out-dir DIR]

Writes <out-dir>/<photo-stem>_mask.png (grayscale, 255 = product); without --out-dir the mask is written
next to its photo. Review every mask by eye before using it; thresholds are per photo.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

DEFAULT_THRESHOLD = {"distance": 45.0, "dark": 62.0}


def load(path: Path) -> np.ndarray:
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB")).astype(np.float32)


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


def make_mask(a: np.ndarray, mode: str, threshold: float, min_hole: int, min_obj: int) -> np.ndarray:
    if mode == "distance":
        d, _ = bg_distance(a)
        return clean(d > threshold, min_hole, min_obj)
    lum = ndi.gaussian_filter(a.mean(2), 0.7)
    return clean(lum < threshold, min_hole, min_obj)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path, help="photo files to mask")
    ap.add_argument("--mode", choices=("distance", "dark"), default="distance")
    ap.add_argument("--threshold", type=float, default=None, help="default: 45 (distance) or 62 (dark)")
    ap.add_argument("--min-hole", type=int, default=300)
    ap.add_argument("--min-obj", type=int, default=150)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    threshold = args.threshold if args.threshold is not None else DEFAULT_THRESHOLD[args.mode]

    for photo in args.photos:
        m = make_mask(load(photo), args.mode, threshold, args.min_hole, args.min_obj)
        out_dir = args.out_dir or photo.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / f"{photo.stem}_mask.png"
        Image.fromarray((m * 255).astype(np.uint8)).save(dest)
        print(dest, m.shape, "product px:", int(m.sum()), f"({m.mean():.1%})")


if __name__ == "__main__":
    main()
