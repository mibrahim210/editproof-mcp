"""Derive approximate product masks for the real photos by thresholding (no ML model, no src/ import).

These masks are *declared inputs* to the verifier (like an agent-supplied mask); they are not ground
truth for segmentation quality.  Output: fixtures/<name>_mask.png (grayscale, 255 = product).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def load(name):
    p = next(FIX.glob(f"{name}.*"))
    return np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB")).astype(np.float32)


def clean(m, min_hole=300, min_obj=150):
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


def bg_distance(a):
    h, w, _ = a.shape
    border = np.concatenate([a[:8].reshape(-1, 3), a[-8:].reshape(-1, 3), a[:, :8].reshape(-1, 3), a[:, -8:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    return np.sqrt(((a - bg) ** 2).sum(2)), bg


def main():
    out = {}
    a = load("bag1"); d, bg = bg_distance(a)
    out["bag1"] = clean(d > 45)
    a = load("bag3"); d, bg = bg_distance(a)
    out["bag3"] = clean(d > 60)
    a = load("bag2"); lum = a.mean(2)
    lum = ndi.gaussian_filter(lum, 0.7)
    out["bag2"] = clean(lum < 62, min_hole=120, min_obj=80)
    for k, m in out.items():
        Image.fromarray((m * 255).astype(np.uint8)).save(FIX / f"{k}_mask.png")
        print(k, m.shape, "product px:", int(m.sum()), f"({m.mean():.1%})")


if __name__ == "__main__":
    main()
