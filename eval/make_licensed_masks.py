"""Approximate product masks for the licensed stock photos (colour-distance / darkness thresholding, no ML).

Masks are declared inputs to the verifier, not a segmentation benchmark.
Writes fixtures/licensed/<name>_mask.png (255 = product) and an overlay preview to a path given by argv[1].
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage as ndi

D = Path(__file__).resolve().parents[1] / "fixtures" / "licensed"


def load(name):
    return np.asarray(ImageOps.exif_transpose(Image.open(D / f"{name}.jpg")).convert("RGB")).astype(np.float32)


def border_dist(a, k=10):
    b = np.concatenate([a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3), a[:, :k].reshape(-1, 3), a[:, -k:].reshape(-1, 3)])
    return np.sqrt(((a - np.median(b, 0)) ** 2).sum(2))


def tidy(m, hole=4000, obj=200, keep_largest=False):
    lab, n = ndi.label(~m)
    for i, s in enumerate(ndi.sum(~m, lab, range(1, n + 1)), 1):
        if s < hole:
            m[lab == i] = True
    lab, n = ndi.label(m, structure=np.ones((3, 3)))
    sizes = ndi.sum(m, lab, range(1, n + 1))
    for i, s in enumerate(sizes, 1):
        if s < obj or (keep_largest and s < 0.2 * sizes.max()):
            m[lab == i] = False
    return m


def main():
    out = {}
    a = load("bag1"); lum = ndi.gaussian_filter(a.mean(2), 0.8); gb = ndi.gaussian_filter(a[..., 1] - a[..., 2], 0.8); out["bag1"] = tidy((gb < 42) | (lum < 60), hole=3000)
    a = load("bag2"); s_ = ndi.gaussian_filter(a[..., 0] - a[..., 2], 0.8); lum = ndi.gaussian_filter(a.mean(2), 0.8)
    out["bag2"] = tidy((s_ > 30) | (lum < 85), hole=3000)
    a = load("bag3"); rb = ndi.gaussian_filter(a[..., 0] - a[..., 2], 1.0); lum = ndi.gaussian_filter(a.mean(2), 1.0)
    out["bag3"] = tidy(((rb < 16) & (lum < 170)) | (lum < 80), hole=500, obj=400, keep_largest=False)
    a = load("bag4"); out["bag4"] = tidy(ndi.gaussian_filter(border_dist(a), 0.8) > 60, hole=20000)
    ov = []
    for k, m in out.items():
        Image.fromarray((m * 255).astype(np.uint8)).save(D / f"{k}_mask.png")
        print(k, m.shape, f"{m.mean():.1%}")
        im = load(k); im[m] = im[m] * 0.45 + np.array([255, 0, 255]) * 0.55
        j = Image.fromarray(im.astype(np.uint8)); ov.append(j.resize((int(j.width * 520 / j.height), 520)))
    if len(sys.argv) > 1:
        c = Image.new("RGB", (sum(i.width for i in ov), 520)); x = 0
        for i in ov:
            c.paste(i, (x, 0)); x += i.width
        c.save(sys.argv[1])


if __name__ == "__main__":
    main()
