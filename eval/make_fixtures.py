"""Independent challenge-set generator for EditProof.

INDEPENDENCE: this file never imports the project package (no compose.py, no verify.py,
no config.py).  Zones, compositing and the spec "oracle" below are my own implementations
of the compositing formula and the declared thresholds.  Damaged candidates are made by direct NumPy/Pillow edits.

Usage
    uv run python eval/make_fixtures.py                 # synthetic sources only
    uv run python eval/make_fixtures.py --real fixtures # also real photos (see below)

Real photos: drop  fixtures/<name>.jpg + fixtures/<name>_mask.png  (or fixtures/<name>/photo.* + mask.png)
(grayscale; >=128 = product; binary or soft) and re-run.  The same damage recipes are
applied; recipes that need parts a photo does not have (detached handle, hairs, logo) are
skipped or fall back to generic versions.  Real fixtures are written under
eval/fixtures/real/ and labelled under the "real" key of the local-only eval/labels/real_local_expected.json.

Labels: expected verdicts come from the recipe's *intent*, and are cross-checked by an
oracle that applies the declared threshold rules to the fixture.  Recipes marked oracle_decides
are threshold-sensitive: their label is the oracle's verdict.  Labels are written to
eval/labels/expected.json and must be committed before any verifier run.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "fixtures"
LABELS = ROOT / "labels" / "expected.json"
# Local-only (gitignored) real-photo labels and manifest: never written to the tracked files.
REAL_LABELS = ROOT / "labels" / "real_local_expected.json"
REAL_MANIFEST = OUT / "real" / "MANIFEST.json"
W, H = 1200, 1500
SS = 3
CONN8 = True  # decision (user): thin regions are 8-connected; 4-connected is evaluated only as a sensitivity probe


# ----------------------------------------------------------------------------- spec math
def _struct():
    return np.ones((3, 3)) if CONN8 else None


def radii(h, w):
    s = min(h, w)
    # Decision (user, after M1 review): exact integer half-up, no floats.
    return max(2, (3 * s + 500) // 1000), max(3, (4 * s + 500) // 1000)


def zones(M):
    """A.2, my own implementation. Returns dict with C, D, opening, T, thin (list), rc, rb."""
    h, w = M.shape
    rc, rb = radii(h, w)
    p = rb + 1
    Mp = np.pad(M, p)
    Cp = ndi.distance_transform_edt(Mp) > rc
    Dp = ndi.distance_transform_edt(~Mp) <= rb
    if Cp.any():
        Op = ndi.distance_transform_edt(~Cp) <= rc
    else:
        Op = np.zeros_like(Cp)
    crop = (slice(p, p + h), slice(p, p + w))
    C, D, O = Cp[crop], Dp[crop], Op[crop]
    T = M & ~O
    lab, n = ndi.label(T, structure=_struct())
    thin_min = max(25, (2 * h * w + 50000) // 100000)  # half-up of 0.00002*H*W, integers only
    mlab, _ = ndi.label(M, structure=_struct())
    thin = []
    for i in range(1, n + 1):
        reg = lab == i
        if reg.sum() >= thin_min:
            comp_ids = np.unique(mlab[reg])
            attached = any(C[mlab == c].any() for c in comp_ids)
            thin.append({"mask": reg, "area": int(reg.sum()), "attached": bool(attached)})
    return {"C": C, "D": D, "O": O, "T": T, "thin": thin, "rc": rc, "rb": rb, "thin_min": thin_min}


def composite(src, alpha, bg):
    """6.2: out = floor((a*s + (255-a)*b + 127)/255), uint32 arithmetic."""
    a = alpha.astype(np.uint32)[..., None]
    s = src.astype(np.uint32)
    b = np.array(bg, dtype=np.uint32)[None, None, :]
    return ((a * s + (255 - a) * b + 127) // 255).astype(np.uint8)


def place(arr, canvas, offset, fill):
    """A.8: one integer mapping: source (x,y) -> (x+dx, y+dy)."""
    Wo, Ho = canvas
    dx, dy = offset
    h, w = arr.shape[:2]
    out = np.empty((Ho, Wo) + arr.shape[2:], arr.dtype)
    out[...] = np.array(fill, arr.dtype) if arr.ndim == 3 else fill
    x0, y0, x1, y1 = max(0, dx), max(0, dy), min(Wo, dx + w), min(Ho, dy + h)
    if x1 > x0 and y1 > y0:
        out[y0:y1, x0:x1] = arr[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return out


def alpha_binary(M):
    return (M * 255).astype(np.uint8)


def alpha_soft(M, rc, rb):
    p = rb + 1
    Mp = np.pad(M, p)
    sd = np.where(Mp, ndi.distance_transform_edt(Mp), -ndi.distance_transform_edt(~Mp))
    a = np.clip(np.rint(255.0 * (sd + rb) / (rc + rb)), 0, 255).astype(np.uint8)
    return a[p:-p, p:-p]


def oracle(src, mask_soft, alpha_decl, cand, canvas, offset, bg):
    """Apply the compositing formula and declared thresholds to a fixture. Returns (verdict, reason, measures)."""
    M = mask_soft >= 128
    if not M.any():
        return "Reject", "empty_mask", {}
    Z = zones(M)
    C, D = Z["C"], Z["D"]
    if not C.any():
        return "Reject", "empty_core", {}
    Wo, Ho = canvas
    dx, dy = offset
    ys, xs = np.nonzero(D)
    if xs.min() + dx < 0 or ys.min() + dy < 0 or xs.max() + dx >= Wo or ys.max() + dy >= Ho:
        return "Reject", "D_not_inside_canvas", {}
    if cand.shape[:2] != (Ho, Wo):
        return "Reject", "canvas_size_mismatch", {}
    a = alpha_decl if alpha_decl is not None else alpha_binary(M)
    if (a[C] != 255).any() or (a[~D] != 0).any():
        return "Reject", "alpha_contract_violation", {}
    exp = place(composite(src, a, bg), canvas, offset, bg)
    diff = (exp != cand).any(axis=2)
    Co = place(C, canvas, offset, False)
    Do = place(D, canvas, offset, False)
    found = []  # (level, reason)
    meas = {"rc": Z["rc"], "rb": Z["rb"], "thin_regions": [t["area"] for t in Z["thin"]]}
    if diff[Co].any():
        found.append(("Reject", "core_pixel_mismatch"))
    if diff[Do & ~Co].any():
        found.append(("Reject", "band_recompute_mismatch"))
    if diff[~Do].any():
        found.append(("Reject", "background_mismatch"))
    mlab, mn = ndi.label(M, structure=_struct())
    comps = [mlab == i for i in range(1, mn + 1)]
    regions = [(t["mask"], True) for t in Z["thin"]] + [(c, False) for c in comps]
    zero_hit = False
    low_thin = []
    for reg, is_thin in regions:
        n = reg.sum()
        if (a[reg] == 0).sum() > 0.25 * n:
            zero_hit = True
        if is_thin:
            low_thin.append(float((a[reg] < 128).sum() / n))
    if zero_hit:
        found.append(("Reject", "zero_alpha_removal"))
    meas["thin_low_alpha_fractions"] = [round(x, 4) for x in low_thin]
    if any(f > 0.10 for f in low_thin):
        found.append(("Review", "thin_region_low_alpha"))
    lowM = float((a[M] < 128).sum() / M.sum())
    meas["low_alpha_fraction_M"] = round(lowM, 4)
    if lowM > 0.02:
        found.append(("Review", "low_alpha_fraction_M"))
    band_ratio = float((D & ~C).sum() / M.sum())
    core_ratio = float(C.sum() / M.sum())
    meas["core_ratio"], meas["band_ratio"] = round(core_ratio, 4), round(band_ratio, 4)
    if core_ratio < 0.5:
        found.append(("Review", "tiny_core"))
    if band_ratio > 0.5:
        found.append(("Review", "oversized_band"))
    unc = float((((mask_soft >= 64) & (mask_soft <= 192)) & D).sum() / D.sum())
    meas["uncertain_fraction"] = round(unc, 4)
    if unc > 0.15:
        found.append(("Review", "ambiguous_boundary"))
    for lvl in ("Reject", "Review"):
        for l, r in found:
            if l == lvl:
                return lvl, r, meas
    return "Pass", "none", meas


# ----------------------------------------------------------------------------- synthetic art
def _layer():
    return Image.new("L", (W * SS, H * SS), 0)


def _cov(img):
    return np.asarray(img.resize((W, H), Image.BOX), dtype=np.float32) / 255.0


def _stroke(d, pts, width):
    P = [(x * SS, y * SS) for x, y in pts]
    d.line(P, fill=255, width=int(width * SS), joint="curve")
    r = width * SS / 2
    for x, y in (P[0], P[-1]):
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)


def _bez(p0, p1, p2, n=240):
    t = np.linspace(0, 1, n)[:, None]
    p0, p1, p2 = map(np.array, (p0, p1, p2))
    return [tuple(q) for q in ((1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2)]


def _texture(base, amp, freq, shape="weave"):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if shape == "weave":
        t = np.sin(xx * freq) * np.sin(yy * freq)
    else:
        t = np.sin((xx + yy) * freq)
    return np.clip(np.array(base, np.float32)[None, None, :] + amp * t[..., None], 0, 255)


def _background(base_top, base_bot, shadow_box):
    g = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    bg = np.array(base_top, np.float32) * (1 - g) + np.array(base_bot, np.float32) * g
    bg = np.broadcast_to(bg, (H, W, 3)).copy()
    sh = Image.new("L", (W, H), 0)
    ImageDraw.Draw(sh).ellipse(shadow_box, fill=255)
    sh = np.asarray(sh.filter(ImageFilter.GaussianBlur(25)), np.float32)[..., None] / 255.0
    return bg * (1 - 0.30 * sh)


def _assemble(bg, parts, extra=None):
    """parts: list of (cov float HxW, color HxWx3). Returns uint8 src, total coverage."""
    rgb = np.zeros((H, W, 3), np.float32)
    tot = np.zeros((H, W), np.float32)
    for c, col in parts:
        c3 = c[..., None]
        rgb = rgb * (1 - c3) + col * c3
        tot = 1 - (1 - tot) * (1 - c)
    if extra is not None:
        rgb = extra(rgb)
    src = bg * (1 - tot[..., None]) + rgb * tot[..., None]
    return np.clip(np.rint(src), 0, 255).astype(np.uint8), tot


def _logo(src, cx, cy, r, rng):
    """Paint a logo (ring + blocks) in the body. Returns bool mask of logo pixels."""
    im = Image.fromarray(src)
    d = ImageDraw.Draw(im)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(30, 30, 34))
    d.ellipse([cx - r + 10, cy - r + 10, cx + r - 10, cy + r - 10], fill=(232, 196, 92))
    for k in range(5):
        bx = cx - r + 28 + k * (2 * r - 56) // 5
        d.rectangle([bx, cy - 14 - 6 * (k % 3), bx + 18, cy + 14 + 6 * (k % 2)], fill=(30, 30, 34))
    m = Image.new("L", (W, H), 0)
    ImageDraw.Draw(m).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    return np.asarray(im).copy(), np.asarray(m) > 0


def make_bag_a():
    rng = np.random.default_rng(11)
    body, strap, handle = _layer(), _layer(), _layer()
    ImageDraw.Draw(body).rounded_rectangle([330 * SS, 760 * SS, 870 * SS, 1300 * SS], radius=60 * SS, fill=255)
    _stroke(ImageDraw.Draw(strap), _bez((400, 790), (600, -60), (800, 790)), 7)  # attached arch strap
    _stroke(ImageDraw.Draw(handle), _bez((950, 1000), (1130, 1140), (950, 1290)), 7)  # detached loop
    cb, cs, ch = _cov(body), _cov(strap), _cov(handle)
    bg = _background((206, 208, 212), (176, 178, 184), (250, 1250, 950, 1340))
    parts = [(cb, _texture((150, 96, 60), 14, 0.55)), (cs, _texture((92, 58, 36), 8, 0.9, "diag")),
             (ch, _texture((92, 58, 36), 8, 0.9, "diag"))]
    src, tot = _assemble(bg, parts)
    src, logo = _logo(src, 600, 1030, 95, rng)
    return dict(name="syn_bag_a", src=src, tot=tot, logo=logo, note="body + attached arch strap + detached handle + logo")


def make_bag_b():
    rng = np.random.default_rng(12)
    body, h1, h2 = _layer(), _layer(), _layer()
    ImageDraw.Draw(body).polygon([(390 * SS, 800 * SS), (810 * SS, 800 * SS), (870 * SS, 1350 * SS), (330 * SS, 1350 * SS)], fill=255)
    _stroke(ImageDraw.Draw(h1), _bez((450, 810), (440, 380), (560, 810)), 7)
    _stroke(ImageDraw.Draw(h2), _bez((650, 810), (760, 380), (750, 810)), 7)
    cb, c1, c2 = _cov(body), _cov(h1), _cov(h2)
    bg = _background((222, 218, 208), (196, 190, 178), (260, 1300, 940, 1400))
    parts = [(cb, _texture((88, 110, 70), 12, 0.45)), (c1, _texture((60, 74, 48), 6, 0.9, "diag")),
             (c2, _texture((60, 74, 48), 6, 0.9, "diag"))]
    src, tot = _assemble(bg, parts)
    src, logo = _logo(src, 600, 1080, 85, rng)
    return dict(name="syn_bag_b", src=src, tot=tot, logo=logo, note="tapered tote + two attached handle loops + logo")


def make_bottle():
    rng = np.random.default_rng(13)
    body, neck = _layer(), _layer()
    ImageDraw.Draw(body).rounded_rectangle([420 * SS, 650 * SS, 780 * SS, 1350 * SS], radius=90 * SS, fill=255)
    ImageDraw.Draw(neck).rounded_rectangle([535 * SS, 330 * SS, 665 * SS, 700 * SS], radius=40 * SS, fill=255)
    cb, cn = _cov(body), _cov(neck)
    bg = _background((214, 216, 214), (184, 188, 186), (330, 1300, 870, 1400))
    parts = [(cb, _texture((40, 98, 150), 10, 0.35)), (cn, _texture((200, 200, 205), 6, 0.35))]
    src, tot = _assemble(bg, parts)
    src, logo = _logo(src, 600, 1000, 120, rng)
    return dict(name="syn_bottle", src=src, tot=tot, logo=logo, note="bottle: no thin structures")


def make_fuzzy():
    rng = np.random.default_rng(14)
    blob, hairs, halo = _layer(), _layer(), _layer()
    ImageDraw.Draw(blob).ellipse([360 * SS, 560 * SS, 840 * SS, 1260 * SS], fill=255)
    ImageDraw.Draw(halo).ellipse([356 * SS, 556 * SS, 844 * SS, 1264 * SS], fill=255)
    dh = ImageDraw.Draw(hairs)
    cx, cy, rx, ry = 600.0, 910.0, 240.0, 350.0
    for _ in range(220):
        th = rng.uniform(0, 2 * np.pi)
        L = rng.uniform(14, 22)
        x0, y0 = cx + (rx - 3) * np.cos(th), cy + (ry - 3) * np.sin(th)
        x1, y1 = cx + (rx - 3 + L) * np.cos(th), cy + (ry - 3 + L * 1.0) * np.sin(th)
        _stroke(dh, [(x0, y0), (x1, y1)], 2.2)
    cbl, chr_, chl = _cov(blob), _cov(hairs), _cov(halo)
    # tight mask excludes the halo ring; the halo is a light fringe baked into the source photo
    bg = _background((200, 205, 215), (170, 176, 190), (330, 1180, 870, 1300))
    parts = [(chl, np.full((H, W, 3), (244, 240, 232), np.float32)),
             (cbl, _texture((176, 128, 88), 16, 0.3)), (chr_, _texture((150, 104, 70), 6, 0.9, "diag"))]
    src, tot = _assemble(bg, parts)
    tight = np.maximum(cbl, chr_)
    hair_px = (chr_ >= 0.5) & ~(cbl >= 0.5)
    return dict(name="syn_fuzzy", src=src, tot=tight, logo=None, hairs=hair_px,
                note="plush blob + 220 fine hairs + baked light halo (halo excluded from declared mask)")


def make_cord():
    rng = np.random.default_rng(15)
    body, cord = _layer(), _layer()
    ImageDraw.Draw(body).rounded_rectangle([330 * SS, 760 * SS, 870 * SS, 1300 * SS], radius=60 * SS, fill=255)
    _stroke(ImageDraw.Draw(cord), [(420, 830), (120, 300)], 1.2)  # diagonal 1.2px cord attached to the body
    cb, cc = _cov(body), _cov(cord)
    bg = _background((210, 206, 214), (180, 176, 188), (250, 1250, 950, 1340))
    parts = [(cb, _texture((70, 96, 140), 12, 0.5)), (cc, np.full((H, W, 3), (20, 20, 24), np.float32))]
    src, tot = _assemble(bg, parts)
    src, logo = _logo(src, 600, 1030, 95, rng)
    return dict(name="syn_cord", src=src, tot=tot, logo=logo,
                note="body + 1.2px diagonal cord attached to the body: 8-connected only; 4-connectivity fragments it")


SYNTH = [make_bag_a, make_bag_b, make_bottle, make_fuzzy, make_cord]


# ----------------------------------------------------------------------------- recipes
class Ctx:
    def __init__(self, name, origin, src, mask_soft, logo=None, hairs=None):
        self.name, self.origin, self.src = name, origin, src
        self.mask_soft = mask_soft
        self.M = mask_soft >= 128
        self.logo, self.hairs = logo, hairs
        self.H, self.W = src.shape[:2]
        self.Z = zones(self.M)
        self.rc, self.rb = self.Z["rc"], self.Z["rb"]
        self.ident = ((self.W, self.H), (0, 0))

    def soft_alpha(self, M=None):
        return alpha_soft(self.M if M is None else M, self.rc, self.rb)

    def honest(self, bg, canvas, offset, alpha):
        return place(composite(self.src, alpha, bg), canvas, offset, bg)

    def dbox(self):
        ys, xs = np.nonzero(self.Z["D"])
        return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1

    def crop(self, x0, y0, x1, y1):
        return (x1 - x0, y1 - y0), (-x0, -y0)

    def core_patch(self):
        """A patch fully inside C: logo if present else disk at the deepest core point."""
        C = self.Z["C"]
        if self.logo is not None and (self.logo & C).sum() > 500:
            return self.logo & C
        e = ndi.distance_transform_edt(C)
        y, x = np.unravel_index(np.argmax(e), e.shape)
        r = min(45, int(e.max()) - 2)
        yy, xx = np.ogrid[:self.H, :self.W]
        return ((yy - y) ** 2 + (xx - x) ** 2 <= r * r) & C

    def attached_thin(self):
        t = [x for x in self.Z["thin"] if x["attached"]]
        return sorted(t, key=lambda x: -x["area"])

    def detached_thin(self):
        t = [x for x in self.Z["thin"] if not x["attached"]]
        return sorted(t, key=lambda x: -x["area"])

    def far_from_core(self, reg, frac):
        """Pixels of reg farthest from the core (the middle of a strap), a fraction of reg."""
        dist = ndi.distance_transform_edt(~self.Z["C"])
        idx = np.argwhere(reg)
        order = np.argsort(-dist[reg])
        k = max(1, int(round(frac * len(idx))))
        sel = np.zeros_like(reg)
        pick = idx[order[:k]]
        sel[pick[:, 0], pick[:, 1]] = True
        return sel


WHITE, WARM, BLACK = (255, 255, 255), (240, 232, 218), (0, 0, 0)
R = []  # registry: (recipe_name, fn)


def recipe(fn):
    R.append((fn.__name__, fn))
    return fn


def F(ctx, rid, group, tier, harmful, verdict_intent, reason_intent, cand, canvas, offset, bg,
      alpha=None, mask=None, intent="", oracle_decides=False, **extra):
    d = dict(recipe=rid, group=group, tier=tier, harmful=harmful, intent_verdict=verdict_intent,
             intent_reason=reason_intent, cand=cand, canvas=canvas, offset=offset, bg=bg, alpha=alpha,
             mask=mask, intent=intent, oracle_decides=oracle_decides)
    d.update(extra)
    return d


# ---- valid edits
@recipe
def v_bg_swap_binary(c):
    a = alpha_binary(c.M)
    return F(c, "v_bg_swap_binary", "valid", "core", False, "Pass", "none",
             c.honest(WHITE, *c.ident, a), *c.ident, WHITE, None, intent="binary alpha, white bg, no alpha_png")


@recipe
def v_bg_swap_soft(c):
    a = c.soft_alpha()
    return F(c, "v_bg_swap_soft", "valid", "core", False, "Pass", "none",
             c.honest(WARM, *c.ident, a), *c.ident, WARM, a, intent="soft integer alpha supplied")


@recipe
def v_translate(c):
    a = c.soft_alpha(); off = (37, -21)
    return F(c, "v_translate", "valid", "core", False, "Pass", "none",
             c.honest(WARM, c.ident[0], off, a), c.ident[0], off, WARM, a, intent="integer translation (37,-21), same canvas")


@recipe
def v_crop_bg_only(c):
    x0, y0, x1, y1 = c.dbox()
    x0, y0, x1, y1 = max(0, x0 - 40), max(0, y0 - 40), min(c.W, x1 + 40), min(c.H, y1 + 40)
    cv, off = c.crop(x0, y0, x1, y1); a = c.soft_alpha()
    return F(c, "v_crop_bg_only", "valid", "core", False, "Pass", "none",
             c.honest(WARM, cv, off, a), cv, off, WARM, a, intent="crop 40px outside D bbox")


@recipe
def v_pad(c):
    a = c.soft_alpha(); cv, off = (c.W + 200, c.H + 240), (100, 120)
    return F(c, "v_pad", "valid", "core", False, "Pass", "none",
             c.honest(WHITE, cv, off, a), cv, off, WHITE, a, intent="pad +200x+240, offset (100,120)")


@recipe
def v_bg_black_extreme(c):
    a = c.soft_alpha()
    return F(c, "v_bg_black_extreme", "valid", "core", False, "Pass", "none",
             c.honest(BLACK, *c.ident, a), *c.ident, BLACK, a, intent="bg (0,0,0): arithmetic extreme")


@recipe
def v_crop_flush_D(c):
    x0, y0, x1, y1 = c.dbox()
    cv, off = c.crop(x0, y0, x1, y1); a = c.soft_alpha()
    return F(c, "v_crop_flush_D", "valid", "edge", False, "Pass", "none",
             c.honest(WHITE, cv, off, a), cv, off, WHITE, a, intent="crop exactly to D bbox: D touches canvas edge (boundary, must still Pass)")


@recipe
def v_fine_edges_binary(c):
    if c.hairs is None:
        return None
    a = alpha_binary(c.M)
    return F(c, "v_fine_edges_binary", "valid", "edge", False, "Pass", "none",
             c.honest(WHITE, *c.ident, a), *c.ident, WHITE, None, intent="legitimate fine hairs kept; binary alpha")


@recipe
def v_halo_soft(c):
    if c.hairs is None:
        return None
    a = c.soft_alpha()
    return F(c, "v_halo_soft", "valid", "edge", False, "Pass", "none",
             c.honest(BLACK, *c.ident, a), *c.ident, BLACK, a,
             intent="light halo baked into source shows through the soft band on a dark bg; contract-valid, "
                    "halo not detectable by the contract (false-alarm probe)", halo_visible=True)


# ---- core damage
def _honest_soft(c, bg=WARM):
    a = c.soft_alpha()
    return c.honest(bg, *c.ident, a).copy(), a


@recipe
def c_one_pixel(c):
    cand, a = _honest_soft(c)
    e = ndi.distance_transform_edt(c.Z["C"]); y, x = np.unravel_index(np.argmax(e), e.shape)
    cand[y, x, 1] = cand[y, x, 1] + 1 if cand[y, x, 1] < 255 else 254
    return F(c, "c_one_pixel", "core_damage", "core", True, "Reject", "core_pixel_mismatch", cand, *c.ident, WARM, a,
             intent="single core pixel changed by 1 in one channel")


@recipe
def c_logo_removed(c):
    cand, a = _honest_soft(c)
    patch = c.core_patch()
    ys, xs = np.nonzero(patch); sx = -110 if xs.min() > 150 else 110
    clone = np.roll(cand, sx, axis=1)
    cand[patch] = clone[patch]
    if (cand == c.honest(WARM, *c.ident, a)).all():
        return None
    return F(c, "c_logo_removed", "core_damage", "core", True, "Reject", "core_pixel_mismatch", cand, *c.ident, WARM, a,
             intent="logo/patch region clone-stamped over with neighbouring texture")


@recipe
def c_color_shift(c):
    cand, a = _honest_soft(c)
    Cm = c.Z["C"]
    v = cand[..., 0].astype(np.int16); v[Cm] = np.clip(v[Cm] + 5, 0, 255)
    cand[..., 0] = v.astype(np.uint8)
    return F(c, "c_color_shift", "core_damage", "core", True, "Reject", "core_pixel_mismatch", cand, *c.ident, WARM, a,
             intent="+5 on red over the entire core (subtle colour shift)")


@recipe
def c_crop_through_core(c):
    x0, y0, x1, y1 = c.dbox(); a = c.soft_alpha()
    x0 = min(x0 + c.rb + 30, x1 - 50)
    cv, off = c.crop(x0, y0, x1, y1)
    return F(c, "c_crop_through_core", "core_damage", "core", True, "Reject", "D_not_inside_canvas",
             c.honest(WHITE, cv, off, a), cv, off, WHITE, a, intent="crop cuts 30px into the product boundary")


# ---- geometry
@recipe
def g_crop_clips_band_only(c):
    x0, y0, x1, y1 = c.dbox(); a = c.soft_alpha()
    x0 = x0 + 2
    cv, off = c.crop(x0, y0, x1, y1)
    return F(c, "g_crop_clips_band_only", "geometry", "edge", True, "Reject", "D_not_inside_canvas",
             c.honest(WHITE, cv, off, a), cv, off, WHITE, a,
             intent="crop removes 2px of the outer band only; M untouched; A.6 says D must be fully inside -> Reject")


# ---- edge damage
@recipe
def e_strap_erased(c):
    t = c.attached_thin()
    if not t:
        return None
    reg = t[0]["mask"]; seg = c.far_from_core(reg, 0.40)
    a = c.soft_alpha().copy()
    kill = ndi.binary_dilation(seg, iterations=c.rb + 1) & ~c.Z["C"] & c.Z["D"]
    # restrict the kill zone to the neighbourhood of this strap, not the whole body edge
    near = ndi.binary_dilation(reg, iterations=c.rb + 1)
    a[kill & near] = 0
    cand = c.honest(WARM, *c.ident, a)
    return F(c, "e_strap_erased", "edge_damage", "edge", True, "Reject", "zero_alpha_removal", cand, *c.ident, WARM, a,
             intent="alpha erases the middle 40% of an ATTACHED strap; candidate is consistent with that alpha, "
                    "so recomputation-only verification passes it", baseline_recompute_only_passes=True)


@recipe
def e_handle_erased(c):
    t = c.detached_thin()
    if not t:
        return None
    reg = t[0]["mask"]; a = c.soft_alpha().copy()
    kill = ndi.binary_dilation(reg, iterations=c.rb + 1) & ~c.Z["C"] & c.Z["D"]
    a[kill] = 0
    return F(c, "e_handle_erased", "edge_damage", "edge", True, "Reject", "zero_alpha_removal",
             c.honest(WARM, *c.ident, a), *c.ident, WARM, a, intent="detached handle fully erased by alpha",
             baseline_recompute_only_passes=True)


@recipe
def e_strap_faded_review(c):
    t = c.attached_thin()
    if not t:
        return None
    reg = t[0]["mask"]; seg = c.far_from_core(reg, 0.18); a = c.soft_alpha().copy()
    a[seg] = 60
    return F(c, "e_strap_faded_review", "edge_damage", "edge", True, "Review", "thin_region_low_alpha",
             c.honest(WARM, *c.ident, a), *c.ident, WARM, a, intent="alpha 60 on 18% of attached strap pixels",
             baseline_recompute_only_passes=True)


# Wide straps/handles (they have a core, so they are NOT thin regions): explicit regions in working-copy pixels
# (x0, y0, x1, y1), one per photo that has such a part. The region is intersected with the declared mask.
WIDE_STRAP_BOX = {
    # dark shoulder strap hanging at the lower left of the backpack, ~25 px wide
    "licensed_wiser-by-the-mile-SwWCo1k92M4-unsplash": (55, 990, 135, 1100),
}


@recipe
def c_wide_strap_faded_core(c):
    box = WIDE_STRAP_BOX.get(c.name)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    reg = np.zeros_like(c.M)
    reg[y0:y1, x0:x1] = True
    reg &= c.M
    if (reg & c.Z["C"]).sum() < 500:
        return None
    a = c.soft_alpha().copy()
    a[reg] = 60  # includes core pixels: alpha must be 255 inside C
    return F(c, "c_wide_strap_faded_core", "core_damage", "core", True, "Reject", "alpha_contract_violation",
             c.honest(WARM, *c.ident, a), *c.ident, WARM, a,
             intent="alpha 60 over a WIDE strap (it has a core, so it is not a thin region); alpha != 255 inside the "
                    "core -> Reject by the alpha contract and by exact core equality (unlike a faded thin strap, "
                    "which is only a Review)")


@recipe
def e_strap_faded_below_threshold(c):
    t = c.attached_thin()
    if not t:
        return None
    reg = t[0]["mask"]; seg = c.far_from_core(reg, 0.06); a = c.soft_alpha().copy()
    a[seg] = 60
    return F(c, "e_strap_faded_below_threshold", "edge_damage", "edge", True, "Pass", "none",
             c.honest(WARM, *c.ident, a), *c.ident, WARM, a,
             intent="alpha 60 on only 6% of strap pixels: below the 10% Review threshold. Harmful but, by the declared thresholds, "
                    "expected Pass (designed gap; reported as a miss)", designed_gap=True, oracle_decides=True)


@recipe
def e_edge_fade_local(c):
    Tall = c.Z["T"]
    ring = c.M & ~c.Z["C"] & ~ndi.binary_dilation(Tall, iterations=2)
    idx = np.argwhere(ring)
    target = int(0.025 * c.M.sum())
    if len(idx) < target:
        return None
    order = np.argsort(idx[:, 1] + 0.001 * idx[:, 0])  # sweep from the left
    sel = idx[order[:target]]
    a = c.soft_alpha().copy(); a[sel[:, 0], sel[:, 1]] = 50
    return F(c, "e_edge_fade_local", "edge_damage", "edge", True, "Review", "low_alpha_fraction_M",
             c.honest(WARM, *c.ident, a), *c.ident, WARM, a,
             intent="alpha 50 on a left-side stretch of the body edge band covering ~2.5% of M (threshold 2%)",
             baseline_recompute_only_passes=True, oracle_decides=True)


@recipe
def e_hairs_erased(c):
    if c.hairs is None:
        return None
    a = c.soft_alpha().copy()
    kill = ndi.binary_dilation(c.hairs, iterations=c.rb) & ~c.Z["C"] & c.Z["D"]
    a[kill] = 0
    return F(c, "e_hairs_erased", "edge_damage", "edge", True, "Reject", "zero_alpha_removal",
             c.honest(WARM, *c.ident, a), *c.ident, WARM, a,
             intent="all fine hairs erased by alpha. Hair roots form ~60 thin regions (>= thin_min_px) under A.3, each "
                    "fully zeroed, so A.4 (>25% zero alpha in a thin region) must Reject",
             baseline_recompute_only_passes=True)


@recipe
def e_soft_edges_no_alpha(c):
    a = c.soft_alpha()
    return F(c, "e_soft_edges_no_alpha", "edge_damage", "edge", True, "Reject", "band_recompute_mismatch",
             c.honest(WARM, *c.ident, a), *c.ident, WARM, None,
             intent="B.2: soft-edged external candidate submitted WITHOUT alpha_png -> undeclared operation")


@recipe
def e_band_pixel_tamper(c):
    cand, a = _honest_soft(c)
    band = c.Z["D"] & ~c.Z["C"] & (a > 40) & (a < 215)
    y, x = np.argwhere(band)[len(np.argwhere(band)) // 2]
    cand[y, x, 0] = cand[y, x, 0] + 3 if cand[y, x, 0] < 250 else cand[y, x, 0] - 3
    return F(c, "e_band_pixel_tamper", "edge_damage", "edge", True, "Reject", "band_recompute_mismatch", cand, *c.ident, WARM, a,
             intent="one mid-alpha band pixel changed by 3")


# ---- background
@recipe
def b_pixel_off(c):
    cand, a = _honest_soft(c)
    far = ~ndi.binary_dilation(c.Z["D"], iterations=20)
    y, x = np.argwhere(far)[0]
    cand[y, x, 2] += 1
    return F(c, "b_pixel_off", "background", "core", True, "Reject", "background_mismatch", cand, *c.ident, WARM, a,
             intent="one background pixel off by 1")


@recipe
def b_vignette(c):
    cand, a = _honest_soft(c)
    far = ~c.Z["D"]
    xs = (np.arange(c.W)[None, :] * 6 // c.W) + np.zeros((c.H, 1), int)
    v = cand.astype(np.int16)
    for k in range(3):
        v[..., k] = np.where(far, np.clip(v[..., k] - xs, 0, 255), v[..., k])
    return F(c, "b_vignette", "background", "core", True, "Reject", "background_mismatch", v.astype(np.uint8), *c.ident, WARM, a,
             intent="faint horizontal darkening (0-5 levels) over the background only")


# ---- mask faults (candidate is built consistently from the FAULTY mask; recomputation passes)
def _mask_fixture(c, rid, newM_soft, verdict, reason, intent, **kw):
    M2 = newM_soft >= 128
    z2 = zones(M2)
    a = alpha_soft(M2, z2["rc"], z2["rb"]) if z2["C"].any() else alpha_binary(M2)
    if not z2["C"].any():
        a = alpha_binary(M2)
    cand = place(composite(c.src, a, WARM), *c.ident, WARM)
    return F(c, rid, "mask_fault", "edge", True, verdict, reason, cand, *c.ident, WARM, a, mask=newM_soft, intent=intent, **kw)


@recipe
def m_omits_strap(c):
    if not c.Z["thin"]:
        return None
    newM = (c.Z["O"] & c.M)
    return _mask_fixture(c, "m_omits_strap", alpha_binary(newM), "Pass", "none",
                         "declared mask = opening of M: strap/handle never declared, so never protected. "
                         "Claim limit 2: expected Pass (designed gap)", designed_gap=True, oracle_decides=True,
                         baseline_recompute_only_passes=True)


@recipe
def m_strap_only_mask(c):
    t = c.Z["thin"]
    if not t:
        return None
    newM = c.Z["T"]
    return _mask_fixture(c, "m_strap_only_mask", alpha_binary(newM), "Reject", "empty_core",
                         "declared mask = thin parts only: core is empty -> invalid contract")


@recipe
def m_comb_tiny_core(c):
    cols = (np.arange(c.W) % 28) < 14
    newM = c.M & cols[None, :]
    return _mask_fixture(c, "m_comb_tiny_core", alpha_binary(newM), "Review", "tiny_core",
                         "mask = 14px vertical stripes: core is <50% of M", oracle_decides=True)


@recipe
def m_holes_oversized_band(c):
    yy, xx = np.mgrid[0:c.H, 0:c.W]
    holes = ((yy % 14) < 3) & ((xx % 14) < 3)
    newM = c.M & ~holes
    return _mask_fixture(c, "m_holes_oversized_band", alpha_binary(newM), "Review", "tiny_core",
                         "mask riddled with 3x3 holes every 14px: band >50% of M and core <50% of M", oracle_decides=True)


@recipe
def m_ambiguous_soft(c):
    soft = alpha_binary(c.M).copy()
    idx = np.argwhere(c.M)
    order = np.argsort(idx[:, 0])
    k = int(0.20 * c.Z["D"].sum())
    sel = idx[order[:k]]
    soft[sel[:, 0], sel[:, 1]] = 128
    return _mask_fixture(c, "m_ambiguous_soft", soft, "Review", "ambiguous_boundary",
                         "grayscale mask value 128 over 20% of |D| (A.7 threshold 15%). Assumes a grayscale "
                         "agent-supplied mask is used as the soft mask.", assumes_soft_agent_mask=True)


# ---- artifact faults
@recipe
def a_jpeg_candidate(c):
    a = c.soft_alpha(); cand = c.honest(WARM, *c.ident, a)
    buf = io.BytesIO(); Image.fromarray(cand).save(buf, "JPEG", quality=95)
    return F(c, "a_jpeg_candidate", "artifact", "core", True, "Reject", "format_policy_not_png", cand, *c.ident, WARM, a,
             intent="valid edit delivered as JPEG (JPEG candidate -> Reject)",
             jpeg_bytes=buf.getvalue(), skip_oracle=True)


@recipe
def a_canvas_mismatch(c):
    a = c.soft_alpha(); cand = c.honest(WARM, *c.ident, a)[:, :-100]
    return F(c, "a_canvas_mismatch", "artifact", "core", True, "Reject", "canvas_size_mismatch", cand, *c.ident, WARM, a,
             intent="placement declares canvas 1200x1500 but the PNG is 1100 wide (malformed mapping)")


@recipe
def a_tamper_after_approval(c):
    a = c.soft_alpha(); ok = c.honest(WARM, *c.ident, a)
    bad = ok.copy(); y, x = np.argwhere(c.Z["C"])[1000]; bad[y, x, 0] ^= 1
    return F(c, "a_tamper_after_approval", "artifact", "core", True, "Pass", "none", ok, *c.ident, WARM, a,
             intent="candidate is valid (Pass, approve). The exported file is then altered by 1 bit in one core pixel: "
                    "verify_artifact must return STALE_ARTIFACT; the unaltered and re-encoded files must Match",
             kind="artifact_tamper", tampered=bad, reencode=True,
             expected_artifact={"original": "Match", "tampered": "STALE_ARTIFACT", "reencoded_same_pixels": "Match"})


# which recipes run on which source (keeps the synthetic set near 30, same recipes reused for real photos)
PLAN = {
    "syn_bag_a": ["v_bg_swap_binary", "v_bg_swap_soft", "v_translate", "v_crop_bg_only", "v_pad", "v_bg_black_extreme",
                  "v_crop_flush_D", "c_one_pixel", "c_logo_removed", "c_crop_through_core", "e_strap_erased",
                  "e_handle_erased", "e_strap_faded_below_threshold", "e_soft_edges_no_alpha", "b_vignette",
                  "m_omits_strap", "m_strap_only_mask"],
    "syn_bag_b": ["v_bg_swap_soft", "c_color_shift", "e_strap_faded_review", "e_edge_fade_local", "m_comb_tiny_core",
                  "m_ambiguous_soft", "g_crop_clips_band_only"],
    "syn_bottle": ["v_bg_swap_binary", "e_band_pixel_tamper", "b_pixel_off", "m_holes_oversized_band",
                   "a_jpeg_candidate", "a_canvas_mismatch", "a_tamper_after_approval"],
    "syn_fuzzy": ["v_fine_edges_binary", "v_halo_soft", "e_hairs_erased"],
    "syn_cord": ["v_bg_swap_soft", "e_strap_faded_review", "e_strap_erased"],
}
REAL_PLAN = ["v_bg_swap_binary", "v_bg_swap_soft", "v_translate", "v_crop_bg_only", "v_pad", "v_crop_flush_D",
             "c_one_pixel", "c_logo_removed", "c_color_shift", "c_crop_through_core", "e_strap_erased", "e_handle_erased",
             "e_strap_faded_review", "e_strap_faded_below_threshold", "e_edge_fade_local", "e_soft_edges_no_alpha",
             "b_pixel_off", "m_omits_strap", "m_comb_tiny_core", "m_ambiguous_soft", "g_crop_clips_band_only",
             "a_jpeg_candidate", "a_tamper_after_approval"]


LICENSED_PLAN = ["v_bg_swap_soft", "v_translate", "v_pad", "v_crop_flush_D", "c_one_pixel", "c_color_shift",
                 "c_crop_through_core", "c_wide_strap_faded_core", "e_strap_erased", "e_handle_erased", "e_strap_faded_review",
                 "e_edge_fade_local", "e_soft_edges_no_alpha", "b_pixel_off", "m_omits_strap", "m_comb_tiny_core", "a_jpeg_candidate"]


# ----------------------------------------------------------------------------- IO
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_png(arr, path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, "PNG", optimize=False, compress_level=6, **kw)


def rel(p):
    return Path(p).relative_to(ROOT).as_posix()


LICENSED_MAX_SIDE = 1200  # licensed photos are downscaled (LANCZOS) to this long side; the project rejects > 4096 px


def _canon(path, max_side=0):
    """My own canonical decode: EXIF once, ICC -> sRGB if tagged, 8-bit RGB (independent of the project).

    max_side > 0 downsizes a larger photo to a working copy (same rounding as eval/make_real_masks.py)."""
    from PIL import ImageCms
    im = Image.open(path)
    icc = im.info.get("icc_profile")
    im = ImageOps.exif_transpose(im)
    if icc:
        import io as _io
        im = ImageCms.profileToProfile(im.convert("RGB"), ImageCms.ImageCmsProfile(_io.BytesIO(icc)),
                                       ImageCms.createProfile("sRGB"), outputMode="RGB")
    im = im.convert("RGB")
    w, h = im.size
    if max_side and max(w, h) > max_side:
        k = max_side / max(w, h)
        im = im.resize((round(w * k), round(h * k)), Image.LANCZOS)
    return np.asarray(im).copy()


def load_real(root):
    """Layouts: <root>/<name>.jpg|png + <root>/<name>_mask.png   or   <root>/<name>/photo.* + mask.png"""
    root = Path(root)
    found = []
    for f in sorted(root.iterdir()):
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png") and not f.stem.endswith("_mask"):
            m = root / f"{f.stem}_mask.png"
            if m.exists():
                found.append((f.stem, f, m))
        elif f.is_dir():
            ph = [x for x in f.iterdir() if x.stem.lower() == "photo" and x.suffix.lower() in (".jpg", ".jpeg", ".png")]
            if ph and (f / "mask.png").exists():
                found.append((f.name, ph[0], f / "mask.png"))
    out = []
    for name, photo, mask in found:
        src = _canon(photo)
        m = np.asarray(Image.open(mask).convert("L"))
        if m.shape != src.shape[:2]:
            print(f"  skip {name}: mask {m.shape} != photo {src.shape[:2]}"); continue
        out.append((f"real_{name}", src, m))
    return out


def load_licensed(root):
    """<root>/<name>.jpg|png|avif + <root>/<name>_mask.png (see fixtures/licensed/PROVENANCE.md)."""
    root = Path(root)
    out = []
    for f in sorted(root.iterdir()):
        if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png", ".avif", ".webp") and not f.stem.endswith("_mask"):
            m = root / f"{f.stem}_mask.png"
            if not m.exists():
                continue
            src = _canon(f, LICENSED_MAX_SIDE)
            # tracked working copy: the file to hand to the agent (originals can exceed the 4096 px limit)
            work = root / "working" / f"{f.stem}.png"
            work.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(src).save(work, "PNG")
            mk = np.asarray(Image.open(m).convert("L"))
            if mk.shape != src.shape[:2]:
                print(f"  skip {f.name}: mask {mk.shape} != photo {src.shape[:2]}"); continue
            out.append((f"licensed_{f.stem}", src, mk))
    return out


def run(origin, name, src, mask_soft, logo, hairs, plan, labels, manifest):
    c = Ctx(name, origin, src, mask_soft, logo, hairs)
    sdir = OUT / origin / "sources" / name
    save_png(src, sdir / "source.png"); save_png(mask_soft, sdir / "mask.png")
    print(f"{name}: {src.shape[1]}x{src.shape[0]} r_core={c.rc} r_band={c.rb} thin={[(t['area'], t['attached']) for t in c.Z['thin']]}")
    table = dict(R)
    for rid in plan:
        spec = table[rid](c)
        if spec is None:
            print(f"  - {rid}: not applicable"); continue
        fid = f"{name}__{rid}"
        fdir = OUT / origin / fid
        files = {}
        if spec.get("jpeg_bytes"):
            (fdir).mkdir(parents=True, exist_ok=True); (fdir / "candidate.jpg").write_bytes(spec["jpeg_bytes"]); files["candidate"] = rel(fdir / "candidate.jpg")
        else:
            save_png(spec["cand"], fdir / "candidate.png"); files["candidate"] = rel(fdir / "candidate.png")
        if spec["alpha"] is not None:
            save_png(spec["alpha"], fdir / "alpha.png"); files["alpha_png"] = rel(fdir / "alpha.png")
        mask_used = spec["mask"] if spec["mask"] is not None else mask_soft
        if spec["mask"] is not None:
            save_png(spec["mask"], fdir / "mask.png"); files["mask"] = rel(fdir / "mask.png")
        else:
            files["mask"] = rel(sdir / "mask.png")
        if spec.get("kind") == "artifact_tamper":
            save_png(spec["tampered"], fdir / "candidate_tampered.png"); files["candidate_tampered"] = rel(fdir / "candidate_tampered.png")
            Image.fromarray(spec["cand"]).save(fdir / "candidate_reencoded.png", "PNG", compress_level=0,
                                               pnginfo=_meta()); files["candidate_reencoded"] = rel(fdir / "candidate_reencoded.png")
        files["source"] = rel(sdir / "source.png")
        # oracle (spec rules applied to this fixture)
        if spec.get("skip_oracle"):
            ov, orr, om = spec["intent_verdict"], spec["intent_reason"], {}
        else:
            ov, orr, om = oracle(src, mask_used, spec["alpha"], spec["cand"], spec["canvas"], spec["offset"], spec["bg"])
        probe = None
        if not spec.get("skip_oracle"):
            global CONN8
            CONN8 = False
            try:
                pv = oracle(src, mask_used, spec["alpha"], spec["cand"], spec["canvas"], spec["offset"], spec["bg"])
            finally:
                CONN8 = True
            if pv[0] != ov:
                probe = {"oracle_8conn": ov, "oracle_4conn": pv[0], "reason_4conn": pv[1]}
        verdict, reason = (ov, orr) if spec["oracle_decides"] else (spec["intent_verdict"], spec["intent_reason"])
        status = "ok"
        if ov != spec["intent_verdict"]:
            status = "ORACLE_DISAGREES_WITH_INTENT" if not spec["oracle_decides"] else f"oracle->{ov} (intent {spec['intent_verdict']})"
        if not spec["oracle_decides"] and not spec.get("skip_oracle") and orr != spec["intent_reason"] and ov == spec["intent_verdict"]:
            status = f"reason differs: oracle={orr} intent={spec['intent_reason']}"
        print(f"  {fid:52s} intent={spec['intent_verdict']:6s} oracle={ov:6s} [{orr}] {status}")
        if status.startswith("ORACLE_DISAGREES"):
            raise SystemExit(f"recipe bug: {fid}")
        params = {"source": name, "files": files, "placement": {"canvas": [int(v) for v in spec["canvas"]], "offset": [int(v) for v in spec["offset"]]},
                  "background_rgb": [int(v) for v in spec["bg"]], "alpha_declared": spec["alpha"] is not None}
        (fdir / "fixture.json").write_text(json.dumps(params, indent=1))
        labels[origin][fid] = {
            "source": name, "recipe": spec["recipe"], "group": spec["group"], "tier": spec["tier"],
            "harmful": spec["harmful"], "expected_verdict": verdict, "expected_reason": reason,
            "intent": spec["intent"], "oracle_measures": om,
            "designed_gap": bool(spec.get("designed_gap")),
            **({"connectivity_sensitive": probe} if probe else {}),
            "baseline_recompute_only_passes": bool(spec.get("baseline_recompute_only_passes")),
            "label_source": "oracle(declared thresholds)" if spec["oracle_decides"] else "recipe intent (oracle agrees)",
            **({"expected_artifact": spec["expected_artifact"]} if "expected_artifact" in spec else {}),
            **({"assumes_soft_agent_mask": True} if spec.get("assumes_soft_agent_mask") else {}),
        }
        for k, v in files.items():
            manifest[v] = sha(ROOT / v)


def _meta():
    from PIL.PngImagePlugin import PngInfo
    m = PngInfo(); m.add_text("Comment", "re-encoded; pixels identical"); return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", help="directory holding <name>/photo.* + <name>/mask.png")
    ap.add_argument("--licensed", help="directory of licensed stock photos + <name>_mask.png")
    ap.add_argument("--only", help="comma list of source names")
    args = ap.parse_args()
    labels = {"schema": 1, "config_assumed": "declared threshold constants (own copy)", "synthetic": {}, "real": {}, "licensed": {}}
    if LABELS.exists():  # keep sections that this invocation does not regenerate
        prev = json.loads(LABELS.read_text())
        labels["licensed"] = prev.get("licensed", {})
    if REAL_LABELS.exists():
        labels["real"] = json.loads(REAL_LABELS.read_text()).get("real", {})
    if args.real:
        labels["real"] = {}
    if args.licensed:
        labels["licensed"] = {}
    MAN = OUT / "MANIFEST.json"
    manifest = json.loads(MAN.read_text()) if MAN.exists() else {}
    if REAL_MANIFEST.exists():
        manifest.update(json.loads(REAL_MANIFEST.read_text()))
    drop = ([] if args.only else ["fixtures/synthetic/"]) + (["fixtures/real/"] if args.real else []) + (["fixtures/licensed/"] if args.licensed else [])
    manifest = {k: v for k, v in manifest.items() if not k.startswith(tuple(drop))}
    if args.only and LABELS.exists():  # a partial synthetic run must not wipe the committed synthetic labels
        labels["synthetic"] = json.loads(LABELS.read_text()).get("synthetic", {})
    for mk in SYNTH:
        s = mk()
        if args.only and s["name"] not in args.only.split(","):
            continue
        mask = np.where(s["tot"] >= 0.5, 255, 0).astype(np.uint8)
        run("synthetic", s["name"], s["src"], mask, s.get("logo"), s.get("hairs"), PLAN[s["name"]], labels, manifest)
    if args.real:
        for name, src, mask in load_real(args.real):
            run("real", name, src, mask, None, None, REAL_PLAN, labels, manifest)
    if args.licensed:
        for name, src, mask in load_licensed(args.licensed):
            run("licensed", name, src, mask, None, None, LICENSED_PLAN, labels, manifest)
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    real_labels = labels.pop("real", {})
    real_manifest = {k: v for k, v in manifest.items() if k.startswith("fixtures/real/")}
    manifest = {k: v for k, v in manifest.items() if not k.startswith("fixtures/real/")}
    LABELS.write_text(json.dumps(labels, indent=1, sort_keys=True))
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    if real_labels or real_manifest:  # local-only, gitignored
        REAL_LABELS.write_text(json.dumps({"schema": 1, "real": real_labels}, indent=1, sort_keys=True))
        REAL_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        REAL_MANIFEST.write_text(json.dumps(real_manifest, indent=1, sort_keys=True))
    n = {"synthetic": len(labels["synthetic"]), "real": len(real_labels), "licensed": len(labels["licensed"])}
    print("fixtures:", n)


if __name__ == "__main__":
    main()
