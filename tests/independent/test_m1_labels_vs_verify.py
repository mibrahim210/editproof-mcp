"""Independent M1 check: run my pre-labelled challenge fixtures through the project's verify path.

Scope = checks M1 claims to implement (core equality, background colour, D containment, canvas size,
candidate format, empty core, A.5 proportions). Labels outside that scope (band recomputation, A.4 alpha
checks, A.7) are reported as 'not in M1 scope' and are NOT failures here; they become gates at M2.
Fixture labels in eval/labels/expected.json were committed before this test existed.
"""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from editproof.core.placement import Placement
from editproof.core.verify import verify_candidate_bytes
from editproof.core.zones import compute_zones

EVAL = Path(__file__).resolve().parents[2] / "eval"
_ALL = json.loads((EVAL / "labels" / "expected.json").read_text())
LABELS = dict(_ALL["synthetic"])
LABELS.update(_ALL.get("licensed", {}))  # licensed stock photos: committed, public
_REAL_DIR = EVAL / "fixtures" / "real"
_REAL_LABELS = EVAL / "labels" / "real_local_expected.json"  # local-only, gitignored; never committed
if _REAL_DIR.exists() and _REAL_LABELS.exists():  # real photos are not committed; the tests run only where present
    LABELS.update(json.loads(_REAL_LABELS.read_text())["real"])
M1_REASONS = {"none", "core_pixel_mismatch", "background_mismatch", "D_not_inside_canvas", "empty_core",
              "canvas_size_mismatch", "format_policy_not_png", "tiny_core", "oversized_band"}
IN_SCOPE = sorted(LABELS)  # M2: every label is now in scope
OUT_OF_SCOPE = []
_cache = {}


def _load(fid):
    origin = "real" if fid.startswith("real_") else "licensed" if fid.startswith("licensed_") else "synthetic"
    d = json.loads((EVAL / "fixtures" / origin / fid / "fixture.json").read_text())
    f = d["files"]
    key = f["source"]
    if key not in _cache:
        _cache[key] = np.asarray(Image.open(EVAL / f["source"]).convert("RGB")).copy()
    mask = np.asarray(Image.open(EVAL / f["mask"]).convert("L")).copy()
    d["_alpha_bytes"] = (EVAL / f["alpha_png"]).read_bytes() if "alpha_png" in f else None
    return _cache[key], mask, (EVAL / f["candidate"]).read_bytes(), d


@pytest.mark.parametrize("fid", IN_SCOPE)
def test_in_scope_fixture_matches_label(fid):
    src, mask, cand, d = _load(fid)
    z = compute_zones(mask)
    p = Placement(canvas=tuple(d["placement"]["canvas"]), offset=tuple(d["placement"]["offset"]))
    r = verify_candidate_bytes(src, z, cand, p, tuple(d["background_rgb"]),
                               alpha_png_bytes=d["_alpha_bytes"], soft_mask=mask)
    exp = LABELS[fid]["expected_verdict"]
    assert r.verdict == exp, (fid, LABELS[fid]["expected_reason"], r.verdict,
                              [(c.check, c.result) for c in r.checks if c.result not in ("Pass", "NotApplicable")])


def test_out_of_scope_listing(capsys):
    print("\nNOT IN M1 SCOPE (gate at M2):", len(OUT_OF_SCOPE))
    for fid in OUT_OF_SCOPE:
        print("  ", fid, "->", LABELS[fid]["expected_verdict"], LABELS[fid]["expected_reason"])


# ---- targeted format / A.8 checks (item 3 of the M1 review brief)
def _verify(src, z, cand, p, bg):
    ab = _load("syn_bag_a__v_bg_swap_soft")[3]["_alpha_bytes"]
    return verify_candidate_bytes(src, z, cand, p, bg, alpha_png_bytes=ab, soft_mask=(z.M * 255).astype(np.uint8))


def _base():
    fid = "syn_bag_a__v_bg_swap_soft"
    src, mask, cand, d = _load(fid)
    z = compute_zones(mask)
    p = Placement(canvas=tuple(d["placement"]["canvas"]), offset=tuple(d["placement"]["offset"]))
    return src, z, cand, p, tuple(d["background_rgb"])


def _png_bytes(img, **kw):
    import io
    b = io.BytesIO(); img.save(b, "PNG", **kw); return b.getvalue()


def test_baseline_valid_png_passes():
    src, z, cand, p, bg = _base()
    assert _verify(src, z, cand, p, bg).verdict == "Pass"


def test_png_with_fully_opaque_alpha_channel_is_rejected():
    src, z, cand, p, bg = _base()
    im = Image.open(__import__("io").BytesIO(cand)).convert("RGBA")
    assert _verify(src, z, _png_bytes(im), p, bg).verdict == "Reject"


def test_png_with_trns_palette_is_rejected():
    src, z, cand, p, bg = _base()
    im = Image.open(__import__("io").BytesIO(cand)).convert("RGB").quantize(256)
    assert _verify(src, z, _png_bytes(im, transparency=0), p, bg).verdict == "Reject"


def test_jpeg_even_if_pixel_perfect_is_rejected():
    src, z, cand, p, bg = _base()
    im = Image.open(__import__("io").BytesIO(cand)).convert("RGB")
    b = __import__("io").BytesIO(); im.save(b, "JPEG", quality=100, subsampling=0)
    assert _verify(src, z, b.getvalue(), p, bg).verdict == "Reject"


def test_garbage_and_empty_bytes_reject_not_crash():
    src, z, cand, p, bg = _base()
    for junk in (b"not an image", cand[:200]):
        try:
            r = _verify(src, z, junk, p, bg)
            assert r.verdict == "Reject"
        except Exception as e:  # a typed tool error is acceptable; an unhandled crash type is not
            assert type(e).__name__ == "EditProofError", repr(e)


def test_16bit_png_not_silently_downconverted():
    """A 16-bit PNG is not an 8-bit canonical candidate; it must not Pass by silent narrowing."""
    src, z, cand, p, bg = _base()
    arr = np.asarray(Image.open(__import__("io").BytesIO(cand)).convert("RGB"))
    import zlib, struct
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + (arr[y].astype(np.uint16) * 257).astype(">u2").tobytes() for y in range(h))
    def chunk(t, d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    from editproof.core.types import EditProofError
    try:
        r = _verify(src, z, png, p, bg)
    except EditProofError:
        return
    assert r.verdict != "Pass", "16-bit PNG silently narrowed to 8-bit and passed"
