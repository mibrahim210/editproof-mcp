"""M1 core unit tests: canonical, zones (A.2/A.3/A.5), placement (A.8), compose (§6.2), verify, policy."""

from __future__ import annotations

import ast
import io
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from PIL import Image

from editproof.config import CONFIG_VERSION
from editproof.core.canonical import canonicalize_image, encode_rgb_png
from editproof.core.compose import compose_candidate, composite_pixels
from editproof.core.placement import Placement, check_d_containment, normalize_placement
from editproof.core.policy import aggregate_verdict, evaluate_mask_and_zones
from editproof.core.types import EditProofError
from editproof.core.verify import verify_candidate_bytes
from editproof.core.zones import compute_radii, compute_thin_min_px, compute_zones


def _make_sample_scene(h: int = 120, w: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Create a textured RGB image and a centered 60x60 product mask (large core, small band)."""
    rng = np.random.default_rng(42)
    rgb = rng.integers(20, 235, size=(h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[30:90, 30:90] = 255
    return rgb, mask


# ---------------------------------------------------------------------------
# Architectural invariants
# ---------------------------------------------------------------------------


def test_verify_does_not_import_compose() -> None:
    """Transitive AST test: core/verify.py must never reach compose through any import chain (Rule 4)."""
    src_root = Path(__file__).resolve().parent.parent / "src"

    def _module_to_path(mod_name: str) -> Path | None:
        rel = Path(*mod_name.split("."))
        py_file = src_root / rel.with_suffix(".py")
        if py_file.is_file():
            return py_file
        pkg_init = src_root / rel / "__init__.py"
        if pkg_init.is_file():
            return pkg_init
        return None

    visited: set[str] = set()
    queue: list[str] = ["editproof.core.verify"]

    while queue:
        current = queue.pop()
        if current in visited:
            continue
        visited.add(current)

        mod_path = _module_to_path(current)
        if mod_path is None:
            continue

        tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "compose" not in alias.name.lower(), (
                        f"Forbidden transitive import {alias.name} from {current}"
                    )
                    if alias.name.startswith("editproof"):
                        queue.append(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "compose" not in mod.lower(), (
                    f"Forbidden transitive from-import {mod} in {current}"
                )
                for alias in node.names:
                    assert "compose" not in alias.name.lower(), (
                        f"Forbidden transitive imported name {alias.name} in {current}"
                    )
                    if mod.startswith("editproof"):
                        queue.append(mod)
                        submod = f"{mod}.{alias.name}"
                        if _module_to_path(submod) is not None:
                            queue.append(submod)


# ---------------------------------------------------------------------------
# Canonical image tests (§6.1, A.9)
# ---------------------------------------------------------------------------


def test_canonical_decodes_rgb_and_hashes_deterministically() -> None:
    rgb, _ = _make_sample_scene(64, 64)
    png_bytes = encode_rgb_png(rgb)
    c1 = canonicalize_image(png_bytes)
    c2 = canonicalize_image(png_bytes)
    assert c1.width == 64 and c1.height == 64
    assert c1.canonical_sha256 == c2.canonical_sha256
    assert c1.upload_sha256 == c2.upload_sha256
    assert np.array_equal(c1.rgb, rgb)


def test_canonical_rejects_rgba_transparency() -> None:
    img = Image.new("RGBA", (32, 32), (100, 120, 140, 200))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    with pytest.raises(EditProofError) as exc_info:
        canonicalize_image(buf.getvalue())
    assert exc_info.value.code == "UNSUPPORTED_IMAGE"


def test_canonical_rejects_animated_gif() -> None:
    f1 = Image.new("RGB", (16, 16), (255, 0, 0))
    f2 = Image.new("RGB", (16, 16), (0, 255, 0))
    buf = io.BytesIO()
    f1.save(buf, format="GIF", save_all=True, append_images=[f2], loop=0)
    with pytest.raises(EditProofError) as exc_info:
        canonicalize_image(buf.getvalue())
    assert exc_info.value.code == "UNSUPPORTED_IMAGE"


def test_canonical_rejects_oversize_without_resizing() -> None:
    img = Image.new("RGB", (100, 50), (10, 20, 30))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    with pytest.raises(EditProofError) as exc_info:
        canonicalize_image(buf.getvalue(), max_long_side=64)
    assert exc_info.value.code == "UNSUPPORTED_IMAGE"


def test_canonical_applies_exif_orientation_once() -> None:
    # 20x10 image with EXIF orientation 6 (90 deg CW -> becomes 10x20)
    img = Image.new("RGB", (20, 10), (10, 20, 30))
    exif = img.getexif()
    exif[274] = 6
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    canon = canonicalize_image(buf.getvalue())
    assert (canon.width, canon.height) == (10, 20)
    assert any("exif_transpose" in c for c in canon.conversions)


# ---------------------------------------------------------------------------
# Morphology & Zone tests (A.2, A.3, A.5)
# ---------------------------------------------------------------------------


def test_canonical_rejects_oversize_from_header_without_decoding() -> None:
    # Build a valid PNG header claiming 5000x5000 with truncated/corrupt IDAT;
    # header check must reject as UNSUPPORTED_IMAGE before attempting pixel decode.
    import struct
    import zlib

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 5000, 5000, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", b"not-valid-zlib") + _chunk(b"IEND", b"")
    with pytest.raises(EditProofError) as exc_info:
        canonicalize_image(png)
    assert exc_info.value.code == "UNSUPPORTED_IMAGE"


def test_canonical_rejects_16bit_png() -> None:
    import struct
    import zlib

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 2, 2, 16, 2, 0, 0, 0)
    raw_scanlines = b"\x00" + b"\x80\x00" * 6 + b"\x00" + b"\x80\x00" * 6
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw_scanlines))
        + _chunk(b"IEND", b"")
    )
    with pytest.raises(EditProofError) as exc_info:
        canonicalize_image(png)
    assert exc_info.value.code == "UNSUPPORTED_IMAGE"


def test_A2_radii_formula() -> None:
    # Exact integer half-up: r_core = max(2, (3*s + 500)//1000), r_band = max(3, (4*s + 500)//1000)
    assert compute_radii(200, 200) == (2, 3)
    assert compute_radii(500, 500) == (2, 3)
    assert compute_radii(1000, 1500) == (3, 4)
    assert compute_radii(1500, 2000) == (5, 6)
    assert compute_radii(2000, 3000) == (6, 8)
    assert compute_radii(2500, 2500) == (8, 10)
    assert compute_radii(3500, 4000) == (11, 14)
    # thin_min_px = max(25, (H*W*2 + 50000)//100000)
    assert compute_thin_min_px(100, 100) == 25
    assert compute_thin_min_px(2000, 1000) == 40
    assert compute_thin_min_px(1500, 1500) == 45


def test_A2_empty_core_sets_opening_empty_and_rejects() -> None:
    rgb = np.full((80, 80, 3), 100, dtype=np.uint8)
    # 3px-wide strip with r_core = 2 -> erosion yields empty core
    mask = np.zeros((80, 80), dtype=np.uint8)
    mask[20:60, 38:41] = 255
    zones = compute_zones(mask)
    assert zones.area_M > 0
    assert zones.area_C == 0
    assert int(zones.opening.sum()) == 0
    assert not np.any(zones.opening & (~zones.M))

    placement = Placement(canvas=(80, 80), offset=(0, 0))
    cand_png = encode_rgb_png(rgb)
    res = verify_candidate_bytes(rgb, zones, cand_png, placement, (255, 255, 255))
    assert res.verdict == "Reject"
    core_empty_finding = next(c for c in res.checks if c.check == "core_non_empty")
    assert core_empty_finding.result == "Reject"
    assert core_empty_finding.measured["opening_area"] == 0


def test_A2_empty_mask_rejects() -> None:
    rgb = np.full((64, 64, 3), 50, dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    zones = compute_zones(mask)
    assert zones.area_M == 0
    assert zones.area_C == 0
    assert int(zones.opening.sum()) == 0

    placement = Placement(canvas=(64, 64), offset=(0, 0))
    res = verify_candidate_bytes(rgb, zones, encode_rgb_png(rgb), placement, (255, 255, 255))
    assert res.verdict == "Reject"
    assert next(c for c in res.checks if c.check == "mask_non_empty").result == "Reject"


def test_A2_opening_subset_of_M_300_random_masks() -> None:
    """Proposal A.2 unit test: opening ⊆ M must hold on 300 random masks (including empty-core)."""
    rng = np.random.default_rng(20261211)
    empty_core_seen = 0
    non_empty_core_seen = 0

    for i in range(300):
        h = int(rng.integers(16, 96))
        w = int(rng.integers(16, 96))
        mode = i % 5
        if mode == 0:
            # Sparse random pixels (often empty core)
            m = (rng.random((h, w)) < 0.15).astype(np.uint8) * 255
        elif mode == 1:
            # Dense random pixels
            m = (rng.random((h, w)) < 0.80).astype(np.uint8) * 255
        elif mode == 2:
            # Random rectangle (may touch border)
            m = np.zeros((h, w), dtype=np.uint8)
            y0, y1 = sorted(rng.integers(0, h + 1, size=2).tolist())
            x0, x1 = sorted(rng.integers(0, w + 1, size=2).tolist())
            m[y0:y1, x0:x1] = 255
        elif mode == 3:
            # All-zero or all-one edge cases
            m = np.full((h, w), 255 if (i % 2 == 0) else 0, dtype=np.uint8)
        else:
            # Soft gradient values around 128
            m = rng.integers(0, 256, size=(h, w), dtype=np.uint8)

        zones = compute_zones(m)
        assert not np.any(zones.opening & (~zones.M)), f"opening not subset of M on mask #{i}"
        if zones.area_C == 0:
            assert int(zones.opening.sum()) == 0
            empty_core_seen += 1
        else:
            non_empty_core_seen += 1

    assert empty_core_seen > 0
    assert non_empty_core_seen > 0


def test_A2_zero_padding_treats_border_as_background() -> None:
    # Full-frame mask: border pixels must be eroded out of core C by r_core
    mask = np.full((40, 40), 255, dtype=np.uint8)
    zones = compute_zones(mask)
    assert zones.r_core_px == 2
    assert not zones.C[0, 20]
    assert not zones.C[1, 20]
    assert zones.C[2, 20]


def test_A3_attached_thin_strap_detected_in_opening_residue() -> None:
    # Bag body (60x60) + attached 3px-wide strap (length 30 -> 90 px >= thin_min_px=25)
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[50:110, 30:90] = 255
    mask[20:50, 58:61] = 255  # attached strap
    zones = compute_zones(mask)
    assert zones.area_C > 0
    assert len(zones.thin_regions) >= 1
    assert any(r.area_px >= 25 for r in zones.thin_regions)

    findings = evaluate_mask_and_zones(zones)
    disc = next(f for f in findings if f.check == "thin_regions_disclosure")
    assert disc.result == "Pass"
    assert "not covered by the exact-equality guarantee" in disc.limitation


def test_A5_tiny_core_and_oversized_band_trigger_review() -> None:
    # 7x40 thin bar: r_core=2 gives core width ~3 (<50% of M) and large band (>50% of M)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[30:70, 46:53] = 255
    zones = compute_zones(mask)
    assert zones.area_C > 0
    findings = evaluate_mask_and_zones(zones)
    assert aggregate_verdict(findings) == "Review"


# ---------------------------------------------------------------------------
# Placement & Geometry tests (A.8)
# ---------------------------------------------------------------------------


def test_A8_normalize_placement_and_reject_non_int() -> None:
    p = normalize_placement(100, 80, translate=(5, -3), crop=(10, 10, 90, 70), pad=(4, 6, 4, 6))
    assert p.canvas == (88, 72)
    assert p.offset == (-1, -7)

    with pytest.raises(EditProofError):
        normalize_placement(100, 80, translate=(1.5, 0))  # type: ignore[arg-type]
    with pytest.raises(EditProofError):
        normalize_placement(100, 80, translate=(True, 0))


@given(
    w=st.integers(min_value=20, max_value=80),
    h=st.integers(min_value=20, max_value=80),
    tx=st.integers(min_value=-15, max_value=15),
    ty=st.integers(min_value=-15, max_value=15),
    pad_l=st.integers(min_value=0, max_value=10),
    pad_t=st.integers(min_value=0, max_value=10),
    pad_r=st.integers(min_value=0, max_value=10),
    pad_b=st.integers(min_value=0, max_value=10),
)
@settings(max_examples=50)
def test_A8_containment_matches_pixel_coordinate_check(
    w: int, h: int, tx: int, ty: int, pad_l: int, pad_t: int, pad_r: int, pad_b: int
) -> None:
    D = np.zeros((h, w), dtype=np.bool_)
    D[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4] = True
    placement = normalize_placement(w, h, translate=(tx, ty), pad=(pad_l, pad_t, pad_r, pad_b))
    res = check_d_containment(D, placement)

    ys, xs = np.nonzero(D)
    w_out, h_out = placement.canvas
    dx, dy = placement.offset
    in_bounds = (xs + dx >= 0) & (xs + dx < w_out) & (ys + dy >= 0) & (ys + dy < h_out)
    expected_dropped = int(np.count_nonzero(~in_bounds))
    assert res.dropped_d_pixels == expected_dropped
    assert res.is_contained == (expected_dropped == 0)


# ---------------------------------------------------------------------------
# Compositing arithmetic tests (§6.2)
# ---------------------------------------------------------------------------


def test_compositing_extremes_no_overflow() -> None:
    vals = [0, 1, 127, 128, 254, 255]
    for bg_val in (0, 128, 255):
        src = np.zeros((len(vals), len(vals), 3), dtype=np.uint8)
        alpha = np.zeros((len(vals), len(vals)), dtype=np.uint8)
        for i, s in enumerate(vals):
            for j, a in enumerate(vals):
                src[i, j] = (s, s, s)
                alpha[i, j] = a
        out = composite_pixels(src, alpha, (bg_val, bg_val, bg_val))
        for i, s in enumerate(vals):
            for j, a in enumerate(vals):
                expected = (a * s + (255 - a) * bg_val + 127) // 255
                assert int(out[i, j, 0]) == expected


@given(
    a=st.integers(min_value=0, max_value=255),
    sr=st.integers(min_value=0, max_value=255),
    sg=st.integers(min_value=0, max_value=255),
    sb=st.integers(min_value=0, max_value=255),
    br=st.integers(min_value=0, max_value=255),
    bg=st.integers(min_value=0, max_value=255),
    bb=st.integers(min_value=0, max_value=255),
)
@settings(max_examples=100)
def test_compositing_matches_exact_integer_formula(
    a: int, sr: int, sg: int, sb: int, br: int, bg: int, bb: int
) -> None:
    src = np.array([[[sr, sg, sb]]], dtype=np.uint8)
    alpha = np.array([[a]], dtype=np.uint8)
    out = composite_pixels(src, alpha, (br, bg, bb))
    assert int(out[0, 0, 0]) == (a * sr + (255 - a) * br + 127) // 255
    assert int(out[0, 0, 1]) == (a * sg + (255 - a) * bg + 127) // 255
    assert int(out[0, 0, 2]) == (a * sb + (255 - a) * bb + 127) // 255


# ---------------------------------------------------------------------------
# End-to-end M1 verification tests (core equality, background, containment, format)
# ---------------------------------------------------------------------------


def test_valid_background_swap_passes() -> None:
    rgb, mask = _make_sample_scene()
    zones = compute_zones(mask)
    placement = normalize_placement(120, 120)
    cand = compose_candidate(rgb, zones, placement, (255, 255, 255))

    res = verify_candidate_bytes(rgb, zones, cand.png_bytes, placement, (255, 255, 255))
    assert res.verdict == "Pass"
    assert res.config_version == CONFIG_VERSION
    assert res.verified_output_sha256 == cand.output_sha256
    for finding in res.checks:
        assert finding.method
        assert finding.limitation
        assert isinstance(finding.measured, dict)
        assert isinstance(finding.threshold, dict)


def test_valid_translation_crop_and_padding_pass() -> None:
    rgb, mask = _make_sample_scene()
    zones = compute_zones(mask)

    # 1. Translation keeping D inside canvas
    p_trans = normalize_placement(120, 120, translate=(10, -10))
    c_trans = compose_candidate(rgb, zones, p_trans, (240, 240, 240))
    assert verify_candidate_bytes(rgb, zones, c_trans.png_bytes, p_trans, (240, 240, 240)).verdict == "Pass"

    # 2. Background-only crop strictly outside D (M is [30..90], r_band=3 -> D is [27..93])
    p_crop = normalize_placement(120, 120, crop=(15, 15, 105, 105))
    c_crop = compose_candidate(rgb, zones, p_crop, (255, 255, 255))
    assert verify_candidate_bytes(rgb, zones, c_crop.png_bytes, p_crop, (255, 255, 255)).verdict == "Pass"

    # 3. Padding
    p_pad = normalize_placement(120, 120, pad=(20, 15, 20, 15))
    c_pad = compose_candidate(rgb, zones, p_pad, (250, 250, 250))
    assert verify_candidate_bytes(rgb, zones, c_pad.png_bytes, p_pad, (250, 250, 250)).verdict == "Pass"


def test_one_core_pixel_changed_rejects() -> None:
    rgb, mask = _make_sample_scene()
    zones = compute_zones(mask)
    placement = normalize_placement(120, 120)
    cand = compose_candidate(rgb, zones, placement, (255, 255, 255))

    tampered = cand.output_rgb.copy()
    cy, cx = np.argwhere(zones.C)[0]
    tampered[cy, cx, 0] = np.uint8((int(tampered[cy, cx, 0]) + 1) % 256)

    res = verify_candidate_bytes(rgb, zones, encode_rgb_png(tampered), placement, (255, 255, 255))
    assert res.verdict == "Reject"
    core_check = next(c for c in res.checks if c.check == "core_exact_equality")
    assert core_check.result == "Reject"
    assert core_check.measured["mismatched_pixels"] == 1
    assert core_check.measured["max_channel_diff"] == 1


def test_one_background_pixel_changed_rejects() -> None:
    rgb, mask = _make_sample_scene()
    zones = compute_zones(mask)
    placement = normalize_placement(120, 120)
    cand = compose_candidate(rgb, zones, placement, (255, 255, 255))

    tampered = cand.output_rgb.copy()
    by, bx = np.argwhere(zones.background)[0]
    tampered[by, bx] = np.array([254, 255, 255], dtype=np.uint8)

    res = verify_candidate_bytes(rgb, zones, encode_rgb_png(tampered), placement, (255, 255, 255))
    assert res.verdict == "Reject"
    bg_check = next(c for c in res.checks if c.check == "background_exact_colour")
    assert bg_check.result == "Reject"
    assert bg_check.measured["mismatched_pixels"] == 1


def test_crop_cutting_through_D_rejects() -> None:
    rgb, mask = _make_sample_scene()
    zones = compute_zones(mask)
    # D spans [27..93]; cropping at x=35 cuts right through D and M
    bad_placement = normalize_placement(120, 120, crop=(35, 0, 120, 120))
    dummy_cand = np.full((120, 85, 3), 255, dtype=np.uint8)

    res = verify_candidate_bytes(
        rgb, zones, encode_rgb_png(dummy_cand), bad_placement, (255, 255, 255)
    )
    assert res.verdict == "Reject"
    cont_check = next(c for c in res.checks if c.check == "d_containment")
    assert cont_check.result == "Reject"
    assert cont_check.measured["dropped_d_pixels"] > 0


def test_jpeg_supplied_as_candidate_rejects() -> None:
    rgb, mask = _make_sample_scene()
    zones = compute_zones(mask)
    placement = normalize_placement(120, 120)
    cand = compose_candidate(rgb, zones, placement, (255, 255, 255))

    buf = io.BytesIO()
    Image.fromarray(cand.output_rgb, mode="RGB").save(buf, format="JPEG", quality=95)
    res = verify_candidate_bytes(rgb, zones, buf.getvalue(), placement, (255, 255, 255))
    assert res.verdict == "Reject"
    fmt_check = next(c for c in res.checks if c.check == "candidate_format")
    assert fmt_check.result == "Reject"
