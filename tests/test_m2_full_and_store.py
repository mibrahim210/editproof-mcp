"""M2 unit tests: band recomputation, A.3/A.4 opacity, A.7 uncertainty, B.2 fallback, store, approval, verify_artifact, report."""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from editproof.config import CONFIG_VERSION
from editproof.core.canonical import canonicalize_image, encode_rgb_png, sha256_bytes
from editproof.core.compose import compose_candidate
from editproof.core.placement import normalize_placement
from editproof.core.policy import evaluate_mask_and_zones
from editproof.core.report import build_report_data, render_report_json, render_report_markdown
from editproof.core.types import EditProofError
from editproof.core.verify import verify_artifact, verify_candidate_bytes
from editproof.core.zones import compute_zones
from editproof.store import Store


def _make_bag_with_attached_strap() -> tuple[np.ndarray, np.ndarray]:
    """120x120 textured scene with a 60x60 bag body + attached 3px-wide strap (90px thin region)."""
    rng = np.random.default_rng(123)
    rgb = rng.integers(30, 220, size=(120, 120, 3), dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[50:110, 30:90] = 255  # body (has large core)
    mask[20:50, 58:61] = 255   # attached 3x30 strap (thin region, 90 px >= 25)
    return rgb, mask


def _encode_gray_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Band recomputation & B.2 binary-alpha fallback
# ---------------------------------------------------------------------------


def test_soft_alpha_valid_band_recomputation_passes() -> None:
    rgb, mask = _make_bag_with_attached_strap()
    zones = compute_zones(mask)
    placement = normalize_placement(120, 120)

    # Valid soft alpha: 255 in M (so no low-alpha in M), 128 in outer band (D \ M), 0 outside D
    alpha = np.zeros((120, 120), dtype=np.uint8)
    alpha[zones.M] = 255
    alpha[zones.D & (~zones.M)] = 128
    cand = compose_candidate(rgb, zones, placement, (255, 255, 255), alpha=alpha)

    res = verify_candidate_bytes(
        rgb,
        zones,
        cand.png_bytes,
        placement,
        (255, 255, 255),
        alpha_png_bytes=_encode_gray_png(alpha),
    )
    assert res.verdict == "Pass"
    band_chk = next(c for c in res.checks if c.check == "band_recomputation")
    assert band_chk.result == "Pass"
    assert band_chk.measured["mismatched_pixels"] == 0


def test_band_recomputation_mismatch_rejects() -> None:
    rgb, mask = _make_bag_with_attached_strap()
    zones = compute_zones(mask)
    placement = normalize_placement(120, 120)
    cand = compose_candidate(rgb, zones, placement, (255, 255, 255))

    tampered = cand.output_rgb.copy()
    by, bx = np.argwhere(zones.band)[0]
    tampered[by, bx, 0] = np.uint8((int(tampered[by, bx, 0]) + 5) % 256)

    res = verify_candidate_bytes(
        rgb, zones, encode_rgb_png(tampered), placement, (255, 255, 255), alpha=cand.alpha
    )
    assert res.verdict == "Reject"
    band_chk = next(c for c in res.checks if c.check == "band_recomputation")
    assert band_chk.result == "Reject"
    assert band_chk.measured["mismatched_pixels"] == 1


def test_B2_soft_edges_without_alpha_png_rejects() -> None:
    """Tech Stack §8: External candidate with soft edges and no alpha_png -> Reject (undeclared operation)."""
    rgb, mask = _make_bag_with_attached_strap()
    zones = compute_zones(mask)
    placement = normalize_placement(120, 120)

    # Compose with soft outer edge (alpha=128 in D \ M)
    soft_alpha = np.zeros((120, 120), dtype=np.uint8)
    soft_alpha[zones.M] = 255
    soft_alpha[zones.D & (~zones.M)] = 128
    cand = compose_candidate(rgb, zones, placement, (255, 255, 255), alpha=soft_alpha)

    # Verify WITHOUT supplying alpha or alpha_png -> B.2 assumes binary alpha -> Reject
    res = verify_candidate_bytes(rgb, zones, cand.png_bytes, placement, (255, 255, 255))
    assert res.verdict == "Reject"
    band_chk = next(c for c in res.checks if c.check == "band_recomputation")
    assert band_chk.result == "Reject"
    assert band_chk.measured["alpha_source"] == "binary_fallback_B2"


# ---------------------------------------------------------------------------
# A.4 Opacity checks & recomputation-only baseline gap
# ---------------------------------------------------------------------------


def test_A4_thin_region_zero_alpha_rejects() -> None:
    """Tech Stack §8: Alpha zeroes > 25% of an attached strap (thin region) -> Reject."""
    rgb, mask = _make_bag_with_attached_strap()
    zones = compute_zones(mask)
    assert len(zones.thin_regions) >= 1
    placement = normalize_placement(120, 120)

    alpha = np.where(zones.M, np.uint8(255), np.uint8(0)).astype(np.uint8)
    # Zero out > 25% (e.g., 50%) of the first thin region
    thin_coords = np.argwhere(zones.thin_label_map == 1)
    for y, x in thin_coords[: len(thin_coords) // 2]:
        alpha[y, x] = 0

    cand = compose_candidate(rgb, zones, placement, (255, 255, 255), alpha=alpha)
    res = verify_candidate_bytes(rgb, zones, cand.png_bytes, placement, (255, 255, 255), alpha=alpha)

    assert res.verdict == "Reject"
    assert next(c for c in res.checks if c.check == "band_recomputation").result == "Pass"
    assert next(c for c in res.checks if c.check == "A4_zero_alpha_removal").result == "Reject"


def test_A4_thin_region_low_alpha_review_and_recomputation_baseline_passes() -> None:
    """Tech Stack §8: Alpha fades 10-25% of a thin region -> Review; recomputation-only passes (shows gap)."""
    rgb, mask = _make_bag_with_attached_strap()
    zones = compute_zones(mask)
    placement = normalize_placement(120, 120)

    alpha = np.where(zones.M, np.uint8(255), np.uint8(0)).astype(np.uint8)
    # Fade 20% of the strap to alpha=64 (< 128, != 0)
    thin_coords = np.argwhere(zones.thin_label_map == 1)
    fade_n = max(1, int(len(thin_coords) * 0.20))
    for y, x in thin_coords[:fade_n]:
        alpha[y, x] = 64

    cand = compose_candidate(rgb, zones, placement, (255, 255, 255), alpha=alpha)
    res = verify_candidate_bytes(rgb, zones, cand.png_bytes, placement, (255, 255, 255), alpha=alpha)

    # Full zone-aware verifier catches the faded strap -> Review
    assert res.verdict == "Review"
    assert next(c for c in res.checks if c.check == "A4_thin_low_alpha").result == "Review"
    assert next(c for c in res.checks if c.check == "A4_zero_alpha_removal").result == "Pass"

    # Recomputation-only baseline (core + band + background only) would Pass!
    recompute_checks = [
        c
        for c in res.checks
        if c.check in ("core_exact_equality", "band_recomputation", "background_exact_colour")
    ]
    assert all(c.result == "Pass" for c in recompute_checks)


def test_A4_global_m_low_alpha_review() -> None:
    """A.4: alpha < 128 on > 2% of all pixels of M -> Review."""
    rgb = np.full((120, 120, 3), 100, dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[30:90, 30:90] = 255  # 3600 px in M; band inside M = M \ C has ~464 px (~12.9% of M)
    zones = compute_zones(mask)
    placement = normalize_placement(120, 120)

    alpha = np.where(zones.M, np.uint8(255), np.uint8(0)).astype(np.uint8)
    # Fade 150 pixels inside M \ C (> 2% of 3600 = 72) to alpha=80
    inner_band_coords = np.argwhere(zones.M & (~zones.C))
    for y, x in inner_band_coords[:150]:
        alpha[y, x] = 80

    cand = compose_candidate(rgb, zones, placement, (255, 255, 255), alpha=alpha)
    res = verify_candidate_bytes(rgb, zones, cand.png_bytes, placement, (255, 255, 255), alpha=alpha)
    assert res.verdict == "Review"
    assert next(c for c in res.checks if c.check == "A4_mask_low_alpha").result == "Review"


def test_A4_alpha_zone_contract_violation_rejects() -> None:
    """A.4: alpha != 255 in C or alpha != 0 outside D -> Reject."""
    rgb, mask = _make_bag_with_attached_strap()
    zones = compute_zones(mask)
    placement = normalize_placement(120, 120)

    alpha = np.where(zones.M, np.uint8(255), np.uint8(0)).astype(np.uint8)
    cy, cx = np.argwhere(zones.C)[0]
    alpha[cy, cx] = 200  # contract violation inside core C

    cand = compose_candidate(rgb, zones, placement, (255, 255, 255), alpha=alpha)
    res = verify_candidate_bytes(rgb, zones, cand.png_bytes, placement, (255, 255, 255), alpha=alpha)
    assert res.verdict == "Reject"
    assert next(c for c in res.checks if c.check == "alpha_zone_contract").result == "Reject"


# ---------------------------------------------------------------------------
# A.7 Segmentation uncertainty flag
# ---------------------------------------------------------------------------


def test_A7_segmentation_uncertainty_review() -> None:
    """A.7: > 15% of pixels in D with 64 <= soft_mask <= 192 -> Review."""
    rgb = np.full((120, 120, 3), 100, dtype=np.uint8)
    # Soft mask: 160 inside 60x60 (binarises to M since >= 128, and lies in [64, 192]!)
    soft_mask = np.zeros((120, 120), dtype=np.uint8)
    soft_mask[30:90, 30:90] = 160
    zones = compute_zones(soft_mask)
    placement = normalize_placement(120, 120)
    cand = compose_candidate(rgb, zones, placement, (255, 255, 255))

    res = verify_candidate_bytes(
        rgb, zones, cand.png_bytes, placement, (255, 255, 255), soft_mask=soft_mask
    )
    assert res.verdict == "Review"
    unc_chk = next(c for c in res.checks if c.check == "A7_segmentation_uncertainty")
    assert unc_chk.result == "Review"
    assert unc_chk.measured["uncertain_fraction"] > 0.15


# ---------------------------------------------------------------------------
# Store, Attempt Limit, Workspace Isolation, Approval Binding, verify_artifact, Report
# ---------------------------------------------------------------------------


def _register_scene_in_store(store: Store, workspace_id: str = "default") -> tuple[str, str, np.ndarray, object]:
    rgb, mask = _make_bag_with_attached_strap()
    canon = canonicalize_image(encode_rgb_png(rgb))
    img_rec = store.save_image(
        workspace_id=workspace_id,
        role="main",
        upload_sha256=canon.upload_sha256,
        canonical_sha256=canon.canonical_sha256,
        width=canon.width,
        height=canon.height,
        conversions=canon.conversions,
        canonical_png_bytes=canon.png_bytes,
    )
    mask_png = _encode_gray_png(mask)
    msk_rec = store.save_mask(
        workspace_id=workspace_id,
        image_id=img_rec["id"],
        source="agent",
        model="agent-supplied",
        weights_sha256="none",
        mask_sha256=sha256_bytes(mask_png),
        uncertain_fraction=0.0,
        scale={"sx": 1.0, "sy": 1.0},
        mask_png_bytes=mask_png,
    )
    zones = compute_zones(mask)
    z_findings = evaluate_mask_and_zones(zones)
    zon_rec = store.save_zones(
        workspace_id=workspace_id,
        image_id=img_rec["id"],
        mask_id=msk_rec["id"],
        config_version=zones.config_version,
        r_core=zones.r_core_px,
        r_band=zones.r_band_px,
        areas={"M": zones.area_M, "C": zones.area_C, "band": zones.area_band},
        hashes={"core": zones.hash_core, "band": zones.hash_band, "background": zones.hash_background},
        thin_regions=[r.model_dump() for r in zones.thin_regions],
        findings=z_findings,
    )
    return img_rec["id"], zon_rec["id"], rgb, zones


def test_store_wal_mode_and_workspace_isolation(tmp_path: Path) -> None:
    """Tech Stack §8: Workspace B requests workspace A's image -> Not found; WAL mode enabled."""
    store = Store(tmp_path / "data")
    with sqlite3.connect(str(store.sqlite_path)) as conn:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert mode.lower() == "wal"

    img_id, _, _, _ = _register_scene_in_store(store, workspace_id="ws_a")
    assert store.get_image(img_id, workspace_id="ws_a")["id"] == img_id

    with pytest.raises(EditProofError) as exc_info:
        store.get_image(img_id, workspace_id="ws_b")
    assert exc_info.value.code == "INVALID_INPUT"


def test_A9_third_candidate_raises_attempt_limit(tmp_path: Path) -> None:
    """Tech Stack §8: Re-verifying same candidate is idempotent; 3rd distinct candidate -> ATTEMPT_LIMIT."""
    store = Store(tmp_path / "data")
    img_id, zon_id, rgb, zones = _register_scene_in_store(store)
    placement = normalize_placement(120, 120)

    # Attempt 1
    cand1 = compose_candidate(rgb, zones, placement, (255, 255, 255))
    c1_rec = store.save_candidate(
        image_id=img_id,
        zones_id=zon_id,
        placement=placement.model_dump(),
        background_rgb=(255, 255, 255),
        candidate_png_bytes=cand1.png_bytes,
        output_sha256=cand1.output_sha256,
        file_sha256=cand1.file_sha256,
        alpha_png_bytes=_encode_gray_png(cand1.alpha),
        alpha_sha256=cand1.alpha_sha256,
    )
    ver1 = verify_candidate_bytes(rgb, zones, cand1.png_bytes, placement, (255, 255, 255), alpha=cand1.alpha)
    v1_rec = store.record_verification(
        candidate_id=c1_rec["id"],
        image_id=img_id,
        zones_id=zon_id,
        verdict=ver1.verdict,
        checks=ver1.checks,
        config_version=ver1.config_version,
        verified_output_sha256=ver1.verified_output_sha256,
    )
    assert v1_rec["attempt"] == 1

    # Re-verifying the same candidate_id is idempotent and does NOT consume attempt 2
    v1_again = store.record_verification(
        candidate_id=c1_rec["id"],
        image_id=img_id,
        zones_id=zon_id,
        verdict=ver1.verdict,
        checks=ver1.checks,
        config_version=ver1.config_version,
        verified_output_sha256=ver1.verified_output_sha256,
    )
    assert v1_again["id"] == v1_rec["id"]
    assert v1_again["attempt"] == 1

    # Attempt 2 (distinct output bytes)
    cand2 = compose_candidate(rgb, zones, placement, (250, 250, 250))
    c2_rec = store.save_candidate(
        image_id=img_id,
        zones_id=zon_id,
        placement=placement.model_dump(),
        background_rgb=(250, 250, 250),
        candidate_png_bytes=cand2.png_bytes,
        output_sha256=cand2.output_sha256,
        file_sha256=cand2.file_sha256,
        alpha_png_bytes=_encode_gray_png(cand2.alpha),
        alpha_sha256=cand2.alpha_sha256,
    )
    ver2 = verify_candidate_bytes(rgb, zones, cand2.png_bytes, placement, (250, 250, 250), alpha=cand2.alpha)
    v2_rec = store.record_verification(
        candidate_id=c2_rec["id"],
        image_id=img_id,
        zones_id=zon_id,
        verdict=ver2.verdict,
        checks=ver2.checks,
        config_version=ver2.config_version,
        verified_output_sha256=ver2.verified_output_sha256,
    )
    assert v2_rec["attempt"] == 2

    # 3rd distinct evaluated candidate must raise ATTEMPT_LIMIT
    cand3 = compose_candidate(rgb, zones, placement, (240, 240, 240))
    c3_rec = store.save_candidate(
        image_id=img_id,
        zones_id=zon_id,
        placement=placement.model_dump(),
        background_rgb=(240, 240, 240),
        candidate_png_bytes=cand3.png_bytes,
        output_sha256=cand3.output_sha256,
        file_sha256=cand3.file_sha256,
        alpha_png_bytes=_encode_gray_png(cand3.alpha),
        alpha_sha256=cand3.alpha_sha256,
    )
    ver3 = verify_candidate_bytes(rgb, zones, cand3.png_bytes, placement, (240, 240, 240), alpha=cand3.alpha)
    with pytest.raises(EditProofError) as exc_info:
        store.record_verification(
            candidate_id=c3_rec["id"],
            image_id=img_id,
            zones_id=zon_id,
            verdict=ver3.verdict,
            checks=ver3.checks,
            config_version=ver3.config_version,
            verified_output_sha256=ver3.verified_output_sha256,
        )
    assert exc_info.value.code == "ATTEMPT_LIMIT"


def test_approval_binding_verify_artifact_and_report(tmp_path: Path) -> None:
    """Tech Stack §8: Approval refused unless Pass; tampered PNG -> STALE_ARTIFACT; §10 report."""
    store = Store(tmp_path / "data")
    img_id, zon_id, rgb, zones = _register_scene_in_store(store)
    placement = normalize_placement(120, 120)

    # Attempt 1: Reject (tampered core) -> approve must fail with NOT_PASSED
    cand1 = compose_candidate(rgb, zones, placement, (255, 255, 255))
    bad_rgb = cand1.output_rgb.copy()
    cy, cx = np.argwhere(zones.C)[0]
    bad_rgb[cy, cx, 0] = np.uint8((int(bad_rgb[cy, cx, 0]) + 10) % 256)
    bad_png = encode_rgb_png(bad_rgb)
    c1_rec = store.save_candidate(
        image_id=img_id,
        zones_id=zon_id,
        placement=placement.model_dump(),
        background_rgb=(255, 255, 255),
        candidate_png_bytes=bad_png,
        output_sha256=None,
        file_sha256=sha256_bytes(bad_png),
    )
    ver1 = verify_candidate_bytes(rgb, zones, bad_png, placement, (255, 255, 255))
    assert ver1.verdict == "Reject"
    v1_rec = store.record_verification(
        candidate_id=c1_rec["id"],
        image_id=img_id,
        zones_id=zon_id,
        verdict=ver1.verdict,
        checks=ver1.checks,
        config_version=ver1.config_version,
        verified_output_sha256=ver1.verified_output_sha256,
    )
    with pytest.raises(EditProofError) as exc_info:
        store.create_approval(verification_id=v1_rec["id"], reviewer="merchant-alice")
    assert exc_info.value.code == "NOT_PASSED"

    # Attempt 2: Valid Pass -> approve succeeds
    cand2 = compose_candidate(rgb, zones, placement, (255, 255, 255))
    c2_rec = store.save_candidate(
        image_id=img_id,
        zones_id=zon_id,
        placement=placement.model_dump(),
        background_rgb=(255, 255, 255),
        candidate_png_bytes=cand2.png_bytes,
        output_sha256=cand2.output_sha256,
        file_sha256=cand2.file_sha256,
        alpha_png_bytes=_encode_gray_png(cand2.alpha),
        alpha_sha256=cand2.alpha_sha256,
    )
    ver2 = verify_candidate_bytes(rgb, zones, cand2.png_bytes, placement, (255, 255, 255), alpha=cand2.alpha)
    assert ver2.verdict == "Pass"
    v2_rec = store.record_verification(
        candidate_id=c2_rec["id"],
        image_id=img_id,
        zones_id=zon_id,
        verdict=ver2.verdict,
        checks=ver2.checks,
        config_version=ver2.config_version,
        verified_output_sha256=ver2.verified_output_sha256,
    )
    appr = store.create_approval(verification_id=v2_rec["id"], reviewer="merchant-alice")
    assert appr.output_sha256 == cand2.output_sha256

    # verify_artifact on exact exported PNG -> Match
    ok_check = store.verify_approved_artifact(
        approval_id=appr.approval_id, presented_png_bytes=cand2.png_bytes
    )
    assert ok_check.result == "Match"
    assert ok_check.presented_canonical_sha256 == appr.output_sha256

    # Modify 1 pixel of exported PNG -> verify_artifact returns STALE_ARTIFACT
    tampered = cand2.output_rgb.copy()
    tampered[0, 0, 0] = np.uint8((int(tampered[0, 0, 0]) + 1) % 256)
    stale_check = store.verify_approved_artifact(
        approval_id=appr.approval_id, presented_png_bytes=encode_rgb_png(tampered)
    )
    assert stale_check.result == "STALE_ARTIFACT"
    assert stale_check.presented_canonical_sha256 != appr.output_sha256

    # Direct verify_artifact with corrupt bytes -> STALE_ARTIFACT
    assert verify_artifact(appr.output_sha256, b"not-a-png").result == "STALE_ARTIFACT"

    # Build JSON & Markdown reports (§10)
    report = build_report_data(store, approval_id=appr.approval_id)
    json_bytes, json_sha = render_report_json(report)
    md_bytes, md_sha = render_report_markdown(report)
    assert len(json_sha) == 64 and len(md_sha) == 64

    parsed = json.loads(json_bytes.decode("utf-8"))
    assert parsed["config_version"] == CONFIG_VERSION
    assert CONFIG_VERSION in parsed["verifier_version"]
    assert parsed["approval"]["output_sha256"] == appr.output_sha256
    assert parsed["candidate"]["output_sha256"] == appr.output_sha256
    assert parsed["zones"]["r_core_px"] == zones.r_core_px
    assert parsed["zones"]["r_band_px"] == zones.r_band_px
    assert len(parsed["attempt_history"]) == 2
    assert "No claim of legal certification" in parsed["disclaimer"]

    md_text = md_bytes.decode("utf-8")
    assert "EditProof Verification Report" in md_text
    assert appr.output_sha256 in md_text
    assert "No claim of legal certification" in md_text
