"""Independent deterministic verifier for EditProof (Proposal §6.2, A.3–A.8, B.2; Tech Stack §4).

INDEPENDENCE RULE: This module MUST NEVER import `compose` in any form.
VERDICT RULE: This module NEVER decides verdicts; all check outcomes and final
verdicts are delegated to `editproof.core.policy`.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, UnidentifiedImageError
from scipy.ndimage import label

from editproof.config import (
    CONFIG_VERSION,
    LOW_ALPHA_THRESHOLD,
    UNCERTAIN_HIGH,
    UNCERTAIN_LOW,
)
from editproof.core.canonical import canonicalize_image
from editproof.core.placement import Placement, check_d_containment, overlap_slices
from editproof.core.policy import (
    aggregate_verdict,
    evaluate_alpha_contract,
    evaluate_alpha_format,
    evaluate_background_equality,
    evaluate_band_recomputation,
    evaluate_candidate_format,
    evaluate_canvas_dimensions,
    evaluate_core_equality,
    evaluate_d_containment,
    evaluate_m_low_alpha,
    evaluate_mask_and_zones,
    evaluate_segmentation_uncertainty,
    evaluate_thin_low_alpha,
    evaluate_unsupported_material,
    evaluate_zero_alpha_removal,
)
from editproof.core.types import EditProofError, Finding, Verdict
from editproof.core.zones import ZoneMap

_EIGHT_CONNECTED = np.ones((3, 3), dtype=np.int8)


@dataclass(frozen=True)
class VerificationResult:
    """Output of verifying an exported candidate PNG against canonical source & zones."""

    verdict: Verdict
    checks: tuple[Finding, ...]
    verified_output_sha256: str | None
    config_version: str
    diff_rgb: np.ndarray | None  # (H_out, W_out, 3) uint8 absolute difference visualisation


@dataclass(frozen=True)
class ArtifactVerificationResult:
    """Output of verify_artifact tamper/staleness check (Proposal §6.6, Appendix B)."""

    result: Literal["Match", "STALE_ARTIFACT"]
    approved_output_sha256: str
    presented_canonical_sha256: str | None


def _validate_rgb(background_rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(background_rgb, (tuple, list)) or len(background_rgb) != 3:
        raise EditProofError("INVALID_INPUT", "background_rgb must be a 3-tuple of ints in [0, 255].")
    out: list[int] = []
    for i, c in enumerate(background_rgb):
        if isinstance(c, bool) or not isinstance(c, int) or not (0 <= c <= 255):
            raise EditProofError(
                "INVALID_INPUT",
                f"background_rgb[{i}] must be an int in [0, 255], got {c!r}.",
            )
        out.append(c)
    return (out[0], out[1], out[2])


def _decode_alpha_map(
    zones: ZoneMap,
    *,
    alpha: np.ndarray | None,
    alpha_png_bytes: bytes | None,
) -> tuple[np.ndarray | None, str, str]:
    """Resolve alpha map: explicit array, explicit alpha PNG, or B.2 binary fallback."""
    if alpha is not None:
        if (
            not isinstance(alpha, np.ndarray)
            or alpha.ndim != 2
            or alpha.dtype != np.uint8
            or alpha.shape != (zones.height, zones.width)
        ):
            return (
                None,
                "supplied_array",
                f"Alpha array must be uint8 ({zones.height}, {zones.width}), got {getattr(alpha, 'shape', None)} {getattr(alpha, 'dtype', None)}.",
            )
        return np.ascontiguousarray(alpha, dtype=np.uint8), "supplied_array", "Valid uint8 alpha array."

    if alpha_png_bytes is not None:
        if not isinstance(alpha_png_bytes, (bytes, bytearray)) or len(alpha_png_bytes) == 0:
            return None, "supplied_png", "Alpha PNG payload is empty."
        try:
            img = Image.open(io.BytesIO(bytes(alpha_png_bytes)))
            if (img.format or "").upper() != "PNG":
                return None, "supplied_png", f"Alpha map must be PNG; received {img.format}."
            if img.size != (zones.width, zones.height):
                return (
                    None,
                    "supplied_png",
                    f"Alpha PNG size {img.size} does not match source {(zones.width, zones.height)}.",
                )
            if img.mode not in ("L", "1"):
                return (
                    None,
                    "supplied_png",
                    f"Alpha PNG must be single-channel 8-bit grayscale ('L'), got mode={img.mode}.",
                )
            img.load()
            if img.mode == "1":
                arr = np.where(np.asarray(img, dtype=np.bool_), np.uint8(255), np.uint8(0))
            else:
                arr = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
            return arr, "supplied_png", "Valid 8-bit single-channel alpha PNG."
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return None, "supplied_png", f"Failed to decode alpha PNG: {exc}"

    # B.2 binary-alpha fallback: alpha = 255 inside M, 0 outside M
    fallback = np.where(zones.M, np.uint8(255), np.uint8(0)).astype(np.uint8)
    return (
        np.ascontiguousarray(fallback, dtype=np.uint8),
        "binary_fallback_B2",
        "No alpha_png supplied; using B.2 binary fallback (255 in M, 0 outside M).",
    )


def _recompute_expected_band_pixels(
    source_band: np.ndarray,
    alpha_band: np.ndarray,
    bg: tuple[int, int, int],
) -> np.ndarray:
    """Independent uint32 integer compositing formula (§6.2).

    out = floor((alpha * source + (255 - alpha) * background + 127) / 255)
    """
    a32 = alpha_band.astype(np.uint32)[:, np.newaxis]
    src32 = source_band.astype(np.uint32)
    bg32 = np.array(bg, dtype=np.uint32)[np.newaxis, :]
    out32 = (a32 * src32 + (np.uint32(255) - a32) * bg32 + np.uint32(127)) // np.uint32(255)
    return out32.astype(np.uint8)


def _measure_opacity_stats(
    zones: ZoneMap,
    alpha_map: np.ndarray,
) -> tuple[list[dict[str, object]], list[dict[str, object]], int]:
    """Compute raw A.4 opacity counts per thin region, per M component, and globally in M."""
    thin_stats: list[dict[str, object]] = []
    for idx, region in enumerate(zones.thin_regions, start=1):
        rmask = zones.thin_label_map == idx
        area = int(np.count_nonzero(rmask))
        if area == 0:
            continue
        vals = alpha_map[rmask]
        zero_px = int(np.count_nonzero(vals == 0))
        low_px = int(np.count_nonzero(vals < LOW_ALPHA_THRESHOLD))
        thin_stats.append(
            {
                "id": region.id,
                "area_px": area,
                "zero_px": zero_px,
                "zero_fraction": zero_px / area,
                "low_px": low_px,
                "low_fraction": low_px / area,
            }
        )

    m_comp_stats: list[dict[str, object]] = []
    if zones.area_M > 0:
        m_labels, num_comp = label(zones.M, structure=_EIGHT_CONNECTED)
        for comp_id in range(1, num_comp + 1):
            cmask = m_labels == comp_id
            area = int(np.count_nonzero(cmask))
            if area == 0:
                continue
            vals = alpha_map[cmask]
            zero_px = int(np.count_nonzero(vals == 0))
            m_comp_stats.append(
                {
                    "component_id": comp_id,
                    "area_px": area,
                    "zero_px": zero_px,
                    "zero_fraction": zero_px / area,
                }
            )

    m_low_px = int(np.count_nonzero(alpha_map[zones.M] < LOW_ALPHA_THRESHOLD)) if zones.area_M > 0 else 0
    return thin_stats, m_comp_stats, m_low_px


def compute_uncertain_fraction(soft_mask: np.ndarray, D: np.ndarray) -> tuple[int, float]:
    """Compute A.7 uncertainty count and fraction (64 <= soft_mask <= 192 within D)."""
    d_pixels = int(np.count_nonzero(D))
    if d_pixels == 0:
        return 0, 0.0
    in_d = soft_mask[D]
    uncertain_px = int(np.count_nonzero((in_d >= UNCERTAIN_LOW) & (in_d <= UNCERTAIN_HIGH)))
    return uncertain_px, uncertain_px / d_pixels


def verify_candidate_bytes(
    source_rgb: np.ndarray,
    zones: ZoneMap,
    candidate_png_bytes: bytes,
    placement: Placement,
    background_rgb: tuple[int, int, int],
    *,
    alpha: np.ndarray | None = None,
    alpha_png_bytes: bytes | None = None,
    soft_mask: np.ndarray | None = None,
    uncertain_fraction: float | None = None,
    uncertainty_na_reason: str = "",
    unsupported_material: bool = False,
    unsupported_material_reason: str = "",
) -> VerificationResult:
    """Verify exported candidate PNG bytes against full §6 / Appendix A / B.2 contract.

    Re-decodes the actual exported PNG bytes (A.8), reimplements compositing
    independently with uint32 promotion, never imports `compose`, and delegates
    all verdict decisions to `core/policy.py`.
    """
    bg = _validate_rgb(background_rgb)
    if source_rgb.shape != (zones.height, zones.width, 3) or source_rgb.dtype != np.uint8:
        raise EditProofError(
            "INVALID_INPUT",
            f"source_rgb shape {source_rgb.shape} does not match zones {zones.height}x{zones.width}.",
        )

    findings: list[Finding] = []

    # 1. Mask & zone contract checks (A.3, A.5)
    findings.extend(evaluate_mask_and_zones(zones))

    # 2. A.7 Segmentation uncertainty check
    if soft_mask is not None:
        if soft_mask.shape != (zones.height, zones.width) or soft_mask.dtype != np.uint8:
            raise EditProofError(
                "INVALID_INPUT",
                f"soft_mask must be uint8 ({zones.height}, {zones.width}), got {soft_mask.shape} {soft_mask.dtype}.",
            )
        unc_px, unc_frac = compute_uncertain_fraction(soft_mask, zones.D)
        findings.append(
            evaluate_segmentation_uncertainty(
                d_pixels=zones.area_D,
                uncertain_pixels=unc_px,
                uncertain_fraction=unc_frac,
            )
        )
    elif uncertain_fraction is not None:
        findings.append(
            evaluate_segmentation_uncertainty(
                d_pixels=zones.area_D,
                uncertain_pixels=None,
                uncertain_fraction=float(uncertain_fraction),
            )
        )
    else:
        findings.append(
            evaluate_segmentation_uncertainty(
                d_pixels=zones.area_D,
                uncertain_pixels=None,
                uncertain_fraction=None,
                reason_if_na=uncertainty_na_reason,
            )
        )

    # 3. A.6 Unsupported material declaration
    findings.append(
        evaluate_unsupported_material(
            flagged=unsupported_material,
            reason=unsupported_material_reason,
        )
    )

    # 4. D-containment check (A.8)
    containment = check_d_containment(zones.D, placement)
    findings.append(evaluate_d_containment(containment))

    # 5. Alpha map resolution (explicit or B.2 binary fallback) + A.4 checks
    alpha_map, alpha_source, alpha_detail = _decode_alpha_map(
        zones, alpha=alpha, alpha_png_bytes=alpha_png_bytes
    )
    findings.append(
        evaluate_alpha_format(
            ok=(alpha_map is not None),
            alpha_source=alpha_source,
            detail=alpha_detail,
        )
    )

    if alpha_map is not None:
        core_alpha_viol = int(np.count_nonzero(alpha_map[zones.C] != 255)) if zones.area_C > 0 else 0
        bg_alpha_viol = (
            int(np.count_nonzero(alpha_map[zones.background] != 0))
            if zones.area_background > 0
            else 0
        )
        findings.append(
            evaluate_alpha_contract(
                core_violations=core_alpha_viol,
                bg_violations=bg_alpha_viol,
                alpha_source=alpha_source,
            )
        )
        thin_stats, m_comp_stats, m_low_px = _measure_opacity_stats(zones, alpha_map)
        findings.append(
            evaluate_zero_alpha_removal(
                thin_region_stats=thin_stats,
                m_component_stats=m_comp_stats,
            )
        )
        findings.append(evaluate_thin_low_alpha(thin_region_stats=thin_stats))
        findings.append(
            evaluate_m_low_alpha(
                m_pixels=zones.area_M,
                low_alpha_pixels=m_low_px,
            )
        )
    else:
        findings.append(
            evaluate_alpha_contract(
                core_violations=None,
                bg_violations=None,
                alpha_source=alpha_source,
                reason_if_na="Skipped because alpha map could not be decoded.",
            )
        )
        findings.append(
            evaluate_zero_alpha_removal(
                thin_region_stats=None,
                m_component_stats=None,
                reason_if_na="Skipped because alpha map could not be decoded.",
            )
        )
        findings.append(
            evaluate_thin_low_alpha(
                thin_region_stats=None,
                reason_if_na="Skipped because alpha map could not be decoded.",
            )
        )
        findings.append(
            evaluate_m_low_alpha(
                m_pixels=zones.area_M,
                low_alpha_pixels=None,
                reason_if_na="Skipped because alpha map could not be decoded.",
            )
        )

    # 6. Re-decode exported candidate PNG strictly (reject JPEG, alpha, animated, 16-bit, corrupt)
    try:
        cand_canon = canonicalize_image(candidate_png_bytes, require_png=True)
    except EditProofError as exc:
        findings.append(
            evaluate_candidate_format(
                ok=False,
                source_format="INVALID_OR_UNSUPPORTED",
                detail=exc.message,
            )
        )
        findings.append(evaluate_canvas_dimensions(placement.canvas, None))
        findings.append(
            evaluate_core_equality(
                core_pixels=zones.area_C,
                mismatched_pixels=None,
                max_channel_diff=None,
                reason_if_na="Skipped because candidate PNG failed strict format decoding.",
            )
        )
        findings.append(
            evaluate_band_recomputation(
                band_pixels=zones.area_band,
                mismatched_pixels=None,
                max_channel_diff=None,
                alpha_source=alpha_source,
                reason_if_na="Skipped because candidate PNG failed strict format decoding.",
            )
        )
        findings.append(
            evaluate_background_equality(
                background_pixels=0,
                mismatched_pixels=None,
                max_channel_diff=None,
                target_rgb=bg,
                reason_if_na="Skipped because candidate PNG failed strict format decoding.",
            )
        )
        return VerificationResult(
            verdict=aggregate_verdict(findings),
            checks=tuple(findings),
            verified_output_sha256=None,
            config_version=CONFIG_VERSION,
            diff_rgb=None,
        )

    findings.append(
        evaluate_candidate_format(
            ok=True,
            source_format=cand_canon.source_format,
            detail="Valid opaque 8-bit PNG.",
        )
    )

    cand_rgb = cand_canon.rgb
    actual_canvas = (cand_canon.width, cand_canon.height)
    findings.append(evaluate_canvas_dimensions(placement.canvas, actual_canvas))

    if actual_canvas != placement.canvas:
        findings.append(
            evaluate_core_equality(
                core_pixels=zones.area_C,
                mismatched_pixels=None,
                max_channel_diff=None,
                reason_if_na="Skipped because candidate canvas dimensions do not match placement.canvas.",
            )
        )
        findings.append(
            evaluate_band_recomputation(
                band_pixels=zones.area_band,
                mismatched_pixels=None,
                max_channel_diff=None,
                alpha_source=alpha_source,
                reason_if_na="Skipped because candidate canvas dimensions do not match placement.canvas.",
            )
        )
        findings.append(
            evaluate_background_equality(
                background_pixels=0,
                mismatched_pixels=None,
                max_channel_diff=None,
                target_rgb=bg,
                reason_if_na="Skipped because candidate canvas dimensions do not match placement.canvas.",
            )
        )
        return VerificationResult(
            verdict=aggregate_verdict(findings),
            checks=tuple(findings),
            verified_output_sha256=cand_canon.canonical_sha256,
            config_version=CONFIG_VERSION,
            diff_rgb=None,
        )

    w_out, h_out = placement.canvas
    slices = overlap_slices(zones.height, zones.width, placement)
    diff_rgb = np.zeros((h_out, w_out, 3), dtype=np.uint8)

    # 7. Exact core equality (§6.2)
    if zones.area_C == 0:
        findings.append(
            evaluate_core_equality(
                core_pixels=0,
                mismatched_pixels=None,
                max_channel_diff=None,
                reason_if_na="Skipped because core C is empty (already rejected by core_non_empty).",
            )
        )
    elif not containment.is_contained or slices is None:
        findings.append(
            evaluate_core_equality(
                core_pixels=zones.area_C,
                mismatched_pixels=None,
                max_channel_diff=None,
                reason_if_na="Skipped because D is not fully contained inside output canvas (already rejected by d_containment).",
            )
        )
    else:
        src_y, src_x, out_y, out_x = slices
        core_slice = zones.C[src_y, src_x]
        src_core = source_rgb[src_y, src_x][core_slice]
        cand_core = cand_rgb[out_y, out_x][core_slice]
        abs_diff = np.abs(src_core.astype(np.int16) - cand_core.astype(np.int16))
        pixel_mismatch = np.any(abs_diff != 0, axis=1)
        mismatched_count = int(np.count_nonzero(pixel_mismatch))
        max_diff = int(abs_diff.max()) if abs_diff.size > 0 else 0

        out_core_diff = diff_rgb[out_y, out_x]
        out_core_diff[core_slice] = abs_diff.astype(np.uint8)
        diff_rgb[out_y, out_x] = out_core_diff

        findings.append(
            evaluate_core_equality(
                core_pixels=zones.area_C,
                mismatched_pixels=mismatched_count,
                max_channel_diff=max_diff,
            )
        )

    # 8. Independent band recomputation (§6.2, B.2)
    if zones.area_band == 0:
        findings.append(
            evaluate_band_recomputation(
                band_pixels=0,
                mismatched_pixels=None,
                max_channel_diff=None,
                alpha_source=alpha_source,
                reason_if_na="Edge band D \\ C is empty.",
            )
        )
    elif alpha_map is None:
        findings.append(
            evaluate_band_recomputation(
                band_pixels=zones.area_band,
                mismatched_pixels=None,
                max_channel_diff=None,
                alpha_source=alpha_source,
                reason_if_na="Skipped because alpha map could not be decoded.",
            )
        )
    elif not containment.is_contained or slices is None:
        findings.append(
            evaluate_band_recomputation(
                band_pixels=zones.area_band,
                mismatched_pixels=None,
                max_channel_diff=None,
                alpha_source=alpha_source,
                reason_if_na="Skipped because D is not fully contained inside output canvas (already rejected by d_containment).",
            )
        )
    else:
        src_y, src_x, out_y, out_x = slices
        band_slice = zones.band[src_y, src_x]
        src_band = source_rgb[src_y, src_x][band_slice]
        alpha_band = alpha_map[src_y, src_x][band_slice]
        cand_band = cand_rgb[out_y, out_x][band_slice]
        expected_band = _recompute_expected_band_pixels(src_band, alpha_band, bg)

        band_diff = np.abs(expected_band.astype(np.int16) - cand_band.astype(np.int16))
        band_mismatch = int(np.count_nonzero(np.any(band_diff != 0, axis=1)))
        band_max_diff = int(band_diff.max()) if band_diff.size > 0 else 0

        out_band_diff = diff_rgb[out_y, out_x]
        out_band_diff[band_slice] = band_diff.astype(np.uint8)
        diff_rgb[out_y, out_x] = out_band_diff

        findings.append(
            evaluate_band_recomputation(
                band_pixels=zones.area_band,
                mismatched_pixels=band_mismatch,
                max_channel_diff=band_max_diff,
                alpha_source=alpha_source,
            )
        )

    # 9. Exact background colour outside shifted D (§6.2)
    shifted_d = np.zeros((h_out, w_out), dtype=np.bool_)
    if slices is not None:
        src_y, src_x, out_y, out_x = slices
        shifted_d[out_y, out_x] = zones.D[src_y, src_x]

    bg_mask = ~shifted_d
    bg_pixels = int(np.count_nonzero(bg_mask))
    if bg_pixels == 0:
        findings.append(
            evaluate_background_equality(
                background_pixels=0,
                mismatched_pixels=None,
                max_channel_diff=None,
                target_rgb=bg,
                reason_if_na="Output canvas has no pixels outside shifted D.",
            )
        )
    else:
        bg_target = np.array(bg, dtype=np.uint8)
        cand_bg = cand_rgb[bg_mask]
        bg_diff = np.abs(cand_bg.astype(np.int16) - bg_target.astype(np.int16))
        bg_mismatch = int(np.count_nonzero(np.any(bg_diff != 0, axis=1)))
        bg_max_diff = int(bg_diff.max()) if bg_diff.size > 0 else 0
        diff_rgb[bg_mask] = bg_diff.astype(np.uint8)

        findings.append(
            evaluate_background_equality(
                background_pixels=bg_pixels,
                mismatched_pixels=bg_mismatch,
                max_channel_diff=bg_max_diff,
                target_rgb=bg,
            )
        )

    return VerificationResult(
        verdict=aggregate_verdict(findings),
        checks=tuple(findings),
        verified_output_sha256=cand_canon.canonical_sha256,
        config_version=CONFIG_VERSION,
        diff_rgb=diff_rgb,
    )


def verify_artifact(
    approved_output_sha256: str,
    presented_png_bytes: bytes,
) -> ArtifactVerificationResult:
    """Re-decode a presented PNG and verify its canonical hash against the approved hash (§6.6, Appendix B).

    Never accepts a client-supplied hash; always re-decodes the actual PNG bytes.
    """
    try:
        canon = canonicalize_image(presented_png_bytes, require_png=True)
    except EditProofError:
        return ArtifactVerificationResult(
            result="STALE_ARTIFACT",
            approved_output_sha256=approved_output_sha256,
            presented_canonical_sha256=None,
        )

    if canon.canonical_sha256 == approved_output_sha256:
        return ArtifactVerificationResult(
            result="Match",
            approved_output_sha256=approved_output_sha256,
            presented_canonical_sha256=canon.canonical_sha256,
        )
    return ArtifactVerificationResult(
        result="STALE_ARTIFACT",
        approved_output_sha256=approved_output_sha256,
        presented_canonical_sha256=canon.canonical_sha256,
    )
