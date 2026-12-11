"""Independent deterministic verifier for EditProof (Proposal §6.2, A.8; Tech Stack §4).

INDEPENDENCE RULE: This module MUST NEVER import `compose` in any form.
VERDICT RULE: This module NEVER decides verdicts; all check outcomes and final
verdicts are delegated to `editproof.core.policy`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from editproof.config import CONFIG_VERSION
from editproof.core.canonical import canonicalize_image
from editproof.core.placement import Placement, check_d_containment, overlap_slices
from editproof.core.policy import (
    aggregate_verdict,
    evaluate_background_equality,
    evaluate_candidate_format,
    evaluate_canvas_dimensions,
    evaluate_core_equality,
    evaluate_d_containment,
    evaluate_mask_and_zones,
)
from editproof.core.types import EditProofError, Finding, Verdict
from editproof.core.zones import ZoneMap


@dataclass(frozen=True)
class VerificationResult:
    """Output of verifying an exported candidate PNG against canonical source & zones."""

    verdict: Verdict
    checks: tuple[Finding, ...]
    verified_output_sha256: str | None
    config_version: str
    diff_rgb: np.ndarray | None  # (H_out, W_out, 3) uint8 absolute difference visualisation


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


def verify_candidate_bytes(
    source_rgb: np.ndarray,
    zones: ZoneMap,
    candidate_png_bytes: bytes,
    placement: Placement,
    background_rgb: tuple[int, int, int],
) -> VerificationResult:
    """Verify exported candidate PNG bytes (M1: contract, containment, core equality, background).

    Re-decodes the actual exported PNG bytes (A.8), never trusts in-memory arrays or
    client-supplied verdicts, and delegates all verdict mapping to `core/policy.py`.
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

    # 2. D-containment check (A.8)
    containment = check_d_containment(zones.D, placement)
    findings.append(evaluate_d_containment(containment))

    # 3. Re-decode exported candidate PNG strictly (reject JPEG, alpha, animated, corrupt)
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

    # 4. Exact core equality (§6.2)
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

        # Populate diff image in core region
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

    # 5. Exact background colour outside shifted D (§6.2)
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
