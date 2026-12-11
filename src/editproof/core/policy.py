"""Sole verdict owner for EditProof (Proposal §6.5, A.5, A.6; Tech Stack §4).

Only this module maps check measurements to Pass / Review / Reject / NotApplicable.
All thresholds are read exclusively from `editproof.config`.
"""

from __future__ import annotations

from collections.abc import Sequence

from editproof import config
from editproof.core.placement import ContainmentResult
from editproof.core.types import CheckResult, Finding, Verdict
from editproof.core.zones import ZoneMap

_SEVERITY: dict[CheckResult, int] = {
    "NotApplicable": 0,
    "Pass": 1,
    "Review": 2,
    "Reject": 3,
}


def aggregate_verdict(findings: Sequence[Finding]) -> Verdict:
    """Combine findings with precedence Reject > Review > Pass (Proposal A.6).

    An empty findings list conservatively returns Reject.
    """
    if not findings:
        return "Reject"

    worst = "Pass"
    worst_rank = _SEVERITY["Pass"]
    has_applicable = False
    for finding in findings:
        if finding.result != "NotApplicable":
            has_applicable = True
        rank = _SEVERITY[finding.result]
        if rank > worst_rank:
            worst_rank = rank
            worst = finding.result

    if not has_applicable:
        return "Reject"
    return worst  # type: ignore[return-value]


def evaluate_mask_and_zones(zones: ZoneMap) -> list[Finding]:
    """Evaluate A.3 thin-region disclosure and A.5 zone proportion / non-empty rules."""
    findings: list[Finding] = []

    # A.5: |M| == 0 -> Reject
    m_result: CheckResult = "Reject" if zones.area_M == 0 else "Pass"
    findings.append(
        Finding(
            check="mask_non_empty",
            zone="mask",
            result=m_result,
            measured={"area_M": zones.area_M},
            threshold={"min_area_M": 1},
            method="pixel_count(M) >= 1",
            limitation="Verifies declared mask is non-empty only; does not verify semantic accuracy of segmentation.",
        )
    )

    # A.5: |C| == 0 -> Reject
    c_result: CheckResult = "Reject" if zones.area_C == 0 else "Pass"
    findings.append(
        Finding(
            check="core_non_empty",
            zone="core",
            result=c_result,
            measured={
                "area_C": zones.area_C,
                "r_core_px": zones.r_core_px,
                "opening_area": int(zones.opening.sum()),
            },
            threshold={"min_area_C": 1},
            method="zero-padded Euclidean distance transform erosion (A.2); empty-core guard sets opening = empty",
            limitation="An empty core means no pixels are protected by exact equality.",
        )
    )

    # A.5: |C| / |M| < 0.50 -> Review
    if zones.area_M == 0:
        findings.append(
            Finding(
                check="core_to_mask_ratio",
                zone="mask",
                result="NotApplicable",
                measured={"area_C": zones.area_C, "area_M": 0, "ratio": None},
                threshold={"min_core_to_mask_ratio": config.MIN_CORE_TO_MASK_RATIO},
                method="|C| / |M| >= MIN_CORE_TO_MASK_RATIO (A.5)",
                limitation="Skipped because |M| == 0 (already rejected by mask_non_empty).",
            )
        )
    else:
        core_ratio = zones.area_C / zones.area_M
        ratio_result: CheckResult = (
            "Review" if core_ratio < config.MIN_CORE_TO_MASK_RATIO else "Pass"
        )
        findings.append(
            Finding(
                check="core_to_mask_ratio",
                zone="mask",
                result=ratio_result,
                measured={"area_C": zones.area_C, "area_M": zones.area_M, "ratio": round(core_ratio, 6)},
                threshold={"min_core_to_mask_ratio": config.MIN_CORE_TO_MASK_RATIO},
                method="|C| / |M| >= MIN_CORE_TO_MASK_RATIO (A.5)",
                limitation="Low ratio indicates thin or fragmented product geometry with reduced exact-equality coverage.",
            )
        )

    # A.5: |band| / |M| > 0.50 -> Review
    if zones.area_M == 0:
        findings.append(
            Finding(
                check="band_to_mask_ratio",
                zone="mask",
                result="NotApplicable",
                measured={"area_band": zones.area_band, "area_M": 0, "ratio": None},
                threshold={"max_band_to_mask_ratio": config.MAX_BAND_TO_MASK_RATIO},
                method="|band| / |M| <= MAX_BAND_TO_MASK_RATIO (A.5)",
                limitation="Skipped because |M| == 0 (already rejected by mask_non_empty).",
            )
        )
    else:
        band_ratio = zones.area_band / zones.area_M
        band_result: CheckResult = (
            "Review" if band_ratio > config.MAX_BAND_TO_MASK_RATIO else "Pass"
        )
        findings.append(
            Finding(
                check="band_to_mask_ratio",
                zone="mask",
                result=band_result,
                measured={"area_band": zones.area_band, "area_M": zones.area_M, "ratio": round(band_ratio, 6)},
                threshold={"max_band_to_mask_ratio": config.MAX_BAND_TO_MASK_RATIO},
                method="|band| / |M| <= MAX_BAND_TO_MASK_RATIO (A.5)",
                limitation="Oversized band means a large share of the product is edge-checked rather than exact-equality proven.",
            )
        )

    # A.3: Mandatory thin-region disclosure
    if len(zones.thin_regions) == 0:
        findings.append(
            Finding(
                check="thin_regions_disclosure",
                zone="thin_region",
                result="NotApplicable",
                measured={"count": 0, "thin_min_px": zones.thin_min_px},
                threshold={"thin_min_px": zones.thin_min_px},
                method="8-connected components of opening residue T = M \\ opening with area >= thin_min_px (A.3)",
                limitation="No thin regions >= thin_min_px detected; sub-threshold thin structures may still exist.",
            )
        )
    else:
        findings.append(
            Finding(
                check="thin_regions_disclosure",
                zone="thin_region",
                result="Pass",
                measured={
                    "count": len(zones.thin_regions),
                    "regions": [r.model_dump() for r in zones.thin_regions],
                },
                threshold={"thin_min_px": zones.thin_min_px},
                method="8-connected components of opening residue T = M \\ opening with area >= thin_min_px (A.3)",
                limitation="not covered by the exact-equality guarantee; edge-checked only.",
            )
        )

    return findings


def evaluate_candidate_format(*, ok: bool, source_format: str, detail: str) -> Finding:
    """Evaluate candidate PNG format & decode contract (Tech Stack §8)."""
    return Finding(
        check="candidate_format",
        zone="artifact",
        result="Pass" if ok else "Reject",
        measured={"source_format": source_format, "detail": detail},
        threshold={"required_format": "PNG", "opaque_rgb_only": True},
        method="Pillow strict PNG decode (rejects JPEG, alpha, animated, oversize, corrupt)",
        limitation="Validates decoded container and colour mode; does not inspect pixel content.",
    )


def evaluate_canvas_dimensions(
    expected_canvas: tuple[int, int],
    actual_canvas: tuple[int, int] | None,
) -> Finding:
    """Evaluate that decoded candidate dimensions match placement.canvas (A.8)."""
    if actual_canvas is None:
        return Finding(
            check="canvas_dimensions",
            zone="artifact",
            result="NotApplicable",
            measured={"expected_canvas": list(expected_canvas), "actual_canvas": None},
            threshold={"exact_match": True},
            method="candidate (W, H) == placement.canvas (A.8)",
            limitation="Skipped because candidate PNG could not be decoded.",
        )
    return Finding(
        check="canvas_dimensions",
        zone="artifact",
        result="Pass" if actual_canvas == expected_canvas else "Reject",
        measured={
            "expected_canvas": list(expected_canvas),
            "actual_canvas": list(actual_canvas),
        },
        threshold={"exact_match": True},
        method="candidate (W, H) == placement.canvas (A.8)",
        limitation="Confirms integer canvas size only; no scaling is permitted.",
    )


def evaluate_d_containment(containment: ContainmentResult) -> Finding:
    """Evaluate that shifted D lies fully inside the output canvas (A.8)."""
    if containment.d_pixels == 0:
        return Finding(
            check="d_containment",
            zone="artifact",
            result="NotApplicable",
            measured={"d_pixels": 0, "dropped_d_pixels": 0},
            threshold={"max_dropped_d_pixels": 0},
            method="every pixel of D shifted by (dx, dy) inside [0, W_out) x [0, H_out) (A.8)",
            limitation="Skipped because D is empty (already rejected by mask_non_empty).",
        )
    return Finding(
        check="d_containment",
        zone="artifact",
        result="Pass" if containment.is_contained else "Reject",
        measured={
            "d_pixels": containment.d_pixels,
            "dropped_d_pixels": containment.dropped_d_pixels,
            "canvas": list(containment.canvas),
            "offset": list(containment.offset),
        },
        threshold={"max_dropped_d_pixels": 0},
        method="every pixel of D shifted by (dx, dy) inside [0, W_out) x [0, H_out) (A.8)",
        limitation="Checks containment of declared dilated mask D only; source-clipped products require a new photo.",
    )


def evaluate_core_equality(
    *,
    core_pixels: int,
    mismatched_pixels: int | None,
    max_channel_diff: int | None,
    reason_if_na: str = "",
) -> Finding:
    """Evaluate exact canonical pixel equality inside declared core C (§6.2)."""
    if mismatched_pixels is None or core_pixels == 0:
        return Finding(
            check="core_exact_equality",
            zone="core",
            result="NotApplicable",
            measured={"core_pixels": core_pixels, "mismatched_pixels": None},
            threshold={"max_mismatched_pixels": 0, "max_channel_diff": 0},
            method="exact uint8 RGB equality on decoded candidate PNG inside shifted core C (§6.2)",
            limitation=reason_if_na or "Skipped because core C is empty or candidate could not be aligned.",
        )
    return Finding(
        check="core_exact_equality",
        zone="core",
        result="Pass" if mismatched_pixels == 0 else "Reject",
        measured={
            "core_pixels": core_pixels,
            "mismatched_pixels": mismatched_pixels,
            "max_channel_diff": max_channel_diff,
        },
        threshold={"max_mismatched_pixels": 0, "max_channel_diff": 0},
        method="exact uint8 RGB equality on decoded candidate PNG inside shifted core C (§6.2)",
        limitation="Exact-equality guarantee covers declared core C only, never the edge band or unmasked product parts.",
    )


def evaluate_background_equality(
    *,
    background_pixels: int,
    mismatched_pixels: int | None,
    max_channel_diff: int | None,
    target_rgb: tuple[int, int, int],
    reason_if_na: str = "",
) -> Finding:
    """Evaluate exact target background colour outside shifted D (§6.2)."""
    if mismatched_pixels is None or background_pixels == 0:
        return Finding(
            check="background_exact_colour",
            zone="background",
            result="NotApplicable",
            measured={
                "background_pixels": background_pixels,
                "mismatched_pixels": None,
                "target_rgb": list(target_rgb),
            },
            threshold={"max_mismatched_pixels": 0, "max_channel_diff": 0},
            method="exact uint8 RGB equality against target background colour on all canvas pixels outside shifted D (§6.2)",
            limitation=reason_if_na or "Skipped because background region is empty or candidate could not be aligned.",
        )
    return Finding(
        check="background_exact_colour",
        zone="background",
        result="Pass" if mismatched_pixels == 0 else "Reject",
        measured={
            "background_pixels": background_pixels,
            "mismatched_pixels": mismatched_pixels,
            "max_channel_diff": max_channel_diff,
            "target_rgb": list(target_rgb),
        },
        threshold={"max_mismatched_pixels": 0, "max_channel_diff": 0},
        method="exact uint8 RGB equality against target background colour on all canvas pixels outside shifted D (§6.2)",
        limitation="Checks pixels outside shifted D only; edge-band blending is checked separately.",
    )
