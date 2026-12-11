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
                "opening_area": zones.area_opening,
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


def evaluate_alpha_format(*, ok: bool, alpha_source: str, detail: str) -> Finding:
    """Evaluate alpha map availability, decoding, and dimensions (B.2, A.4)."""
    return Finding(
        check="alpha_format",
        zone="band",
        result="Pass" if ok else "Reject",
        measured={"alpha_source": alpha_source, "detail": detail},
        threshold={"required_dtype": "uint8", "matches_source_shape": True},
        method="Validate supplied alpha array/PNG or construct binary fallback alpha from M (B.2)",
        limitation="When no alpha_png is supplied, B.2 assumes binary alpha (255 in M, 0 outside M); undeclared soft edges will fail band recomputation.",
    )


def evaluate_alpha_contract(
    *,
    core_violations: int | None,
    bg_violations: int | None,
    alpha_source: str,
    reason_if_na: str = "",
) -> Finding:
    """Evaluate A.4 contract: alpha == 255 everywhere in C and alpha == 0 everywhere outside D."""
    if core_violations is None or bg_violations is None:
        return Finding(
            check="alpha_zone_contract",
            zone="band",
            result="NotApplicable",
            measured={
                "core_violations": None,
                "bg_violations": None,
                "alpha_source": alpha_source,
            },
            threshold={"core_alpha": 255, "background_alpha": 0, "max_violations": 0},
            method="Verify alpha == 255 in C and alpha == 0 outside D (A.4)",
            limitation=reason_if_na or "Skipped because alpha map could not be decoded.",
        )
    ok = (core_violations == 0) and (bg_violations == 0)
    return Finding(
        check="alpha_zone_contract",
        zone="band",
        result="Pass" if ok else "Reject",
        measured={
            "core_violations": core_violations,
            "bg_violations": bg_violations,
            "alpha_source": alpha_source,
        },
        threshold={"core_alpha": 255, "background_alpha": 0, "max_violations": 0},
        method="Verify alpha == 255 in C and alpha == 0 outside D (A.4)",
        limitation="Confirms alpha respects zone boundaries only; does not prove alpha preserves thin structures inside M \\ C.",
    )


def evaluate_band_recomputation(
    *,
    band_pixels: int,
    mismatched_pixels: int | None,
    max_channel_diff: int | None,
    alpha_source: str,
    reason_if_na: str = "",
) -> Finding:
    """Evaluate exact integer compositing recomputation inside edge band D \\ C (§6.2, B.2)."""
    if mismatched_pixels is None or band_pixels == 0:
        return Finding(
            check="band_recomputation",
            zone="band",
            result="NotApplicable",
            measured={
                "band_pixels": band_pixels,
                "mismatched_pixels": None,
                "alpha_source": alpha_source,
            },
            threshold={"max_mismatched_pixels": 0, "max_channel_diff": 0},
            method="Independent uint32 recomputation floor((alpha*src + (255-alpha)*bg + 127)/255) on band D \\ C (§6.2)",
            limitation=reason_if_na or "Skipped because edge band is empty or candidate/alpha could not be aligned.",
        )
    return Finding(
        check="band_recomputation",
        zone="band",
        result="Pass" if mismatched_pixels == 0 else "Reject",
        measured={
            "band_pixels": band_pixels,
            "mismatched_pixels": mismatched_pixels,
            "max_channel_diff": max_channel_diff,
            "alpha_source": alpha_source,
        },
        threshold={"max_mismatched_pixels": 0, "max_channel_diff": 0},
        method="Independent uint32 recomputation floor((alpha*src + (255-alpha)*bg + 127)/255) on band D \\ C (§6.2)",
        limitation="Recomputation proves the editor followed the declared alpha map; it never proves the alpha map preserved the product (Principle 3).",
    )


def evaluate_zero_alpha_removal(
    *,
    thin_region_stats: list[dict[str, object]] | None,
    m_component_stats: list[dict[str, object]] | None,
    reason_if_na: str = "",
) -> Finding:
    """Evaluate A.4 row 1: any thin region T_i or M component with alpha == 0 on > 25% -> Reject."""
    if thin_region_stats is None or m_component_stats is None:
        return Finding(
            check="A4_zero_alpha_removal",
            zone="thin_region",
            result="NotApplicable",
            measured={"thin_regions": None, "m_components": None},
            threshold={"max_zero_alpha_fraction": config.THIN_ZERO_ALPHA_REJECT_FRACTION},
            method="Fraction of alpha == 0 pixels per thin region T_i and per 8-connected component of M (A.4)",
            limitation=reason_if_na or "Skipped because mask is empty or alpha could not be decoded.",
        )

    if len(thin_region_stats) == 0 and len(m_component_stats) == 0:
        return Finding(
            check="A4_zero_alpha_removal",
            zone="thin_region",
            result="NotApplicable",
            measured={"thin_region_count": 0, "m_component_count": 0},
            threshold={"max_zero_alpha_fraction": config.THIN_ZERO_ALPHA_REJECT_FRACTION},
            method="Fraction of alpha == 0 pixels per thin region T_i and per 8-connected component of M (A.4)",
            limitation="No thin regions or M components present (empty mask already rejected).",
        )

    offending_thin = [
        s for s in thin_region_stats
        if float(s["zero_fraction"]) > config.THIN_ZERO_ALPHA_REJECT_FRACTION
    ]
    offending_m = [
        s for s in m_component_stats
        if float(s["zero_fraction"]) > config.THIN_ZERO_ALPHA_REJECT_FRACTION
    ]
    max_thin_frac = max((float(s["zero_fraction"]) for s in thin_region_stats), default=0.0)
    max_m_frac = max((float(s["zero_fraction"]) for s in m_component_stats), default=0.0)

    result: CheckResult = "Reject" if (offending_thin or offending_m) else "Pass"
    return Finding(
        check="A4_zero_alpha_removal",
        zone="thin_region",
        result=result,
        measured={
            "max_thin_zero_fraction": round(max_thin_frac, 6),
            "max_m_component_zero_fraction": round(max_m_frac, 6),
            "offending_thin_regions": offending_thin,
            "offending_m_components": offending_m,
        },
        threshold={"max_zero_alpha_fraction": config.THIN_ZERO_ALPHA_REJECT_FRACTION},
        method="Fraction of alpha == 0 pixels per thin region T_i and per 8-connected component of M (A.4)",
        limitation="Only protects thin structures and components present in declared mask M; product parts omitted from M cannot be checked.",
    )


def evaluate_thin_low_alpha(
    *,
    thin_region_stats: list[dict[str, object]] | None,
    reason_if_na: str = "",
) -> Finding:
    """Evaluate A.4 row 2: any thin region T_i with alpha < 128 on > 10% -> Review."""
    if thin_region_stats is None or len(thin_region_stats) == 0:
        return Finding(
            check="A4_thin_low_alpha",
            zone="thin_region",
            result="NotApplicable",
            measured={"thin_region_count": 0 if thin_region_stats is not None else None},
            threshold={
                "low_alpha_threshold": config.LOW_ALPHA_THRESHOLD,
                "max_low_alpha_fraction": config.THIN_LOW_ALPHA_REVIEW_FRACTION,
            },
            method="Fraction of alpha < 128 pixels per thin region T_i (A.4)",
            limitation=reason_if_na or "No thin regions >= thin_min_px detected in M.",
        )

    offending = [
        s for s in thin_region_stats
        if float(s["low_fraction"]) > config.THIN_LOW_ALPHA_REVIEW_FRACTION
    ]
    max_low_frac = max(float(s["low_fraction"]) for s in thin_region_stats)
    result: CheckResult = "Review" if offending else "Pass"
    return Finding(
        check="A4_thin_low_alpha",
        zone="thin_region",
        result=result,
        measured={
            "thin_region_count": len(thin_region_stats),
            "max_thin_low_fraction": round(max_low_frac, 6),
            "offending_thin_regions": offending,
        },
        threshold={
            "low_alpha_threshold": config.LOW_ALPHA_THRESHOLD,
            "max_low_alpha_fraction": config.THIN_LOW_ALPHA_REVIEW_FRACTION,
        },
        method="Fraction of alpha < 128 pixels per thin region T_i (A.4)",
        limitation="Flags faded thin structures for human review; does not cover parts absent from declared mask M.",
    )


def evaluate_m_low_alpha(
    *,
    m_pixels: int,
    low_alpha_pixels: int | None,
    reason_if_na: str = "",
) -> Finding:
    """Evaluate A.4 row 3: alpha < 128 on > 2% of all pixels of M -> Review."""
    if low_alpha_pixels is None or m_pixels == 0:
        return Finding(
            check="A4_mask_low_alpha",
            zone="mask",
            result="NotApplicable",
            measured={"area_M": m_pixels, "low_alpha_pixels": None},
            threshold={
                "low_alpha_threshold": config.LOW_ALPHA_THRESHOLD,
                "max_low_alpha_fraction": config.M_LOW_ALPHA_REVIEW_FRACTION,
            },
            method="Fraction of alpha < 128 pixels over declared mask M (A.4)",
            limitation=reason_if_na or "Skipped because M is empty or alpha could not be decoded.",
        )
    frac = low_alpha_pixels / m_pixels
    result: CheckResult = "Review" if frac > config.M_LOW_ALPHA_REVIEW_FRACTION else "Pass"
    return Finding(
        check="A4_mask_low_alpha",
        zone="mask",
        result=result,
        measured={
            "area_M": m_pixels,
            "low_alpha_pixels": low_alpha_pixels,
            "low_alpha_fraction": round(frac, 6),
        },
        threshold={
            "low_alpha_threshold": config.LOW_ALPHA_THRESHOLD,
            "max_low_alpha_fraction": config.M_LOW_ALPHA_REVIEW_FRACTION,
        },
        method="Fraction of alpha < 128 pixels over declared mask M (A.4)",
        limitation="Global fraction inside M; localised fade on a small thin feature is caught separately by A4_thin_low_alpha.",
    )


def evaluate_segmentation_uncertainty(
    *,
    d_pixels: int,
    uncertain_pixels: int | None,
    uncertain_fraction: float | None,
    reason_if_na: str = "",
) -> Finding:
    """Evaluate A.7: fraction of 64 <= soft_mask <= 192 within D > 15% -> Review."""
    if uncertain_fraction is None or d_pixels == 0:
        return Finding(
            check="A7_segmentation_uncertainty",
            zone="mask",
            result="NotApplicable",
            measured={"d_pixels": d_pixels, "uncertain_pixels": uncertain_pixels, "uncertain_fraction": None},
            threshold={
                "uncertain_range": [config.UNCERTAIN_LOW, config.UNCERTAIN_HIGH],
                "max_uncertain_fraction": config.UNCERTAIN_REVIEW_FRACTION,
            },
            method="Fraction of pixels with 64 <= soft_mask <= 192 within D (A.7)",
            limitation=reason_if_na or "No soft mask / uncertainty measurement supplied (e.g., binary agent mask).",
        )
    result: CheckResult = (
        "Review" if uncertain_fraction > config.UNCERTAIN_REVIEW_FRACTION else "Pass"
    )
    return Finding(
        check="A7_segmentation_uncertainty",
        zone="mask",
        result=result,
        measured={
            "d_pixels": d_pixels,
            "uncertain_pixels": uncertain_pixels,
            "uncertain_fraction": round(uncertain_fraction, 6),
        },
        threshold={
            "uncertain_range": [config.UNCERTAIN_LOW, config.UNCERTAIN_HIGH],
            "max_uncertain_fraction": config.UNCERTAIN_REVIEW_FRACTION,
        },
        method="Fraction of pixels with 64 <= soft_mask <= 192 within D (A.7)",
        limitation="Measures soft-mask ambiguity only; confident-but-wrong masks are not detected by this check.",
    )


def evaluate_segmentation_flags(
    *,
    d_pixels: int,
    uncertain_pixels: int | None,
    uncertain_fraction: float | None,
) -> list[str]:
    """Derive segmentation uncertainty flags strictly through policy's A.7 check."""
    finding = evaluate_segmentation_uncertainty(
        d_pixels=d_pixels,
        uncertain_pixels=uncertain_pixels,
        uncertain_fraction=uncertain_fraction,
    )
    return ["ambiguous_boundary"] if finding.result == "Review" else []


def evaluate_unsupported_material(*, flagged: bool, reason: str = "") -> Finding:
    """Evaluate A.6 unsupported material (transparent/reflective/fine-detail) flag."""
    if not flagged:
        return Finding(
            check="A6_unsupported_material",
            zone="mask",
            result="NotApplicable",
            measured={"flagged": False},
            threshold={"flagged_triggers_review": True},
            method="Agent or reviewer declaration of transparent, reflective, or very fine-detail product (§6.3, A.6)",
            limitation="Not flagged; automatic material classification is out of MVP scope.",
        )
    return Finding(
        check="A6_unsupported_material",
        zone="mask",
        result="Review",
        measured={"flagged": True, "reason": reason or "Unsupported material declared"},
        threshold={"flagged_triggers_review": True},
        method="Agent or reviewer declaration of transparent, reflective, or very fine-detail product (§6.3, A.6)",
        limitation="Transparent, reflective, or very fine-detail products require human review.",
    )
