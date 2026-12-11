"""Reference compositor for EditProof (Proposal §6.2; Tech Stack §4).

This module is the reference editor only.
`core/verify.py` MUST NEVER import this module in any form.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from editproof.core.canonical import canonical_rgb_sha256, encode_rgb_png, sha256_bytes
from editproof.core.placement import Placement, check_d_containment, overlap_slices
from editproof.core.types import EditProofError
from editproof.core.zones import ZoneMap


@dataclass(frozen=True)
class ComposedCandidate:
    """Output of the reference compositor."""

    output_rgb: np.ndarray  # (H_out, W_out, 3) uint8
    alpha: np.ndarray  # (H_src, W_src) uint8
    png_bytes: bytes
    alpha_sha256: str
    output_sha256: str  # canonical RGB hash of exported PNG
    file_sha256: str  # raw PNG bytes hash
    placement: Placement
    background_rgb: tuple[int, int, int]


def _validate_rgb_tuple(background_rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(background_rgb, (tuple, list)) or len(background_rgb) != 3:
        raise EditProofError("INVALID_INPUT", "background_rgb must be a 3-tuple of ints in [0, 255].")
    vals: list[int] = []
    for i, c in enumerate(background_rgb):
        if isinstance(c, bool) or not isinstance(c, int) or not (0 <= c <= 255):
            raise EditProofError(
                "INVALID_INPUT",
                f"background_rgb[{i}] must be an int in [0, 255], got {c!r}.",
            )
        vals.append(c)
    return (vals[0], vals[1], vals[2])


def composite_pixels(
    source_rgb: np.ndarray,
    alpha: np.ndarray,
    background_rgb: tuple[int, int, int],
) -> np.ndarray:
    """Exact integer compositing formula (Proposal §6.2) with uint32 promotion.

    out = floor((alpha * source + (255 - alpha) * background + 127) / 255)
    """
    bg = _validate_rgb_tuple(background_rgb)
    if source_rgb.ndim != 3 or source_rgb.shape[2] != 3 or source_rgb.dtype != np.uint8:
        raise EditProofError("INVALID_INPUT", "source_rgb must be uint8 (H, W, 3).")
    if alpha.ndim != 2 or alpha.dtype != np.uint8 or alpha.shape != source_rgb.shape[:2]:
        raise EditProofError(
            "INVALID_INPUT",
            f"alpha must be uint8 ({source_rgb.shape[0]}, {source_rgb.shape[1]}), got {alpha.shape} {alpha.dtype}.",
        )

    a32 = alpha.astype(np.uint32)[:, :, np.newaxis]
    src32 = source_rgb.astype(np.uint32)
    bg32 = np.array(bg, dtype=np.uint32)[np.newaxis, np.newaxis, :]
    inv_a32 = np.uint32(255) - a32

    out32 = (a32 * src32 + inv_a32 * bg32 + np.uint32(127)) // np.uint32(255)
    return np.ascontiguousarray(out32.astype(np.uint8))


def build_alpha_map(
    zones: ZoneMap,
    *,
    soft_mask: np.ndarray | None = None,
    alpha_mode: str = "binary",
) -> np.ndarray:
    """Construct a contract-compliant uint8 alpha map (255 in C, 0 outside D)."""
    if alpha_mode == "binary":
        alpha = np.where(zones.M, np.uint8(255), np.uint8(0)).astype(np.uint8)
    elif alpha_mode == "soft_from_model":
        if soft_mask is None:
            raise EditProofError(
                "INVALID_INPUT", "soft_from_model alpha_mode requires a soft_mask array."
            )
        if soft_mask.shape != (zones.height, zones.width) or soft_mask.dtype != np.uint8:
            raise EditProofError(
                "INVALID_INPUT",
                f"soft_mask must be uint8 ({zones.height}, {zones.width}), got {soft_mask.shape} {soft_mask.dtype}.",
            )
        alpha = soft_mask.copy()
    else:
        raise EditProofError("INVALID_INPUT", f"Unsupported alpha_mode: {alpha_mode!r}.")

    # Enforce zone contract: alpha = 255 in C, 0 outside D
    alpha[zones.C] = np.uint8(255)
    alpha[zones.background] = np.uint8(0)
    return np.ascontiguousarray(alpha, dtype=np.uint8)


def compose_candidate(
    source_rgb: np.ndarray,
    zones: ZoneMap,
    placement: Placement,
    background_rgb: tuple[int, int, int],
    *,
    alpha: np.ndarray | None = None,
    soft_mask: np.ndarray | None = None,
    alpha_mode: str = "binary",
) -> ComposedCandidate:
    """Compose a candidate PNG using integer-only compositing and integer placement."""
    bg = _validate_rgb_tuple(background_rgb)
    if source_rgb.shape != (zones.height, zones.width, 3) or source_rgb.dtype != np.uint8:
        raise EditProofError(
            "INVALID_INPUT",
            f"source_rgb shape {source_rgb.shape} does not match zones {zones.height}x{zones.width}.",
        )

    if zones.area_M == 0 or zones.area_C == 0:
        raise EditProofError(
            "INVALID_INPUT",
            "Cannot compose candidate with empty mask or empty core.",
        )

    containment = check_d_containment(zones.D, placement)
    if not containment.is_contained:
        raise EditProofError(
            "INVALID_INPUT",
            f"Placement drops {containment.dropped_d_pixels} pixels of D outside canvas {placement.canvas}.",
        )

    if alpha is None:
        alpha_map = build_alpha_map(zones, soft_mask=soft_mask, alpha_mode=alpha_mode)
    else:
        if alpha.shape != (zones.height, zones.width) or alpha.dtype != np.uint8:
            raise EditProofError(
                "INVALID_INPUT",
                f"Supplied alpha must be uint8 ({zones.height}, {zones.width}).",
            )
        alpha_map = np.ascontiguousarray(alpha, dtype=np.uint8)

    composited_src = composite_pixels(source_rgb, alpha_map, bg)

    w_out, h_out = placement.canvas
    out_rgb = np.empty((h_out, w_out, 3), dtype=np.uint8)
    out_rgb[:, :, 0] = np.uint8(bg[0])
    out_rgb[:, :, 1] = np.uint8(bg[1])
    out_rgb[:, :, 2] = np.uint8(bg[2])

    slices = overlap_slices(zones.height, zones.width, placement)
    if slices is not None:
        src_y, src_x, out_y, out_x = slices
        out_rgb[out_y, out_x] = composited_src[src_y, src_x]

    png_bytes = encode_rgb_png(out_rgb)
    alpha_sha = sha256_bytes(alpha_map.tobytes())
    output_sha = canonical_rgb_sha256(out_rgb)
    file_sha = sha256_bytes(png_bytes)

    return ComposedCandidate(
        output_rgb=out_rgb,
        alpha=alpha_map,
        png_bytes=png_bytes,
        alpha_sha256=alpha_sha,
        output_sha256=output_sha,
        file_sha256=file_sha,
        placement=placement,
        background_rgb=bg,
    )
