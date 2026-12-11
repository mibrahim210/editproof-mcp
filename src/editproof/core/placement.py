"""Integer-only geometry normalization and D-containment checks (Proposal §6.4, A.8).

Every translate/crop/pad request is normalized to a single integer Placement:
  canvas = (W_out, H_out), offset = (dx, dy)
mapping source pixel (x, y) -> output pixel (x + dx, y + dy).
No floats or scaling are permitted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, StrictInt, field_validator

from editproof.config import MAX_LONG_SIDE_PX
from editproof.core.types import EditProofError


def _require_strict_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EditProofError(
            "INVALID_INPUT",
            f"Geometry parameter '{name}' must be an integer (got {type(value).__name__}: {value!r}).",
        )
    return value


class Placement(BaseModel):
    """Single integer placement shared by editor and verifier (Proposal A.8)."""

    model_config = ConfigDict(frozen=True)

    canvas: tuple[StrictInt, StrictInt]  # (W_out, H_out)
    offset: tuple[StrictInt, StrictInt]  # (dx, dy)

    @field_validator("canvas")
    @classmethod
    def _validate_canvas(cls, value: tuple[int, int]) -> tuple[int, int]:
        w_out, h_out = value
        if w_out <= 0 or h_out <= 0:
            raise ValueError(f"Output canvas must be positive, got {w_out}x{h_out}.")
        if max(w_out, h_out) > MAX_LONG_SIDE_PX:
            raise ValueError(
                f"Output canvas {w_out}x{h_out} exceeds max long side {MAX_LONG_SIDE_PX}."
            )
        return value


@dataclass(frozen=True)
class ContainmentResult:
    """Result of checking whether shifted D lies fully inside the output canvas."""

    is_contained: bool
    d_pixels: int
    dropped_d_pixels: int
    canvas: tuple[int, int]
    offset: tuple[int, int]


def normalize_placement(
    src_width: int,
    src_height: int,
    *,
    translate: tuple[int, int] = (0, 0),
    crop: tuple[int, int, int, int] | None = None,
    pad: tuple[int, int, int, int] | None = None,
    max_long_side: int = MAX_LONG_SIDE_PX,
) -> Placement:
    """Normalize translate, crop, and pad into one integer (canvas, offset) mapping.

    Conventions (matching Pillow):
    - `translate`: `(tx, ty)` integer pixel shift.
    - `crop`: `(left, top, right, bottom)` box in source coordinates,
      with `0 <= left < right <= src_width` and `0 <= top < bottom <= src_height`.
    - `pad`: `(left, top, right, bottom)` non-negative integer padding pixels.
    """
    src_w = _require_strict_int(src_width, "src_width")
    src_h = _require_strict_int(src_height, "src_height")
    if src_w <= 0 or src_h <= 0:
        raise EditProofError("INVALID_INPUT", f"Invalid source dimensions: {src_w}x{src_h}.")

    if not isinstance(translate, (tuple, list)) or len(translate) != 2:
        raise EditProofError("INVALID_INPUT", "translate must be a 2-tuple of integers [tx, ty].")
    tx = _require_strict_int(translate[0], "translate[0]")
    ty = _require_strict_int(translate[1], "translate[1]")

    if crop is not None:
        if not isinstance(crop, (tuple, list)) or len(crop) != 4:
            raise EditProofError(
                "INVALID_INPUT", "crop must be a 4-tuple of integers [left, top, right, bottom]."
            )
        c_left = _require_strict_int(crop[0], "crop[0]")
        c_top = _require_strict_int(crop[1], "crop[1]")
        c_right = _require_strict_int(crop[2], "crop[2]")
        c_bottom = _require_strict_int(crop[3], "crop[3]")
        if not (0 <= c_left < c_right <= src_w and 0 <= c_top < c_bottom <= src_h):
            raise EditProofError(
                "INVALID_INPUT",
                f"Invalid crop box {(c_left, c_top, c_right, c_bottom)} for source {src_w}x{src_h}.",
            )
        base_w = c_right - c_left
        base_h = c_bottom - c_top
    else:
        c_left = 0
        c_top = 0
        base_w = src_w
        base_h = src_h

    if pad is not None:
        if not isinstance(pad, (tuple, list)) or len(pad) != 4:
            raise EditProofError(
                "INVALID_INPUT", "pad must be a 4-tuple of non-negative integers [left, top, right, bottom]."
            )
        p_left = _require_strict_int(pad[0], "pad[0]")
        p_top = _require_strict_int(pad[1], "pad[1]")
        p_right = _require_strict_int(pad[2], "pad[2]")
        p_bottom = _require_strict_int(pad[3], "pad[3]")
        if min(p_left, p_top, p_right, p_bottom) < 0:
            raise EditProofError(
                "INVALID_INPUT",
                f"Padding values must be non-negative, got {(p_left, p_top, p_right, p_bottom)}.",
            )
    else:
        p_left = p_top = p_right = p_bottom = 0

    w_out = base_w + p_left + p_right
    h_out = base_h + p_top + p_bottom
    if w_out <= 0 or h_out <= 0:
        raise EditProofError("INVALID_INPUT", f"Computed output canvas is non-positive: {w_out}x{h_out}.")
    if max(w_out, h_out) > max_long_side:
        raise EditProofError(
            "UNSUPPORTED_IMAGE",
            f"Output canvas {w_out}x{h_out} exceeds max long side {max_long_side} px.",
        )

    dx = -c_left + p_left + tx
    dy = -c_top + p_top + ty

    return Placement(canvas=(w_out, h_out), offset=(dx, dy))


def overlap_slices(
    src_height: int,
    src_width: int,
    placement: Placement,
) -> tuple[slice, slice, slice, slice] | None:
    """Compute exact integer overlap slices (src_y, src_x, out_y, out_x) or None if disjoint."""
    w_out, h_out = placement.canvas
    dx, dy = placement.offset

    src_x0 = max(0, -dx)
    src_y0 = max(0, -dy)
    src_x1 = min(src_width, w_out - dx)
    src_y1 = min(src_height, h_out - dy)

    if src_x0 >= src_x1 or src_y0 >= src_y1:
        return None

    out_x0 = src_x0 + dx
    out_y0 = src_y0 + dy
    out_x1 = src_x1 + dx
    out_y1 = src_y1 + dy

    return (
        slice(src_y0, src_y1),
        slice(src_x0, src_x1),
        slice(out_y0, out_y1),
        slice(out_x0, out_x1),
    )


def check_d_containment(D: np.ndarray, placement: Placement) -> ContainmentResult:
    """Verify that every pixel in D shifted by (dx, dy) stays inside the output canvas (A.8)."""
    if D.ndim != 2 or D.dtype != np.bool_:
        raise EditProofError("INVALID_INPUT", f"D must be a 2D bool mask, got {D.shape} {D.dtype}.")
    src_h, src_w = D.shape
    d_pixels = int(np.count_nonzero(D))
    if d_pixels == 0:
        return ContainmentResult(
            is_contained=False,
            d_pixels=0,
            dropped_d_pixels=0,
            canvas=placement.canvas,
            offset=placement.offset,
        )

    slices = overlap_slices(src_h, src_w, placement)
    if slices is None:
        return ContainmentResult(
            is_contained=False,
            d_pixels=d_pixels,
            dropped_d_pixels=d_pixels,
            canvas=placement.canvas,
            offset=placement.offset,
        )

    src_y, src_x, _, _ = slices
    kept_d = int(np.count_nonzero(D[src_y, src_x]))
    dropped = d_pixels - kept_d
    return ContainmentResult(
        is_contained=(dropped == 0),
        d_pixels=d_pixels,
        dropped_d_pixels=dropped,
        canvas=placement.canvas,
        offset=placement.offset,
    )
