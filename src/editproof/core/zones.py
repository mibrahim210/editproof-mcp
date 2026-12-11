"""Three-zone morphology and thin-structure extraction (Proposal §6.2, A.2, A.3).

Does not depend on compose.py and does not assign verdicts (policy.py owns verdicts).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, ConfigDict
from scipy.ndimage import distance_transform_edt, label

from editproof.config import (
    CONFIG_VERSION,
    MASK_BINARIZE_THRESHOLD,
    R_BAND_DEN,
    R_BAND_MIN_PX,
    R_BAND_NUM,
    R_CORE_DEN,
    R_CORE_MIN_PX,
    R_CORE_NUM,
    THIN_MIN_DEN,
    THIN_MIN_NUM,
    THIN_MIN_PX,
)
from editproof.core.types import EditProofError

_EIGHT_CONNECTED = np.ones((3, 3), dtype=np.int8)


class ThinRegionInfo(BaseModel):
    """Serializable metadata for a connected thin region in T = M \\ opening."""

    model_config = ConfigDict(frozen=True)

    id: str
    area_px: int
    bbox: tuple[int, int, int, int]  # (left, top, right, bottom) half-open


@dataclass(frozen=True)
class ZoneMap:
    """Deterministic zone partition derived from a soft or binary product mask."""

    height: int
    width: int
    r_core_px: int
    r_band_px: int
    thin_min_px: int
    config_version: str
    M: np.ndarray  # bool (H, W)
    C: np.ndarray  # bool (H, W)
    D: np.ndarray  # bool (H, W)
    band: np.ndarray  # bool (H, W) = D \ C
    background: np.ndarray  # bool (H, W) = ~D
    opening: np.ndarray  # bool (H, W) = dilate(C, r_core) or empty if |C| == 0
    T: np.ndarray  # bool (H, W) = M \ opening
    thin_label_map: np.ndarray  # int32 (H, W); 0 = not a kept thin region, 1..k = thin_i
    thin_regions: tuple[ThinRegionInfo, ...]
    area_M: int
    area_C: int
    area_D: int
    area_band: int
    area_background: int
    area_opening: int
    hash_M: str
    hash_core: str
    hash_band: str
    hash_background: str


def compute_radii(height: int, width: int) -> tuple[int, int]:
    """Compute realised morphology radii (r_core, r_band) from short side s = min(H, W) (A.2).

    Uses exact integer half-up rounding (no floats):
      r_core = max(2, (3 * s + 500) // 1000)
      r_band = max(3, (4 * s + 500) // 1000)
    """
    if height <= 0 or width <= 0:
        raise EditProofError("INVALID_INPUT", f"Invalid dimensions for morphology: {width}x{height}.")
    short_side = min(height, width)
    r_core = max(R_CORE_MIN_PX, (R_CORE_NUM * short_side + R_CORE_DEN // 2) // R_CORE_DEN)
    r_band = max(R_BAND_MIN_PX, (R_BAND_NUM * short_side + R_BAND_DEN // 2) // R_BAND_DEN)
    return int(r_core), int(r_band)


def compute_thin_min_px(height: int, width: int) -> int:
    """Compute thin-region minimum area using exact integer half-up rounding (A.3)."""
    if height <= 0 or width <= 0:
        raise EditProofError("INVALID_INPUT", f"Invalid dimensions for thin_min_px: {width}x{height}.")
    return int(
        max(
            THIN_MIN_PX,
            (height * width * THIN_MIN_NUM + THIN_MIN_DEN // 2) // THIN_MIN_DEN,
        )
    )


def _hash_bool_mask(mask: np.ndarray, label_name: str) -> str:
    h, w = mask.shape
    packed = np.ascontiguousarray(mask, dtype=np.uint8)
    hasher = hashlib.sha256()
    hasher.update(f"editproof:mask:{label_name}:v1:{h}:{w}:".encode("ascii"))
    hasher.update(packed.tobytes())
    return hasher.hexdigest()


def binarize_soft_mask(
    soft_mask: np.ndarray,
    *,
    threshold: int = MASK_BINARIZE_THRESHOLD,
) -> np.ndarray:
    """Binarise a 2D uint8 soft mask at soft_mask >= threshold (A.1)."""
    if not isinstance(soft_mask, np.ndarray) or soft_mask.ndim != 2:
        raise EditProofError(
            "INVALID_INPUT",
            f"Mask must be a 2D numpy array, got {type(soft_mask).__name__} ndim={getattr(soft_mask, 'ndim', None)}.",
        )
    if soft_mask.shape[0] == 0 or soft_mask.shape[1] == 0:
        raise EditProofError("INVALID_INPUT", f"Mask has empty shape: {soft_mask.shape}.")
    if soft_mask.dtype == np.bool_:
        return np.ascontiguousarray(soft_mask, dtype=np.bool_)
    if soft_mask.dtype != np.uint8:
        raise EditProofError(
            "INVALID_INPUT",
            f"Soft mask must have dtype uint8 (or bool), got {soft_mask.dtype}.",
        )
    return np.ascontiguousarray(soft_mask >= threshold, dtype=np.bool_)


def compute_zones(
    soft_mask: np.ndarray,
    *,
    threshold: int = MASK_BINARIZE_THRESHOLD,
) -> ZoneMap:
    """Compute M, C, D, band, background, opening, and thin regions per Proposal A.2 & A.3.

    Uses zero-padded Euclidean distance transforms (`scipy.ndimage.distance_transform_edt`)
    with explicit guards for both empty mask (`|M| == 0`) and empty core (`|C| == 0`),
    so `edt` is never called on an all-True array and `opening ⊆ M` holds exactly.
    """
    M = binarize_soft_mask(soft_mask, threshold=threshold)
    height, width = M.shape
    r_core, r_band = compute_radii(height, width)
    thin_min_px = compute_thin_min_px(height, width)

    if not np.any(M):
        # Empty mask guard: avoid calling edt(~M_pad) on an all-True array.
        C = np.zeros((height, width), dtype=np.bool_)
        D = np.zeros((height, width), dtype=np.bool_)
        opening = np.zeros((height, width), dtype=np.bool_)
    else:
        pad = r_band + 1
        M_pad = np.pad(M, pad_width=pad, mode="constant", constant_values=False)

        C_pad = distance_transform_edt(M_pad) > r_core
        D_pad = distance_transform_edt(~M_pad) <= r_band

        C = np.ascontiguousarray(C_pad[pad : pad + height, pad : pad + width], dtype=np.bool_)
        D = np.ascontiguousarray(D_pad[pad : pad + height, pad : pad + width], dtype=np.bool_)

        # A.2 empty-core guard: if C is empty, opening = empty set (never call edt(~C_pad)).
        if not np.any(C_pad):
            opening = np.zeros((height, width), dtype=np.bool_)
        else:
            opening_pad = distance_transform_edt(~C_pad) <= r_core
            opening = np.ascontiguousarray(
                opening_pad[pad : pad + height, pad : pad + width], dtype=np.bool_
            )

    band = np.ascontiguousarray(D & (~C), dtype=np.bool_)
    background = np.ascontiguousarray(~D, dtype=np.bool_)
    T = np.ascontiguousarray(M & (~opening), dtype=np.bool_)

    # A.3 thin regions: 8-connected components of T with |T_i| >= thin_min_px
    thin_label_map = np.zeros((height, width), dtype=np.int32)
    thin_regions_list: list[ThinRegionInfo] = []

    if np.any(T):
        raw_labels, num_features = label(T, structure=_EIGHT_CONNECTED)
        candidates: list[tuple[int, int, int, int, int, int]] = []
        for comp_id in range(1, num_features + 1):
            ys, xs = np.nonzero(raw_labels == comp_id)
            area = int(ys.size)
            if area >= thin_min_px:
                x0 = int(xs.min())
                y0 = int(ys.min())
                x1 = int(xs.max()) + 1
                y1 = int(ys.max()) + 1
                candidates.append((y0, x0, x1, y1, area, comp_id))
        # Deterministic ordering by (top, left)
        candidates.sort(key=lambda item: (item[0], item[1]))
        for out_idx, (y0, x0, x1, y1, area, comp_id) in enumerate(candidates, start=1):
            thin_label_map[raw_labels == comp_id] = out_idx
            thin_regions_list.append(
                ThinRegionInfo(
                    id=f"thin_{out_idx}",
                    area_px=area,
                    bbox=(x0, y0, x1, y1),
                )
            )

    return ZoneMap(
        height=height,
        width=width,
        r_core_px=r_core,
        r_band_px=r_band,
        thin_min_px=int(thin_min_px),
        config_version=CONFIG_VERSION,
        M=M,
        C=C,
        D=D,
        band=band,
        background=background,
        opening=opening,
        T=T,
        thin_label_map=thin_label_map,
        thin_regions=tuple(thin_regions_list),
        area_M=int(np.count_nonzero(M)),
        area_C=int(np.count_nonzero(C)),
        area_D=int(np.count_nonzero(D)),
        area_band=int(np.count_nonzero(band)),
        area_background=int(np.count_nonzero(background)),
        area_opening=int(np.count_nonzero(opening)),
        hash_M=_hash_bool_mask(M, "M"),
        hash_core=_hash_bool_mask(C, "core"),
        hash_band=_hash_bool_mask(band, "band"),
        hash_background=_hash_bool_mask(background, "background"),
    )
