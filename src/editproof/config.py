"""Frozen MVP constants and configuration for EditProof (Proposal Appendix A).

Only this module holds policy thresholds and CONFIG_VERSION.
After the Saturday 21:00 CET freeze, any change to these constants requires
a CONFIG_VERSION bump.
"""

from __future__ import annotations

PACKAGE_VERSION: str = "0.1.0"
CONFIG_VERSION: str = "0.2.0-mvp"

# A.1 Segmentation
SEGMENT_MODEL: str = "u2netp"
SEGMENT_WEIGHTS_SHA256: str = (
    "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
)
MASK_BINARIZE_THRESHOLD: int = 128

# A.2 Morphology (exact integer half-up rounding, no floats):
#   r_core = max(2, (3 * s + 500) // 1000)
#   r_band = max(3, (4 * s + 500) // 1000)
# where s = min(H, W). Integer half-up avoids float representation and
# banker's-rounding drift at exact .5 boundaries (e.g. s = 1500, 3500).
R_CORE_NUM: int = 3
R_CORE_DEN: int = 1000
R_CORE_MIN_PX: int = 2
R_BAND_NUM: int = 4
R_BAND_DEN: int = 1000
R_BAND_MIN_PX: int = 3

# A.3 Thin-structure check (opening residue T = M \ opening):
# Exact integer half-up rounding, no floats:
#   thin_min_px = max(25, (H * W * 2 + 50000) // 100000)
# 8-connectivity so a diagonal strap stays one region; 4-connectivity would
# split it into fragments below thin_min_px that are never alpha-checked.
THIN_MIN_NUM: int = 2
THIN_MIN_DEN: int = 100000
THIN_MIN_PX: int = 25
THIN_CONNECTIVITY: int = 8

# A.4 Opacity checks inside M
LOW_ALPHA_THRESHOLD: int = 128
THIN_ZERO_ALPHA_REJECT_FRACTION: float = 0.25
THIN_LOW_ALPHA_REVIEW_FRACTION: float = 0.10
M_LOW_ALPHA_REVIEW_FRACTION: float = 0.02

# A.5 Zone proportions
MIN_CORE_TO_MASK_RATIO: float = 0.50
MAX_BAND_TO_MASK_RATIO: float = 0.50

# A.7 Segmentation uncertainty flag (64 <= soft_mask <= 192 within D)
UNCERTAIN_LOW: int = 64
UNCERTAIN_HIGH: int = 192
UNCERTAIN_REVIEW_FRACTION: float = 0.15

# A.9 Session & resource limits
MAX_CANDIDATES_PER_IMAGE: int = 2
MAX_IMAGES_PER_SESSION: int = 12
MAX_LONG_SIDE_PX: int = 4096
MAX_BODY_BYTES: int = 16 * 1024 * 1024
RETENTION_HOURS: int = 24
