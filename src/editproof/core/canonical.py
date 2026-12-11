"""Canonical image decoding and hashing (Proposal §6.1, A.9; Tech Stack §4).

Must not silently flatten transparency or resize oversized images.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError
from PIL import __version__ as PILLOW_VERSION

from editproof.config import MAX_LONG_SIDE_PX
from editproof.core.types import EditProofError

_ALPHA_MODES = frozenset({"RGBA", "LA", "PA", "RGBa", "La"})
_EXIF_ORIENTATION_TAG = 274


@dataclass(frozen=True)
class CanonicalImage:
    """Decoded 8-bit sRGB RGB canonical image with provenance metadata."""

    rgb: np.ndarray  # shape (H, W, 3), dtype uint8, C-contiguous
    width: int
    height: int
    upload_sha256: str
    canonical_sha256: str
    png_bytes: bytes
    conversions: tuple[str, ...]
    source_format: str
    pillow_version: str = PILLOW_VERSION


def sha256_bytes(data: bytes) -> str:
    """Lowercase hex SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def canonical_rgb_sha256(rgb: np.ndarray) -> str:
    """Deterministic SHA-256 over canonical decoded 8-bit RGB pixel values and dimensions."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise EditProofError(
            "INVALID_INPUT",
            f"Expected uint8 (H, W, 3) RGB array, got shape={rgb.shape} dtype={rgb.dtype}",
        )
    h, w, _ = rgb.shape
    contig = np.ascontiguousarray(rgb, dtype=np.uint8)
    hasher = hashlib.sha256()
    hasher.update(f"editproof:rgb:v1:{h}:{w}:".encode("ascii"))
    hasher.update(contig.tobytes())
    return hasher.hexdigest()


def encode_rgb_png(rgb: np.ndarray) -> bytes:
    """Encode a canonical uint8 (H, W, 3) RGB array as an opaque PNG."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise EditProofError(
            "INVALID_INPUT",
            f"Expected uint8 (H, W, 3) RGB array, got shape={rgb.shape} dtype={rgb.dtype}",
        )
    img = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _has_transparency(img: Image.Image) -> bool:
    if img.mode in _ALPHA_MODES:
        return True
    if "transparency" in img.info:
        return True
    return bool(getattr(img, "has_transparency_data", False))


def _png_ihdr_bit_depth(raw: bytes) -> int | None:
    """Read PNG IHDR bit depth from raw header bytes if valid PNG signature + IHDR."""
    if len(raw) >= 25 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        return int(raw[24])
    return None


def canonicalize_image(
    raw_bytes: bytes,
    *,
    max_long_side: int = MAX_LONG_SIDE_PX,
    require_png: bool = False,
) -> CanonicalImage:
    """Decode raw bytes to canonical 8-bit sRGB RGB.

    Rejects:
    - Non-image or corrupt payloads (`INVALID_INPUT`)
    - Non-PNG inputs when `require_png=True` (`UNSUPPORTED_IMAGE`)
    - Animated / multi-frame images (`UNSUPPORTED_IMAGE`)
    - Images with alpha channels or transparency (`UNSUPPORTED_IMAGE`)
    - Images exceeding `max_long_side` on either axis (`UNSUPPORTED_IMAGE`, never resized)
    """
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise EditProofError("INVALID_INPUT", "Image payload is empty.")

    raw = bytes(raw_bytes)
    upload_hash = sha256_bytes(raw)
    conversions: list[str] = [f"pillow:{PILLOW_VERSION}"]

    try:
        img = Image.open(io.BytesIO(raw))
    except Image.DecompressionBombError as exc:
        raise EditProofError(
            "UNSUPPORTED_IMAGE",
            f"Image exceeds safe pixel decompression limit: {exc}",
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise EditProofError("INVALID_INPUT", f"Unable to decode image: {exc}") from exc

    source_format = (img.format or "UNKNOWN").upper()
    if require_png and source_format != "PNG":
        raise EditProofError(
            "UNSUPPORTED_IMAGE",
            f"Candidate must be PNG; received {source_format}.",
        )

    # Check header dimensions BEFORE full pixel decode (A.9 DoS hygiene: reject without decoding)
    hdr_w, hdr_h = img.size
    if hdr_w <= 0 or hdr_h <= 0:
        raise EditProofError("INVALID_INPUT", f"Invalid image dimensions: {hdr_w}x{hdr_h}.")
    if max(hdr_w, hdr_h) > max_long_side:
        raise EditProofError(
            "UNSUPPORTED_IMAGE",
            f"Image dimensions {hdr_w}x{hdr_h} exceed max long side {max_long_side} px; oversized images are rejected, not resized.",
        )

    if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
        raise EditProofError(
            "UNSUPPORTED_IMAGE",
            "Animated or multi-frame images are not supported; supply a single opaque still image.",
        )

    if _has_transparency(img):
        raise EditProofError(
            "UNSUPPORTED_IMAGE",
            f"Images with transparency (mode={img.mode}) are not supported; transparency is never silently flattened.",
        )

    # Reject 16-bit inputs conservatively (MVP accepts 8-bit sRGB still images only; §6.1)
    ihdr_bit_depth = _png_ihdr_bit_depth(raw) if source_format == "PNG" else None
    is_16bit_mode = img.mode.startswith("I;16") or img.mode == "I"
    if ihdr_bit_depth == 16 or is_16bit_mode:
        raise EditProofError(
            "UNSUPPORTED_IMAGE",
            "16-bit images are not supported; supply an 8-bit sRGB image (never silently narrowed).",
        )

    try:
        img.load()
    except Image.DecompressionBombError as exc:
        raise EditProofError(
            "UNSUPPORTED_IMAGE",
            f"Image exceeds safe pixel decompression limit: {exc}",
        ) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise EditProofError("INVALID_INPUT", f"Unable to decode image pixels: {exc}") from exc

    # Apply EXIF orientation once
    exif = img.getexif()
    orientation = exif.get(_EXIF_ORIENTATION_TAG, 1) if exif else 1
    if orientation != 1:
        img = ImageOps.exif_transpose(img)
        conversions.append(f"exif_transpose:orientation={orientation}")

    width, height = img.size
    if width <= 0 or height <= 0:
        raise EditProofError("INVALID_INPUT", f"Invalid image dimensions: {width}x{height}.")
    if max(width, height) > max_long_side:
        raise EditProofError(
            "UNSUPPORTED_IMAGE",
            f"Image dimensions {width}x{height} exceed max long side {max_long_side} px; oversized images are rejected, not resized.",
        )

    # Convert to 8-bit sRGB RGB and record profile / mode conversion
    icc_profile = img.info.get("icc_profile")
    if icc_profile:
        try:
            src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_profile))
            srgb_profile = ImageCms.createProfile("sRGB")
            if img.mode not in ("RGB", "L", "CMYK"):
                orig_mode = img.mode
                img = img.convert("RGB")
                conversions.append(f"mode:{orig_mode}->RGB")
            img = ImageCms.profileToProfile(
                img,
                src_profile,
                srgb_profile,
                outputMode="RGB",
            )
            conversions.append("icc_profile->sRGB")
        except Exception as exc:
            raise EditProofError(
                "UNSUPPORTED_IMAGE",
                f"Failed to convert embedded ICC profile to sRGB: {exc}",
            ) from exc

    if img.mode != "RGB":
        orig_mode = img.mode
        img = img.convert("RGB")
        conversions.append(f"mode:{orig_mode}->RGB")

    rgb = np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
    if rgb.shape != (height, width, 3):
        raise EditProofError(
            "INVALID_INPUT",
            f"Decoded array shape {rgb.shape} does not match image size {width}x{height}.",
        )

    canon_hash = canonical_rgb_sha256(rgb)
    png_bytes = encode_rgb_png(rgb)

    return CanonicalImage(
        rgb=rgb,
        width=width,
        height=height,
        upload_sha256=upload_hash,
        canonical_sha256=canon_hash,
        png_bytes=png_bytes,
        conversions=tuple(conversions),
        source_format=source_format,
    )
