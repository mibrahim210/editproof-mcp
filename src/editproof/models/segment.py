"""CPU segmentation wrapper using u2netp on onnxruntime (Proposal A.1; Tech Stack §2, §4).

- Apache-2.0 u2netp weights pinned by SHA-256 (`config.SEGMENT_WEIGHTS_SHA256`).
- Refuses to load on any SHA-256 hash mismatch.
- No rembg dependency.
- Returns a soft uint8 mask at source resolution; binarisation happens in `core/zones.py`.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import onnxruntime as ort
from PIL import Image

from editproof.config import SEGMENT_MODEL, SEGMENT_WEIGHTS_SHA256
from editproof.core.types import EditProofError

U2NETP_DOWNLOAD_URL = (
    "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx"
)
_MODEL_INPUT_SIZE = 320
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_SESSION_CACHE: dict[tuple[str, str], ort.InferenceSession] = {}


@dataclass(frozen=True)
class SegmentationResult:
    """Soft segmentation mask at source resolution with provenance metadata."""

    soft_mask: np.ndarray  # uint8 (H, W) in [0, 255]
    model: str
    weights_sha256: str
    runtime_version: str
    scale: dict[str, Any]


def file_sha256(path: Path) -> str:
    """Stream-compute lowercase hex SHA-256 of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_weights_hash(weights_path: Path, expected_sha256: str) -> str:
    """Verify weights file SHA-256; refuse to load on mismatch."""
    if not weights_path.is_file():
        raise EditProofError(
            "INVALID_INPUT",
            f"Segmentation weights file not found: {weights_path}",
        )
    actual = file_sha256(weights_path)
    if actual.lower() != expected_sha256.lower():
        raise EditProofError(
            "INVALID_INPUT",
            f"Segmentation weights SHA-256 mismatch for {weights_path.name}: "
            f"expected {expected_sha256}, got {actual}. Refusing to load.",
        )
    return actual


def resolve_weights_path(weights_path: Path | None = None) -> Path:
    """Resolve u2netp.onnx path from argument, env, or default data/weights directory."""
    if weights_path is not None:
        return Path(weights_path)
    env_path = os.environ.get("SEGMENT_WEIGHTS_PATH")
    if env_path:
        return Path(env_path)
    data_root = Path(os.environ.get("DATA_ROOT", "./data"))
    return data_root / "weights" / "u2netp.onnx"


def ensure_u2netp_weights(
    weights_path: Path | None = None,
    *,
    expected_sha256: str | None = None,
    allow_download: bool = True,
) -> Path:
    """Ensure u2netp.onnx exists locally and matches the pinned SHA-256."""
    target = resolve_weights_path(weights_path)
    expected = expected_sha256 or os.environ.get(
        "SEGMENT_WEIGHTS_SHA256", SEGMENT_WEIGHTS_SHA256
    )

    if target.is_file():
        verify_weights_hash(target, expected)
        return target

    if not allow_download:
        raise EditProofError(
            "INVALID_INPUT",
            f"u2netp weights not found at {target} and auto-download is disabled.",
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_u2netp_")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            with httpx.stream(
                "GET",
                U2NETP_DOWNLOAD_URL,
                follow_redirects=True,
                timeout=30.0,
            ) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_bytes(chunk_size=65536):
                    fh.write(chunk)
        verify_weights_hash(tmp_path, expected)
        os.replace(tmp_path, target)
    except EditProofError:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        tmp_path.unlink(missing_ok=True)
        raise EditProofError(
            "INVALID_INPUT",
            f"Failed to download u2netp weights from {U2NETP_DOWNLOAD_URL}: {exc}",
        ) from exc

    return target


def load_u2netp_session(
    weights_path: Path | None = None,
    *,
    expected_sha256: str | None = None,
    allow_download: bool = True,
) -> tuple[ort.InferenceSession, str]:
    """Verify weights SHA-256 and return a cached CPU onnxruntime InferenceSession."""
    expected = expected_sha256 or os.environ.get(
        "SEGMENT_WEIGHTS_SHA256", SEGMENT_WEIGHTS_SHA256
    )
    resolved = ensure_u2netp_weights(
        weights_path, expected_sha256=expected, allow_download=allow_download
    )
    actual_sha = verify_weights_hash(resolved, expected)
    cache_key = (str(resolved.resolve()), actual_sha)
    if cache_key not in _SESSION_CACHE:
        _SESSION_CACHE[cache_key] = ort.InferenceSession(
            str(resolved),
            providers=["CPUExecutionProvider"],
        )
    return _SESSION_CACHE[cache_key], actual_sha


def preprocess_u2netp(rgb: np.ndarray) -> np.ndarray:
    """Resize canonical uint8 RGB (H, W, 3) to 320x320, normalise, and return float32 NCHW."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise EditProofError("INVALID_INPUT", "Expected canonical uint8 (H, W, 3) RGB array.")
    img = Image.fromarray(rgb, mode="RGB").resize(
        (_MODEL_INPUT_SIZE, _MODEL_INPUT_SIZE),
        resample=Image.Resampling.BILINEAR,
    )
    arr = np.asarray(img, dtype=np.float32) / np.float32(255.0)
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    chw = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(chw[np.newaxis, :, :, :], dtype=np.float32)


def postprocess_u2netp(raw_output: np.ndarray, target_height: int, target_width: int) -> np.ndarray:
    """Min-max scale first output float32[1,1,320,320] to [0, 255] and upscale bilinearly to (H, W)."""
    pred = np.asarray(raw_output, dtype=np.float32)
    if pred.ndim == 4:
        pred = pred[0, 0]
    elif pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2:
        raise EditProofError("INVALID_INPUT", f"Unexpected u2netp output shape: {raw_output.shape}.")

    pmin = float(pred.min())
    pmax = float(pred.max())
    if pmax > pmin:
        scaled = (pred - pmin) / (pmax - pmin) * np.float32(255.0)
    else:
        scaled = np.zeros_like(pred, dtype=np.float32)

    pil_soft = Image.fromarray(scaled.astype(np.float32), mode="F").resize(
        (target_width, target_height),
        resample=Image.Resampling.BILINEAR,
    )
    arr = np.clip(np.rint(np.asarray(pil_soft, dtype=np.float32)), 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def segment_image(
    rgb: np.ndarray,
    *,
    model: str = SEGMENT_MODEL,
    weights_path: Path | None = None,
    expected_sha256: str | None = None,
    allow_download: bool = True,
) -> SegmentationResult:
    """Run CPU u2netp inference and return a soft uint8 mask at source resolution (Tech Stack §4)."""
    if model != "u2netp":
        raise EditProofError(
            "INVALID_INPUT",
            f"Unsupported segmentation model {model!r}; only 'u2netp' is enabled in this build.",
        )

    height, width, _ = rgb.shape
    session, actual_sha = load_u2netp_session(
        weights_path,
        expected_sha256=expected_sha256,
        allow_download=allow_download,
    )
    inp = preprocess_u2netp(rgb)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: inp})
    soft_mask = postprocess_u2netp(outputs[0], height, width)

    return SegmentationResult(
        soft_mask=soft_mask,
        model=model,
        weights_sha256=actual_sha,
        runtime_version=f"onnxruntime:{ort.__version__}",
        scale={
            "model_width": _MODEL_INPUT_SIZE,
            "model_height": _MODEL_INPUT_SIZE,
            "source_width": width,
            "source_height": height,
            "scale_x": round(width / _MODEL_INPUT_SIZE, 6),
            "scale_y": round(height / _MODEL_INPUT_SIZE, 6),
        },
    )
