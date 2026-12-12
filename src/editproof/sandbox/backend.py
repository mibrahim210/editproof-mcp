"""Verification execution backends: LocalBackend (default) and SandcoveryBackend (Tech Stack §4).

Contract:
- `VERIFY_BACKEND`: `local` (default) or `sandcovery`
- `VERIFY_FALLBACK`: `none` (default) or `local`
- `SANDCOVERY_API_KEY`: server-side env var only (never hardcoded, logged, or returned)
- 30 s timeout on sandbox execution
- On any sandbox error or timeout:
  - When `VERIFY_FALLBACK=none`: raises `EditProofError("SANDBOX_UNAVAILABLE", ...)` (no verdict issued)
  - When `VERIFY_FALLBACK=local`: falls back to `LocalBackend` and sets `fallback_used=True` so the report discloses it
- Runs the exact same pinned `core/` verifier code (`verify.py`, `policy.py`, `zones.py`,
  `placement.py`, `canonical.py`, `types.py`, `config.py`; never uploads `compose.py`).
"""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image

from editproof.core.canonical import encode_rgb_png
from editproof.core.placement import Placement
from editproof.core.types import EditProofError, Finding
from editproof.core.verify import VerificationResult, verify_candidate_bytes
from editproof.core.zones import ZoneMap

SANDBOX_TIMEOUT_SECONDS: int = 30
_REMOTE_WORK_DIR = "/tmp/editproof_verify"

# Verifier-side modules uploaded to the ephemeral sandbox (compose.py intentionally excluded)
_PINNED_CORE_FILES: tuple[str, ...] = (
    "config.py",
    "core/__init__.py",
    "core/types.py",
    "core/canonical.py",
    "core/zones.py",
    "core/placement.py",
    "core/policy.py",
    "core/verify.py",
)

_SANDBOX_RUNNER_SCRIPT = '''"""In-sandbox verifier entrypoint running pinned editproof.core.verify."""
import base64
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, "/tmp/editproof_verify/src")

import numpy as np
from PIL import Image

from editproof.core.canonical import canonicalize_image, encode_rgb_png
from editproof.core.placement import Placement
from editproof.core.verify import verify_candidate_bytes
from editproof.core.zones import compute_zones


def main() -> None:
    work = Path("/tmp/editproof_verify")
    params = json.loads((work / "params.json").read_text(encoding="utf-8"))

    src_canon = canonicalize_image((work / "source.png").read_bytes(), require_png=True)
    mask_arr = np.ascontiguousarray(
        np.asarray(Image.open(io.BytesIO((work / "mask.png").read_bytes())).convert("L"), dtype=np.uint8)
    )
    zones = compute_zones(mask_arr)
    cand_bytes = (work / "candidate.png").read_bytes()
    alpha_path = work / "alpha.png"
    alpha_bytes = alpha_path.read_bytes() if alpha_path.is_file() else None

    placement = Placement(**params["placement"])
    bg = tuple(int(c) for c in params["background_rgb"])
    use_soft = bool(params.get("use_soft_mask", False))

    res = verify_candidate_bytes(
        src_canon.rgb,
        zones,
        cand_bytes,
        placement,
        bg,
        alpha_png_bytes=alpha_bytes,
        soft_mask=mask_arr if use_soft else None,
        uncertainty_na_reason=str(params.get("uncertainty_na_reason", "")),
        unsupported_material=bool(params.get("unsupported_material", False)),
        unsupported_material_reason=str(params.get("unsupported_material_reason", "")),
    )

    diff_b64 = base64.b64encode(encode_rgb_png(res.diff_rgb)).decode("ascii") if res.diff_rgb is not None else None
    out = {
        "verdict": res.verdict,
        "checks": [c.model_dump() for c in res.checks],
        "verified_output_sha256": res.verified_output_sha256,
        "config_version": res.config_version,
        "diff_png_b64": diff_b64,
    }
    (work / "result.json").write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


@dataclass(frozen=True)
class VerifyInputs:
    """All inputs needed to run verification identically locally or in a sandbox."""

    source_rgb: np.ndarray
    zones: ZoneMap
    mask_array: np.ndarray  # uint8 (H, W)
    candidate_png_bytes: bytes
    placement: Placement
    background_rgb: tuple[int, int, int]
    alpha_png_bytes: bytes | None = None
    use_soft_mask: bool = False
    uncertainty_na_reason: str = ""
    unsupported_material: bool = False
    unsupported_material_reason: str = ""


@dataclass(frozen=True)
class BackendVerificationResult:
    """VerificationResult annotated with execution backend provenance."""

    result: VerificationResult
    backend: Literal["local", "sandcovery"]
    sandbox_run_id: str | None = None
    fallback_used: bool = False
    fallback_reason: str | None = None


class VerifyBackend(Protocol):
    """Pluggable verification execution backend."""

    def verify(self, inputs: VerifyInputs) -> BackendVerificationResult: ...


class LocalBackend:
    """In-process deterministic verification backend (default)."""

    def verify(self, inputs: VerifyInputs) -> BackendVerificationResult:
        res = verify_candidate_bytes(
            inputs.source_rgb,
            inputs.zones,
            inputs.candidate_png_bytes,
            inputs.placement,
            inputs.background_rgb,
            alpha_png_bytes=inputs.alpha_png_bytes,
            soft_mask=inputs.mask_array if inputs.use_soft_mask else None,
            uncertainty_na_reason=inputs.uncertainty_na_reason,
            unsupported_material=inputs.unsupported_material,
            unsupported_material_reason=inputs.unsupported_material_reason,
        )
        return BackendVerificationResult(
            result=res,
            backend="local",
            sandbox_run_id=None,
            fallback_used=False,
        )


def _encode_gray_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()


class SandcoveryBackend:
    """Ephemeral Sandcovery sandbox backend using `sandcovery` SDK (`SANDCOVERY_API_KEY`).

    Uploads source canonical PNG, mask PNG, optional alpha PNG, candidate PNG, and the
    pinned verifier-side `core/` files to an ephemeral sandbox, executes the same
    verifier with a 30 s timeout, and parses the JSON result.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout_seconds: int = SANDBOX_TIMEOUT_SECONDS,
        fallback: Literal["none", "local"] | None = None,
        template_id: str | None = None,
        image: str | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.environ.get("SANDCOVERY_API_KEY", "").strip()
        self._timeout_seconds = int(timeout_seconds)
        env_fb = os.environ.get("VERIFY_FALLBACK", "none").strip().lower()
        self._fallback: Literal["none", "local"] = (
            fallback if fallback is not None else ("local" if env_fb == "local" else "none")
        )
        self._template_id = template_id or os.environ.get("SANDCOVERY_TEMPLATE_ID", "").strip() or None
        self._image = image or os.environ.get("SANDCOVERY_IMAGE", "").strip() or None
        self._local = LocalBackend()

    def _handle_failure(self, reason: str, sandbox_id: str | None = None) -> BackendVerificationResult:
        if self._fallback == "local":
            local_res = self._local.verify(self._last_inputs)  # type: ignore[attr-defined]
            return BackendVerificationResult(
                result=local_res.result,
                backend="local",
                sandbox_run_id=sandbox_id,
                fallback_used=True,
                fallback_reason=reason,
            )
        raise EditProofError("SANDBOX_UNAVAILABLE", reason)

    def _run_in_sandbox(self, inputs: VerifyInputs) -> BackendVerificationResult:
        if not self._api_key:
            raise EditProofError(
                "SANDBOX_UNAVAILABLE",
                "SANDCOVERY_API_KEY is not set; cannot execute verification in Sandcovery sandbox.",
            )

        try:
            from sandcovery import Sandcovery
        except ImportError as exc:
            raise EditProofError(
                "SANDBOX_UNAVAILABLE",
                f"sandcovery package is not installed: {exc}",
            ) from exc

        pkg_root = Path(__file__).resolve().parent.parent
        client = Sandcovery(api_key=self._api_key, timeout=float(self._timeout_seconds))
        sandbox_id: str | None = None
        try:
            create_kwargs: dict[str, Any] = {
                "ttl_seconds": 120,
                "egress": {"mode": "deny_all"},
            }
            if self._template_id:
                create_kwargs["template_id"] = self._template_id
            elif self._image:
                create_kwargs["image"] = self._image

            sb = client.sandboxes.create(**create_kwargs)
            sandbox_id = str(sb.id)

            # Upload minimal package __init__.py and pinned verifier-side core/ files
            client.sandboxes.write_file(
                sandbox_id,
                f"{_REMOTE_WORK_DIR}/src/editproof/__init__.py",
                '"""Pinned verifier subset."""\n',
            )
            for rel in _PINNED_CORE_FILES:
                content = (pkg_root / rel).read_bytes()
                client.sandboxes.write_file(
                    sandbox_id,
                    f"{_REMOTE_WORK_DIR}/src/editproof/{rel}",
                    content,
                )

            # Upload verification inputs
            client.sandboxes.write_file(
                sandbox_id, f"{_REMOTE_WORK_DIR}/source.png", encode_rgb_png(inputs.source_rgb)
            )
            client.sandboxes.write_file(
                sandbox_id, f"{_REMOTE_WORK_DIR}/mask.png", _encode_gray_png(inputs.mask_array)
            )
            client.sandboxes.write_file(
                sandbox_id, f"{_REMOTE_WORK_DIR}/candidate.png", inputs.candidate_png_bytes
            )
            if inputs.alpha_png_bytes is not None:
                client.sandboxes.write_file(
                    sandbox_id, f"{_REMOTE_WORK_DIR}/alpha.png", inputs.alpha_png_bytes
                )

            params = {
                "placement": inputs.placement.model_dump(),
                "background_rgb": list(inputs.background_rgb),
                "use_soft_mask": inputs.use_soft_mask,
                "uncertainty_na_reason": inputs.uncertainty_na_reason,
                "unsupported_material": inputs.unsupported_material,
                "unsupported_material_reason": inputs.unsupported_material_reason,
            }
            client.sandboxes.write_file(
                sandbox_id, f"{_REMOTE_WORK_DIR}/params.json", json.dumps(params)
            )
            client.sandboxes.write_file(
                sandbox_id, f"{_REMOTE_WORK_DIR}/_run_verify.py", _SANDBOX_RUNNER_SCRIPT
            )

            exec_res = client.sandboxes.exec(
                sandbox_id,
                f"python3 {_REMOTE_WORK_DIR}/_run_verify.py",
                timeout_seconds=self._timeout_seconds,
            )
            if exec_res.exit_code != 0:
                raise EditProofError(
                    "SANDBOX_UNAVAILABLE",
                    f"Sandbox verifier exited with code {exec_res.exit_code}: {exec_res.stderr[:400]}",
                )

            raw_result = client.sandboxes.read_file(sandbox_id, f"{_REMOTE_WORK_DIR}/result.json")
            data = json.loads(raw_result.decode("utf-8"))

            diff_rgb: np.ndarray | None = None
            if data.get("diff_png_b64"):
                diff_bytes = base64.b64decode(data["diff_png_b64"])
                diff_rgb = np.ascontiguousarray(
                    np.asarray(Image.open(io.BytesIO(diff_bytes)).convert("RGB"), dtype=np.uint8)
                )

            ver_res = VerificationResult(
                verdict=data["verdict"],
                checks=tuple(Finding(**c) for c in data["checks"]),
                verified_output_sha256=data["verified_output_sha256"],
                config_version=data["config_version"],
                diff_rgb=diff_rgb,
            )
            return BackendVerificationResult(
                result=ver_res,
                backend="sandcovery",
                sandbox_run_id=sandbox_id,
                fallback_used=False,
            )
        finally:
            if sandbox_id is not None:
                try:
                    client.sandboxes.destroy(sandbox_id)
                except Exception:
                    pass
            try:
                client.close()
            except Exception:
                pass

    def verify(self, inputs: VerifyInputs) -> BackendVerificationResult:
        self._last_inputs = inputs
        try:
            return self._run_in_sandbox(inputs)
        except EditProofError as exc:
            if exc.code == "SANDBOX_UNAVAILABLE":
                return self._handle_failure(exc.message)
            raise
        except Exception as exc:
            return self._handle_failure(f"Sandcovery sandbox verification failed: {exc}")


def get_verify_backend(
    *,
    backend_name: str | None = None,
    fallback: Literal["none", "local"] | None = None,
) -> VerifyBackend:
    """Resolve the active VerifyBackend from VERIFY_BACKEND env var (default 'local')."""
    selected = (backend_name or os.environ.get("VERIFY_BACKEND", "local")).strip().lower()
    if selected == "local":
        return LocalBackend()
    if selected == "sandcovery":
        return SandcoveryBackend(fallback=fallback)
    raise EditProofError(
        "INVALID_INPUT",
        f"Unsupported VERIFY_BACKEND={selected!r}; expected 'local' or 'sandcovery'.",
    )
