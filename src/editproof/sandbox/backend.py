"""Verification execution backends: LocalBackend (default) and SandcoveryBackend.

Contract:
- `VERIFY_BACKEND`: `local` (default) or `sandcovery`
- `VERIFY_FALLBACK`: `none` (default) or `local`
- `SANDCOVERY_API_KEY`: server-side env var only (never hardcoded, logged, or returned)
- `SANDCOVERY_EGRESS`: fail-closed; accepts only `deny_all` (default; unset or empty also means `deny_all`)
  or explicit opt-out `allow_all`. Any other value raises `EditProofError("INVALID_INPUT")` at startup;
  `allow_all` weakens sandbox isolation and is strictly opt-in only. Recorded in every verification report.
- Single overall 30 s deadline per verification across create, uploads, exec, and read,
  scaling each Sandcovery HTTP call timeout to the remaining budget
  (sandbox destruction is still attempted in `finally` even after deadline expiry)
- All verifier exceptions inside the sandbox (both `EditProofError` and unexpected exceptions)
  are caught and returned as structured data (`{"error": code, "type": ..., "message": ...}`)
  and re-raised directly without ever falling back to host decoding
- Only transport, timeout/deadline, sandbox-lifecycle, or remote-result-validation failures
  trigger `SANDBOX_UNAVAILABLE` (or `LocalBackend` fallback with `fallback_used=True` when `VERIFY_FALLBACK=local`)
- Host hash verification: when the sandbox returns a non-null `verified_output_sha256`,
  the host decodes the candidate PNG once via `canonicalize_image(..., require_png=True)`
  solely to verify that the remote hash matches the host's canonical hash of the candidate
- Raw sandbox stderr is logged server-side (truncated) only and never exposed in client-facing errors
- Runs the exact same pinned `core/` verifier code (`verify.py`, `policy.py`, `zones.py`,
  `placement.py`, `canonical.py`, `types.py`, `config.py`; never uploads `compose.py`).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import shlex
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from editproof.config import CONFIG_VERSION
from editproof.core.canonical import canonicalize_image, encode_rgb_png, sha256_bytes
from editproof.core.placement import Placement
from editproof.core.types import EditProofError, ErrorCode, Finding, Verdict
from editproof.core.verify import VerificationResult, verify_candidate_bytes
from editproof.core.zones import ZoneMap

logger = logging.getLogger(__name__)

SANDBOX_TIMEOUT_SECONDS: int = 30
_DESTROY_TIMEOUT_SECONDS: float = 5.0
_REMOTE_WORK_DIR = "/tmp/editproof_verify"

_VALID_ERROR_CODES: frozenset[str] = frozenset(
    {
        "INVALID_INPUT",
        "UNSUPPORTED_IMAGE",
        "ATTEMPT_LIMIT",
        "NOT_PASSED",
        "STALE_ARTIFACT",
        "SANDBOX_UNAVAILABLE",
        "VERIFIER_ERROR",
    }
)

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

from editproof.core.canonical import canonicalize_image, encode_rgb_png, sha256_bytes
from editproof.core.placement import Placement
from editproof.core.types import EditProofError
from editproof.core.verify import verify_candidate_bytes
from editproof.core.zones import compute_zones


def main() -> None:
    work = Path("/tmp/editproof_verify")
    try:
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
            "checks": [c.model_dump(mode="json") for c in res.checks],
            "verified_output_sha256": res.verified_output_sha256,
            "candidate_file_sha256": sha256_bytes(cand_bytes),
            "config_version": res.config_version,
            "diff_png_b64": diff_b64,
        }
    except EditProofError as exc:
        out = {
            "error": exc.code,
            "type": type(exc).__name__,
            "message": exc.message[:200],
        }
    except Exception as exc:
        out = {
            "error": "VERIFIER_ERROR",
            "type": type(exc).__name__,
            "message": str(exc)[:200],
        }
    (work / "result.json").write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


class _RemoteVerificationPayload(BaseModel):
    """Strict host-side schema validation for results returned from a sandbox."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: Verdict
    checks: list[Finding]
    verified_output_sha256: str | None
    candidate_file_sha256: str
    config_version: str
    diff_png_b64: str | None = None

    @field_validator("checks")
    @classmethod
    def _non_empty_checks(cls, value: list[Finding]) -> list[Finding]:
        if not value:
            raise ValueError("Remote verification returned an empty checks list.")
        return value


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
    egress_mode: str = "not_applicable"
    fallback_used: bool = False
    fallback_reason: str | None = None


def resolve_sandcovery_egress_mode(raw: str | None = None) -> Literal["deny_all", "allow_all"]:
    """Fail-closed parser for SANDCOVERY_EGRESS: only 'deny_all' (default) or 'allow_all'."""
    val = os.environ.get("SANDCOVERY_EGRESS") if raw is None else raw
    if val is None or val.strip() == "":
        return "deny_all"
    cleaned = val.strip()
    if cleaned == "deny_all":
        return "deny_all"
    if cleaned == "allow_all":
        return "allow_all"
    raise EditProofError(
        "INVALID_INPUT",
        f"Invalid SANDCOVERY_EGRESS={cleaned!r}; must be 'deny_all' (default) or explicit opt-out 'allow_all'.",
    )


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
            egress_mode="not_applicable",
            fallback_used=False,
        )


def _encode_gray_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _remaining_seconds(deadline: float, stage: str, total_budget: int) -> float:
    rem = deadline - time.monotonic()
    if rem <= 0.0:
        raise EditProofError(
            "SANDBOX_UNAVAILABLE",
            f"Sandbox verification exceeded overall {total_budget}s deadline before {stage}.",
        )
    return rem


def _apply_remaining_timeout(client: Any, remaining: float) -> None:
    """Scale the underlying Sandcovery HTTP client timeout to the remaining overall budget."""
    http_client = getattr(client, "_http", None)
    if http_client is not None:
        http_client.timeout = max(0.1, float(remaining))


def _validate_remote_result(
    data: Any,
    inputs: VerifyInputs,
    sandbox_id: str,
    egress_mode: str,
) -> BackendVerificationResult:
    """Validate remote JSON payload, verdict, schema, config_version, and output hash on the host.

    Note: when the sandbox returns a non-null `verified_output_sha256`, the host decodes the
    candidate PNG once via `canonicalize_image(..., require_png=True)` solely to verify that
    the remote canonical hash matches the host's own canonical hash of the candidate.
    """
    if not isinstance(data, dict):
        raise EditProofError("SANDBOX_UNAVAILABLE", "Sandbox returned non-object JSON payload.")

    # Structured verifier error (including unexpected VERIFIER_ERROR):
    # re-raise directly as EditProofError and never fall back to host decoding.
    if "error" in data:
        raw_code = str(data.get("error", ""))
        err_type = str(data.get("type", "")).strip()
        raw_msg = str(data.get("message", "Verifier error inside sandbox."))[:200]
        message = f"{err_type}: {raw_msg}" if (raw_code == "VERIFIER_ERROR" and err_type) else raw_msg
        if raw_code in _VALID_ERROR_CODES and raw_code != "SANDBOX_UNAVAILABLE":
            raise EditProofError(raw_code, message)  # type: ignore[arg-type]
        raise EditProofError("SANDBOX_UNAVAILABLE", f"Sandbox returned invalid error code: {raw_code!r}")

    try:
        payload = _RemoteVerificationPayload.model_validate(data)
    except ValidationError as exc:
        raise EditProofError(
            "SANDBOX_UNAVAILABLE",
            f"Sandbox returned malformed verification result: {exc}",
        ) from exc

    if payload.config_version != CONFIG_VERSION:
        raise EditProofError(
            "SANDBOX_UNAVAILABLE",
            f"Sandbox config_version mismatch: expected {CONFIG_VERSION!r}, got {payload.config_version!r}.",
        )

    expected_file_sha = sha256_bytes(inputs.candidate_png_bytes)
    if payload.candidate_file_sha256 != expected_file_sha:
        raise EditProofError(
            "SANDBOX_UNAVAILABLE",
            f"Sandbox candidate file SHA-256 mismatch: expected {expected_file_sha}, got {payload.candidate_file_sha256}.",
        )

    if payload.verified_output_sha256 is None:
        if payload.verdict != "Reject":
            raise EditProofError(
                "SANDBOX_UNAVAILABLE",
                f"Sandbox returned verdict={payload.verdict!r} without verified_output_sha256.",
            )
    else:
        try:
            host_canon = canonicalize_image(inputs.candidate_png_bytes, require_png=True)
        except EditProofError as exc:
            raise EditProofError(
                "SANDBOX_UNAVAILABLE",
                f"Sandbox claimed verified_output_sha256 for a candidate the host could not decode as PNG: {exc.message}",
            ) from exc
        if payload.verified_output_sha256 != host_canon.canonical_sha256:
            raise EditProofError(
                "SANDBOX_UNAVAILABLE",
                f"Sandbox verified_output_sha256 mismatch: expected {host_canon.canonical_sha256}, got {payload.verified_output_sha256}.",
            )

    diff_rgb: np.ndarray | None = None
    if payload.diff_png_b64 is not None:
        try:
            diff_bytes = base64.b64decode(payload.diff_png_b64, validate=True)
            diff_rgb = np.ascontiguousarray(
                np.asarray(Image.open(io.BytesIO(diff_bytes)).convert("RGB"), dtype=np.uint8)
            )
        except Exception as exc:
            raise EditProofError(
                "SANDBOX_UNAVAILABLE",
                f"Sandbox returned invalid diff_png_b64 payload: {exc}",
            ) from exc

    ver_res = VerificationResult(
        verdict=payload.verdict,
        checks=tuple(payload.checks),
        verified_output_sha256=payload.verified_output_sha256,
        config_version=payload.config_version,
        diff_rgb=diff_rgb,
    )
    return BackendVerificationResult(
        result=ver_res,
        backend="sandcovery",
        sandbox_run_id=sandbox_id,
        egress_mode=egress_mode,
        fallback_used=False,
    )


class SandcoveryBackend:
    """Ephemeral Sandcovery sandbox backend using `sandcovery` SDK (`SANDCOVERY_API_KEY`).

    Uploads source canonical PNG, mask PNG, optional alpha PNG, candidate PNG, and the
    pinned verifier-side `core/` files to an ephemeral sandbox, executes the same
    verifier under a single overall 30 s deadline, validates the returned JSON result,
    and destroys the sandbox in `finally`.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout_seconds: int = SANDBOX_TIMEOUT_SECONDS,
        fallback: Literal["none", "local"] | None = None,
        template_id: str | None = None,
        snapshot_id: str | None = None,
        image: str | None = None,
        python_bin: str | None = None,
        egress_mode: str | None = None,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.environ.get("SANDCOVERY_API_KEY", "").strip()
        self._timeout_seconds = int(timeout_seconds)
        env_fb = os.environ.get("VERIFY_FALLBACK", "none").strip().lower()
        self._fallback: Literal["none", "local"] = (
            fallback if fallback is not None else ("local" if env_fb == "local" else "none")
        )
        self._template_id = template_id or os.environ.get("SANDCOVERY_TEMPLATE_ID", "").strip() or None
        self._snapshot_id = snapshot_id or os.environ.get("SANDCOVERY_SNAPSHOT_ID", "").strip() or None
        self._image = image or os.environ.get("SANDCOVERY_IMAGE", "").strip() or None
        self._python_bin = python_bin or os.environ.get("SANDCOVERY_PYTHON", "python3").strip() or "python3"
        self._egress_mode: Literal["deny_all", "allow_all"] = resolve_sandcovery_egress_mode(egress_mode)
        self._local = LocalBackend()

    def _handle_unavailable(
        self, inputs: VerifyInputs, reason: str, sandbox_id: str | None = None
    ) -> BackendVerificationResult:
        if self._fallback == "local":
            local_res = self._local.verify(inputs)
            return BackendVerificationResult(
                result=local_res.result,
                backend="local",
                sandbox_run_id=sandbox_id,
                egress_mode="not_applicable (local fallback)",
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

        deadline = time.monotonic() + float(self._timeout_seconds)
        pkg_root = Path(__file__).resolve().parent.parent
        client = Sandcovery(api_key=self._api_key, timeout=float(self._timeout_seconds))
        sandbox_id: str | None = None
        try:
            _apply_remaining_timeout(client, _remaining_seconds(deadline, "create", self._timeout_seconds))
            create_kwargs: dict[str, Any] = {
                "ttl_seconds": 120,
                "egress": {"mode": self._egress_mode},
            }
            if self._snapshot_id:
                create_kwargs["snapshot_id"] = self._snapshot_id
            elif self._template_id:
                create_kwargs["template_id"] = self._template_id
            elif self._image:
                create_kwargs["image"] = self._image

            sb = client.sandboxes.create(**create_kwargs)
            sandbox_id = str(sb.id)

            # Upload minimal package __init__.py and pinned verifier-side core/ files
            _apply_remaining_timeout(client, _remaining_seconds(deadline, "upload_code", self._timeout_seconds))
            client.sandboxes.write_file(
                sandbox_id,
                f"{_REMOTE_WORK_DIR}/src/editproof/__init__.py",
                '"""Pinned verifier subset."""\n',
            )
            for rel in _PINNED_CORE_FILES:
                _apply_remaining_timeout(client, _remaining_seconds(deadline, f"upload_{rel}", self._timeout_seconds))
                content = (pkg_root / rel).read_bytes()
                client.sandboxes.write_file(
                    sandbox_id,
                    f"{_REMOTE_WORK_DIR}/src/editproof/{rel}",
                    content,
                )

            # Upload verification inputs
            _apply_remaining_timeout(client, _remaining_seconds(deadline, "upload_inputs", self._timeout_seconds))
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

            rem_exec = _remaining_seconds(deadline, "exec", self._timeout_seconds)
            _apply_remaining_timeout(client, rem_exec)
            exec_res = client.sandboxes.exec(
                sandbox_id,
                f"{shlex.quote(self._python_bin)} {_REMOTE_WORK_DIR}/_run_verify.py",
                timeout_seconds=max(1, int(math.ceil(rem_exec))),
            )
            if exec_res.exit_code != 0:
                logger.warning(
                    "Sandcovery verifier exited with code %s (sandbox_id=%s): %s",
                    exec_res.exit_code,
                    sandbox_id,
                    (exec_res.stderr or "")[:400],
                )
                raise EditProofError(
                    "SANDBOX_UNAVAILABLE",
                    f"Sandbox verifier process exited with code {exec_res.exit_code}.",
                )

            _apply_remaining_timeout(client, _remaining_seconds(deadline, "read_result", self._timeout_seconds))
            raw_result = client.sandboxes.read_file(sandbox_id, f"{_REMOTE_WORK_DIR}/result.json")
            _remaining_seconds(deadline, "validate_result", self._timeout_seconds)

            try:
                data = json.loads(raw_result.decode("utf-8"))
            except Exception as exc:
                raise EditProofError(
                    "SANDBOX_UNAVAILABLE", f"Sandbox returned invalid JSON: {exc}"
                ) from exc

            return _validate_remote_result(data, inputs, sandbox_id, self._egress_mode)
        finally:
            # Always attempt cleanup even if the overall deadline expired
            if sandbox_id is not None:
                try:
                    _apply_remaining_timeout(client, _DESTROY_TIMEOUT_SECONDS)
                    client.sandboxes.destroy(sandbox_id)
                except Exception:
                    pass
            try:
                client.close()
            except Exception:
                pass

    def verify(self, inputs: VerifyInputs) -> BackendVerificationResult:
        try:
            return self._run_in_sandbox(inputs)
        except EditProofError as exc:
            if exc.code == "SANDBOX_UNAVAILABLE":
                return self._handle_unavailable(inputs, exc.message)
            # Non-SANDBOX_UNAVAILABLE EditProofError came from the verifier itself:
            # never fall back to decoding the candidate on the host.
            raise
        except Exception as exc:
            return self._handle_unavailable(inputs, f"Sandcovery sandbox verification failed: {exc}")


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
