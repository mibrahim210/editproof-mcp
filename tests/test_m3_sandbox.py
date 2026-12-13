"""M3 tests: LocalBackend, SandcoveryBackend error/fallback/timeout contract, runner parity, and live parity."""

from __future__ import annotations

import ast
import base64
import io
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from editproof.core.canonical import encode_rgb_png
from editproof.core.compose import compose_candidate
from editproof.core.placement import normalize_placement
from editproof.core.report import build_report_data, render_report_markdown
from editproof.core.types import EditProofError
from editproof.core.zones import compute_zones
from editproof.io_utils import ImageSource
from editproof.sandbox.backend import (
    _PINNED_CORE_FILES,
    LocalBackend,
    SandcoveryBackend,
    VerifyInputs,
    get_verify_backend,
    resolve_sandcovery_egress_mode,
)
from editproof.service import EditProofService
from editproof.store import Store


def _make_inputs(mode: str = "valid") -> VerifyInputs:
    rng = np.random.default_rng(314)
    rgb = rng.integers(30, 220, size=(120, 120, 3), dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[50:110, 30:90] = 255  # body
    mask[20:50, 58:61] = 255   # attached strap (thin region)
    zones = compute_zones(mask)
    placement = normalize_placement(120, 120)

    alpha = np.where(zones.M, np.uint8(255), np.uint8(0)).astype(np.uint8)
    if mode == "faded_strap":
        coords = np.argwhere(zones.thin_label_map == 1)
        for y, x in coords[: max(1, int(len(coords) * 0.20))]:
            alpha[y, x] = 64

    cand = compose_candidate(rgb, zones, placement, (255, 255, 255), alpha=alpha)
    cand_bytes = cand.png_bytes
    if mode == "core_tamper":
        arr = cand.output_rgb.copy()
        cy, cx = np.argwhere(zones.C)[0]
        arr[cy, cx, 0] = np.uint8((int(arr[cy, cx, 0]) + 1) % 256)
        cand_bytes = encode_rgb_png(arr)

    buf = io.BytesIO()
    Image.fromarray(alpha, mode="L").save(buf, format="PNG")
    return VerifyInputs(
        source_rgb=rgb,
        zones=zones,
        mask_array=mask,
        candidate_png_bytes=cand_bytes,
        placement=placement,
        background_rgb=(255, 255, 255),
        alpha_png_bytes=buf.getvalue(),
        use_soft_mask=False,
        uncertainty_na_reason="binary agent mask: boundary uncertainty not measured",
    )


def test_sandbox_backend_never_imports_or_uploads_compose() -> None:
    assert all("compose" not in rel for rel in _PINNED_CORE_FILES)
    backend_path = (
        Path(__file__).resolve().parent.parent / "src" / "editproof" / "sandbox" / "backend.py"
    )
    tree = ast.parse(backend_path.read_text(encoding="utf-8"), filename=str(backend_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "compose" not in alias.name.lower()
        elif isinstance(node, ast.ImportFrom):
            assert "compose" not in (node.module or "").lower()
            for alias in node.names:
                assert "compose" not in alias.name.lower()


def test_local_backend_default_and_invalid_backend_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VERIFY_BACKEND", raising=False)
    assert isinstance(get_verify_backend(), LocalBackend)

    with pytest.raises(EditProofError) as exc_info:
        get_verify_backend(backend_name="bogus")
    assert exc_info.value.code == "INVALID_INPUT"


def test_sandcovery_unreachable_no_fallback_raises_sandbox_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sandcovery unreachable with VERIFY_FALLBACK=none -> SANDBOX_UNAVAILABLE, no verdict issued."""
    monkeypatch.delenv("SANDCOVERY_API_KEY", raising=False)
    monkeypatch.setenv("VERIFY_FALLBACK", "none")

    backend = SandcoveryBackend(api_key="", fallback="none")
    with pytest.raises(EditProofError) as exc_info:
        backend.verify(_make_inputs("valid"))
    assert exc_info.value.code == "SANDBOX_UNAVAILABLE"

    # Also verify through EditProofService that no verification row is written
    store = Store(tmp_path / "data")
    svc = EditProofService(store=store, verify_backend=backend)
    inp = _make_inputs("valid")
    reg = svc.register_image(
        source=ImageSource(base64=base64.b64encode(encode_rgb_png(inp.source_rgb)).decode("ascii"))
    )
    buf = io.BytesIO()
    Image.fromarray(inp.mask_array, mode="L").save(buf, format="PNG")
    seg = svc.segment_product(
        image_id=reg.image_id,
        mask_base64=base64.b64encode(buf.getvalue()).decode("ascii"),
    )
    zon = svc.declare_zones(image_id=reg.image_id, mask_id=seg.mask_id)
    cand = svc.compose_candidate(
        image_id=reg.image_id, zones_id=zon.zones_id, background_rgb=(255, 255, 255)
    )
    with pytest.raises(EditProofError) as svc_exc:
        svc.verify_candidate(
            image_id=reg.image_id, zones_id=zon.zones_id, candidate_id=cand.candidate_id
        )
    assert svc_exc.value.code == "SANDBOX_UNAVAILABLE"
    assert store.list_verifications_for_image(reg.image_id) == []


def test_sandcovery_unreachable_with_local_fallback_discloses_in_report(tmp_path: Path) -> None:
    """When VERIFY_FALLBACK=local, falls back cleanly and discloses fallback_used=True in report."""
    store = Store(tmp_path / "data")
    backend = SandcoveryBackend(api_key="", fallback="local")
    svc = EditProofService(store=store, verify_backend=backend)
    inp = _make_inputs("valid")

    reg = svc.register_image(
        source=ImageSource(base64=base64.b64encode(encode_rgb_png(inp.source_rgb)).decode("ascii"))
    )
    buf = io.BytesIO()
    Image.fromarray(inp.mask_array, mode="L").save(buf, format="PNG")
    seg = svc.segment_product(
        image_id=reg.image_id,
        mask_base64=base64.b64encode(buf.getvalue()).decode("ascii"),
    )
    zon = svc.declare_zones(image_id=reg.image_id, mask_id=seg.mask_id)
    cand = svc.compose_candidate(
        image_id=reg.image_id, zones_id=zon.zones_id, background_rgb=(255, 255, 255)
    )
    ver = svc.verify_candidate(
        image_id=reg.image_id, zones_id=zon.zones_id, candidate_id=cand.candidate_id
    )
    assert ver.verdict == "Pass"

    stored_ver = store.get_verification(ver.verification_id)
    assert stored_ver["backend"] == "local"
    assert stored_ver["fallback_used"] is True

    appr = svc.approve(verification_id=ver.verification_id, reviewer="fallback-tester")
    report = build_report_data(store, approval_id=appr.approval_id)
    assert report.verification["backend"] == "local"
    assert report.verification["egress_mode"] == "not_applicable (local fallback)"
    assert report.verification["fallback_used"] is True
    md_bytes, _ = render_report_markdown(report)
    assert "egress: `not_applicable (local fallback)`" in md_bytes.decode("utf-8")
    assert "fallback: `True`" in md_bytes.decode("utf-8")


def test_sandcovery_egress_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """SANDCOVERY_EGRESS accepts only unset/empty/'deny_all' or explicit 'allow_all'; typos fail closed."""
    monkeypatch.delenv("SANDCOVERY_EGRESS", raising=False)
    assert resolve_sandcovery_egress_mode() == "deny_all"

    monkeypatch.setenv("SANDCOVERY_EGRESS", "")
    assert resolve_sandcovery_egress_mode() == "deny_all"

    monkeypatch.setenv("SANDCOVERY_EGRESS", "   ")
    assert resolve_sandcovery_egress_mode() == "deny_all"

    monkeypatch.setenv("SANDCOVERY_EGRESS", "deny_all")
    assert resolve_sandcovery_egress_mode() == "deny_all"

    monkeypatch.setenv("SANDCOVERY_EGRESS", "allow_all")
    assert resolve_sandcovery_egress_mode() == "allow_all"

    for bad in ("deny-all", "denyall", "none", "provider_default", "DENY_ALL"):
        monkeypatch.setenv("SANDCOVERY_EGRESS", bad)
        with pytest.raises(EditProofError) as exc_info:
            SandcoveryBackend(api_key="dummy-key")
        assert exc_info.value.code == "INVALID_INPUT"


def test_sandcovery_python_command_is_shell_quoted(monkeypatch: pytest.MonkeyPatch) -> None:
    """SANDCOVERY_PYTHON is safely quoted with shlex.quote when constructing the exec command."""
    import sandcovery

    seen_cmd: list[str] = []

    class _FakeSandboxes:
        def create(self, **kwargs):
            return SimpleNamespace(id="sb_quote")

        def write_file(self, sandbox_id: str, path: str, content: bytes | str):
            pass

        def exec(self, sandbox_id: str, command: str, **options):
            seen_cmd.append(command)
            return SimpleNamespace(exit_code=1, stdout="", stderr="stop")

        def destroy(self, sandbox_id: str):
            pass

    class _FakeSandcovery:
        def __init__(self, **kwargs):
            self.sandboxes = _FakeSandboxes()

        def close(self) -> None:
            pass

    monkeypatch.setattr(sandcovery, "Sandcovery", _FakeSandcovery)

    with pytest.raises(EditProofError) as exc_info:
        SandcoveryBackend(
            api_key="dummy-key",
            python_bin="/opt/my venv/python3",
            fallback="none",
        ).verify(_make_inputs("valid"))
    assert exc_info.value.code == "SANDBOX_UNAVAILABLE"
    assert seen_cmd and seen_cmd[0].startswith("'/opt/my venv/python3' ")


@pytest.mark.parametrize("mode", ["valid", "faded_strap", "core_tamper"])
def test_sandcovery_protocol_and_runner_script_match_local_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Exercise SandcoveryBackend upload/exec/read/destroy wiring against a local fake Sandcovery SDK."""
    fake_root = tmp_path / f"sb_{mode}"
    destroyed: list[str] = []
    seen_create_kwargs: dict = {}
    seen_timeout: list[int] = []

    class _FakeSandboxes:
        def create(self, **kwargs):
            seen_create_kwargs.update(kwargs)
            return SimpleNamespace(id=f"sb_test_{mode}")

        def write_file(self, sandbox_id: str, path: str, content: bytes | str):
            rel = path.lstrip("/")
            target = fake_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, str):
                target.write_text(content, encoding="utf-8")
            else:
                target.write_bytes(bytes(content))

        def exec(self, sandbox_id: str, command: str, **options):
            seen_timeout.append(int(options.get("timeout_seconds", 0)))
            # Run the uploaded runner script inside fake_root by remapping /tmp/editproof_verify
            script_path = fake_root / "tmp" / "editproof_verify" / "_run_verify.py"
            code = script_path.read_text(encoding="utf-8").replace(
                "/tmp/editproof_verify", str((fake_root / "tmp" / "editproof_verify").as_posix())
            )
            script_path.write_text(code, encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            return SimpleNamespace(exit_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)

        def read_file(self, sandbox_id: str, path: str) -> bytes:
            return (fake_root / path.lstrip("/")).read_bytes()

        def destroy(self, sandbox_id: str):
            destroyed.append(sandbox_id)

    class _FakeSandcovery:
        def __init__(self, api_key: str | None = None, **kwargs):
            self.sandboxes = _FakeSandboxes()

        def close(self) -> None:
            pass

    import sandcovery

    monkeypatch.setattr(sandcovery, "Sandcovery", _FakeSandcovery)

    inp = _make_inputs(mode)
    local_res = LocalBackend().verify(inp)
    sb_res = SandcoveryBackend(api_key="dummy-key", timeout_seconds=30, fallback="none").verify(inp)

    assert sb_res.backend == "sandcovery"
    assert sb_res.sandbox_run_id == f"sb_test_{mode}"
    assert sb_res.fallback_used is False
    assert destroyed == [f"sb_test_{mode}"]
    assert seen_timeout == [30]
    assert seen_create_kwargs.get("egress") == {"mode": "deny_all"}

    assert sb_res.result.verdict == local_res.result.verdict
    assert sb_res.result.verified_output_sha256 == local_res.result.verified_output_sha256
    assert sb_res.result.config_version == local_res.result.config_version
    assert [c.model_dump(mode="json") for c in sb_res.result.checks] == [
        c.model_dump(mode="json") for c in local_res.result.checks
    ]


def test_sandcovery_structured_verifier_error_never_falls_back_to_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verifier errors returned as structured JSON are re-raised directly; never decoded on host."""
    import json as _json
    import sandcovery

    local_called = {"n": 0}
    destroyed: list[str] = []

    class _FakeSandboxes:
        def create(self, **kwargs):
            return SimpleNamespace(id="sb_err")

        def write_file(self, sandbox_id: str, path: str, content: bytes | str):
            pass

        def exec(self, sandbox_id: str, command: str, **options):
            return SimpleNamespace(exit_code=0, stdout="", stderr="")

        def read_file(self, sandbox_id: str, path: str) -> bytes:
            return _json.dumps({"error": "INVALID_INPUT", "message": "bad params"}).encode("utf-8")

        def destroy(self, sandbox_id: str):
            destroyed.append(sandbox_id)

    class _FakeSandcovery:
        def __init__(self, **kwargs):
            self.sandboxes = _FakeSandboxes()

        def close(self) -> None:
            pass

    monkeypatch.setattr(sandcovery, "Sandcovery", _FakeSandcovery)

    backend = SandcoveryBackend(api_key="dummy-key", timeout_seconds=30, fallback="local")

    def _boom(_inputs):
        local_called["n"] += 1
        raise AssertionError("Host LocalBackend must never be called for a structured verifier error")

    monkeypatch.setattr(backend._local, "verify", _boom)

    with pytest.raises(EditProofError) as exc_info:
        backend.verify(_make_inputs("valid"))
    assert exc_info.value.code == "INVALID_INPUT"
    assert local_called["n"] == 0
    assert destroyed == ["sb_err"]


def test_sandcovery_overall_deadline_enforced_and_destroys_sandbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single overall 30 s deadline stops before exec and still destroys the sandbox in finally."""
    import sandcovery
    from editproof.sandbox import backend as backend_mod

    destroyed: list[str] = []
    exec_called = {"n": 0}
    clock = {"t": 100.0}

    def _fake_monotonic() -> float:
        return clock["t"]

    class _FakeSandboxes:
        def create(self, **kwargs):
            clock["t"] += 20.0
            return SimpleNamespace(id="sb_slow")

        def write_file(self, sandbox_id: str, path: str, content: bytes | str):
            clock["t"] += 15.0  # pushes elapsed past 30 s budget

        def exec(self, sandbox_id: str, command: str, **options):
            exec_called["n"] += 1
            return SimpleNamespace(exit_code=0, stdout="", stderr="")

        def destroy(self, sandbox_id: str):
            destroyed.append(sandbox_id)

    class _FakeSandcovery:
        def __init__(self, **kwargs):
            self.sandboxes = _FakeSandboxes()

        def close(self) -> None:
            pass

    monkeypatch.setattr(sandcovery, "Sandcovery", _FakeSandcovery)
    monkeypatch.setattr(backend_mod.time, "monotonic", _fake_monotonic)

    backend = SandcoveryBackend(api_key="dummy-key", timeout_seconds=30, fallback="none")
    with pytest.raises(EditProofError) as exc_info:
        backend.verify(_make_inputs("valid"))
    assert exc_info.value.code == "SANDBOX_UNAVAILABLE"
    assert "deadline" in exc_info.value.message.lower()
    assert exec_called["n"] == 0
    assert destroyed == ["sb_slow"]


@pytest.mark.parametrize("tamper_kind", ["bad_verdict", "hash_mismatch", "pass_without_hash"])
def test_sandcovery_rejects_invalid_remote_result_and_supports_fallback(
    monkeypatch: pytest.MonkeyPatch, tamper_kind: str
) -> None:
    """Host validates verdict, schema, and verified_output_sha256; mismatch -> SANDBOX_UNAVAILABLE or fallback."""
    import json as _json
    import sandcovery
    from editproof.core.canonical import sha256_bytes

    inp = _make_inputs("valid")
    local_res = LocalBackend().verify(inp).result

    payload = {
        "verdict": local_res.verdict,
        "checks": [c.model_dump(mode="json") for c in local_res.checks],
        "verified_output_sha256": local_res.verified_output_sha256,
        "candidate_file_sha256": sha256_bytes(inp.candidate_png_bytes),
        "config_version": local_res.config_version,
        "diff_png_b64": None,
    }
    if tamper_kind == "bad_verdict":
        payload["verdict"] = "BOGUS"
    elif tamper_kind == "hash_mismatch":
        payload["verified_output_sha256"] = "0" * 64
    elif tamper_kind == "pass_without_hash":
        payload["verified_output_sha256"] = None

    class _FakeSandboxes:
        def create(self, **kwargs):
            return SimpleNamespace(id="sb_bad")

        def write_file(self, sandbox_id: str, path: str, content: bytes | str):
            pass

        def exec(self, sandbox_id: str, command: str, **options):
            return SimpleNamespace(exit_code=0, stdout="", stderr="")

        def read_file(self, sandbox_id: str, path: str) -> bytes:
            return _json.dumps(payload).encode("utf-8")

        def destroy(self, sandbox_id: str):
            pass

    class _FakeSandcovery:
        def __init__(self, **kwargs):
            self.sandboxes = _FakeSandboxes()

        def close(self) -> None:
            pass

    monkeypatch.setattr(sandcovery, "Sandcovery", _FakeSandcovery)

    # With fallback=none -> SANDBOX_UNAVAILABLE
    with pytest.raises(EditProofError) as exc_info:
        SandcoveryBackend(api_key="dummy-key", timeout_seconds=30, fallback="none").verify(inp)
    assert exc_info.value.code == "SANDBOX_UNAVAILABLE"

    # With fallback=local -> falls back cleanly with fallback_used=True
    fb_res = SandcoveryBackend(api_key="dummy-key", timeout_seconds=30, fallback="local").verify(inp)
    assert fb_res.backend == "local"
    assert fb_res.fallback_used is True
    assert fb_res.result.verdict == local_res.verdict


def test_sandcovery_unexpected_exception_returns_verifier_error_and_never_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unexpected exceptions inside the sandbox return VERIFIER_ERROR and never decode on the host."""
    import json as _json
    import sandcovery

    class _FakeSandboxes:
        def create(self, **kwargs):
            return SimpleNamespace(id="sb_crash")

        def write_file(self, sandbox_id: str, path: str, content: bytes | str):
            pass

        def exec(self, sandbox_id: str, command: str, **options):
            return SimpleNamespace(exit_code=0, stdout="", stderr="")

        def read_file(self, sandbox_id: str, path: str) -> bytes:
            return _json.dumps(
                {"error": "VERIFIER_ERROR", "type": "RuntimeError", "message": "boom"}
            ).encode("utf-8")

        def destroy(self, sandbox_id: str):
            pass

    class _FakeSandcovery:
        def __init__(self, **kwargs):
            self.sandboxes = _FakeSandboxes()

        def close(self) -> None:
            pass

    monkeypatch.setattr(sandcovery, "Sandcovery", _FakeSandcovery)

    backend = SandcoveryBackend(api_key="dummy-key", timeout_seconds=30, fallback="local")

    def _boom(_inputs):
        raise AssertionError("Host LocalBackend must never run after VERIFIER_ERROR")

    monkeypatch.setattr(backend._local, "verify", _boom)

    with pytest.raises(EditProofError) as exc_info:
        backend.verify(_make_inputs("valid"))
    assert exc_info.value.code == "VERIFIER_ERROR"
    assert "RuntimeError" in exc_info.value.message


def test_sandcovery_scales_http_timeout_and_hides_raw_stderr(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """HTTP timeout scales down to remaining deadline; raw stderr is logged server-side, never returned."""
    import logging
    import sandcovery
    from editproof.sandbox import backend as backend_mod

    clock = {"t": 100.0}
    seen_http_timeouts: list[float] = []

    class _FakeHttp:
        def __init__(self) -> None:
            self._t = 30.0

        @property
        def timeout(self) -> float:
            return self._t

        @timeout.setter
        def timeout(self, value: float) -> None:
            self._t = float(value)
            seen_http_timeouts.append(float(value))

    class _FakeSandboxes:
        def create(self, **kwargs):
            clock["t"] += 10.0
            return SimpleNamespace(id="sb_stderr")

        def write_file(self, sandbox_id: str, path: str, content: bytes | str):
            clock["t"] += 0.5

        def exec(self, sandbox_id: str, command: str, **options):
            return SimpleNamespace(exit_code=2, stdout="", stderr="SENSITIVE_INTERNAL_TRACEBACK_XYZ")

        def destroy(self, sandbox_id: str):
            pass

    class _FakeSandcovery:
        def __init__(self, **kwargs):
            self._http = _FakeHttp()
            self.sandboxes = _FakeSandboxes()

        def close(self) -> None:
            pass

    monkeypatch.setattr(sandcovery, "Sandcovery", _FakeSandcovery)
    monkeypatch.setattr(backend_mod.time, "monotonic", lambda: clock["t"])

    with caplog.at_level(logging.WARNING, logger="editproof.sandbox.backend"):
        with pytest.raises(EditProofError) as exc_info:
            SandcoveryBackend(api_key="dummy-key", timeout_seconds=30, fallback="none").verify(
                _make_inputs("valid")
            )

    assert exc_info.value.code == "SANDBOX_UNAVAILABLE"
    assert "SENSITIVE_INTERNAL_TRACEBACK_XYZ" not in exc_info.value.message
    assert any("SENSITIVE_INTERNAL_TRACEBACK_XYZ" in r.message for r in caplog.records)
    # Timeouts scaled downward from 30.0 -> 20.0 -> ... before exec
    assert seen_http_timeouts[0] == pytest.approx(30.0)
    assert seen_http_timeouts[1] == pytest.approx(20.0)
    assert seen_http_timeouts[-2] < 20.0


def test_live_sandcovery_parity_on_challenge_fixtures() -> None:
    """Live Sandcovery parity test: skipped cleanly when SANDCOVERY_API_KEY is unset (never faked)."""
    api_key = os.environ.get("SANDCOVERY_API_KEY", "").strip()
    if not api_key:
        pytest.skip("SANDCOVERY_API_KEY is not set; skipping live Sandcovery parity test (no fake pass).")

    for mode in ("valid", "faded_strap", "core_tamper"):
        inp = _make_inputs(mode)
        local_res = LocalBackend().verify(inp)
        sb_res = SandcoveryBackend(api_key=api_key, timeout_seconds=30, fallback="none").verify(inp)
        assert sb_res.backend == "sandcovery"
        assert sb_res.sandbox_run_id
        assert sb_res.result.verdict == local_res.result.verdict
        assert sb_res.result.verified_output_sha256 == local_res.result.verified_output_sha256
        assert [c.model_dump(mode="json") for c in sb_res.result.checks] == [
            c.model_dump(mode="json") for c in local_res.result.checks
        ]
