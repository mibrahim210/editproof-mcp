"""M4 tests: u2netp hash verification, URL security, all 8 MCP tools over stdio & stateless HTTP, web routes."""

from __future__ import annotations

import base64
import io
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from PIL import Image

from editproof.core.canonical import encode_rgb_png
from editproof.core.types import EditProofError
from editproof.io_utils import ImageSource, validate_safe_https_url
from editproof.models.segment import (
    load_u2netp_session,
    postprocess_u2netp,
    preprocess_u2netp,
    segment_image,
)
from editproof.server import configure_service, create_http_app
from editproof.service import EditProofService
from editproof.store import Store

ALL_8_TOOLS = {
    "register_image",
    "segment_product",
    "declare_zones",
    "compose_candidate",
    "verify_candidate",
    "approve",
    "export_report",
    "verify_artifact",
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_scene_pngs(tmp_path: Path) -> tuple[Path, bytes, bytes]:
    rng = np.random.default_rng(77)
    rgb = rng.integers(30, 220, size=(120, 120, 3), dtype=np.uint8)
    mask = np.zeros((120, 120), dtype=np.uint8)
    mask[30:90, 30:90] = 255

    img_bytes = encode_rgb_png(rgb)
    img_path = tmp_path / "product.png"
    img_path.write_bytes(img_bytes)

    buf = io.BytesIO()
    Image.fromarray(mask, mode="L").save(buf, format="PNG")
    mask_bytes = buf.getvalue()
    return img_path, img_bytes, mask_bytes


async def _call_json(session: ClientSession, name: str, args: dict) -> dict:
    res = await session.call_tool(name, args)
    assert not res.is_error, f"Tool {name} failed: {res.content}"
    return json.loads(res.content[0].text)


# ---------------------------------------------------------------------------
# u2netp hash verification & tensor contract (Tech Stack §2, §4)
# ---------------------------------------------------------------------------


def test_segment_refuses_weights_hash_mismatch(tmp_path: Path) -> None:
    bad_weights = tmp_path / "u2netp.onnx"
    bad_weights.write_bytes(b"corrupted-onnx-weights-payload")
    with pytest.raises(EditProofError) as exc_info:
        load_u2netp_session(weights_path=bad_weights, allow_download=False)
    assert exc_info.value.code == "INVALID_INPUT"
    assert "mismatch" in exc_info.value.message.lower()


def test_segment_rejects_unsupported_model() -> None:
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    with pytest.raises(EditProofError) as exc_info:
        segment_image(rgb, model="unknown_model", allow_download=False)
    assert exc_info.value.code == "INVALID_INPUT"


def test_segment_preprocess_and_postprocess_contract() -> None:
    rgb = np.full((100, 150, 3), 128, dtype=np.uint8)
    inp = preprocess_u2netp(rgb)
    assert inp.shape == (1, 3, 320, 320)
    assert inp.dtype == np.float32

    # Synthetic soft output gradient -> postprocess returns soft uint8 (H, W), not binary
    raw = np.linspace(0.0, 1.0, 320 * 320, dtype=np.float32).reshape(1, 1, 320, 320)
    soft = postprocess_u2netp(raw, 400, 500)
    assert soft.shape == (400, 500)
    assert soft.dtype == np.uint8
    assert soft.min() == 0 and soft.max() == 255
    # Verify intermediate soft values exist (not binarized)
    assert np.any((soft > 10) & (soft < 245))


# ---------------------------------------------------------------------------
# URL security (Tech Stack §6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://example.com/a.png",
        "file:///etc/passwd",
        "ftp://example.com/a.png",
        "https://localhost/a.png",
        "https://127.0.0.1/a.png",
        "https://10.0.0.1/a.png",
        "https://100.64.0.1/a.png",
        "https://100.100.100.200/latest/meta-data",
        "https://169.254.169.254/latest/meta-data",
        "https://192.168.1.10/a.png",
        "https://172.16.0.5/a.png",
        "https://[::1]/a.png",
        "https://service.internal/a.png",
        "https://printer.local/a.png",
    ],
)
def test_url_security_rejects_non_https_and_private_addresses(bad_url: str) -> None:
    with pytest.raises(EditProofError) as exc_info:
        validate_safe_https_url(bad_url)
    assert exc_info.value.code == "INVALID_INPUT"


def test_image_source_requires_exactly_one_field() -> None:
    with pytest.raises(ValueError):
        ImageSource()
    with pytest.raises(ValueError):
        ImageSource(path="a.png", url="https://example.com/a.png")


def test_A7_agent_soft_mask_triggers_review_and_binary_reports_not_applicable(tmp_path: Path) -> None:
    """Decision 5: soft agent masks run A.7; strictly binary agent masks report NotApplicable with explicit reason."""
    svc = EditProofService(Store(tmp_path / "data"))
    rng = np.random.default_rng(9)
    rgb = rng.integers(30, 220, size=(120, 120, 3), dtype=np.uint8)
    src_b64 = base64.b64encode(encode_rgb_png(rgb)).decode("ascii")

    # 1. Soft agent mask (value 160 in 60x60 -> binarises to M, and 100% of M is in [64, 192] -> A.7 Review)
    reg1 = svc.register_image(source=ImageSource(base64=src_b64), workspace_id="ws_soft")
    soft = np.zeros((120, 120), dtype=np.uint8)
    soft[30:90, 30:90] = 160
    buf_soft = io.BytesIO()
    Image.fromarray(soft, mode="L").save(buf_soft, format="PNG")
    seg1 = svc.segment_product(
        image_id=reg1.image_id,
        mask_base64=base64.b64encode(buf_soft.getvalue()).decode("ascii"),
        workspace_id="ws_soft",
    )
    assert "ambiguous_boundary" in seg1.flags
    zon1 = svc.declare_zones(image_id=reg1.image_id, mask_id=seg1.mask_id, workspace_id="ws_soft")
    cand1 = svc.compose_candidate(
        image_id=reg1.image_id, zones_id=zon1.zones_id, background_rgb=(255, 255, 255), workspace_id="ws_soft"
    )
    ver1 = svc.verify_candidate(
        image_id=reg1.image_id, zones_id=zon1.zones_id, candidate_id=cand1.candidate_id, workspace_id="ws_soft"
    )
    assert ver1.verdict == "Review"
    a7_soft = next(c for c in ver1.checks if c.check == "A7_segmentation_uncertainty")
    assert a7_soft.result == "Review"

    # 2. Strictly binary agent mask (values in {0, 255} only) -> A.7 NotApplicable with explicit reason
    reg2 = svc.register_image(source=ImageSource(base64=src_b64), workspace_id="ws_bin")
    binary = np.zeros((120, 120), dtype=np.uint8)
    binary[30:90, 30:90] = 255
    buf_bin = io.BytesIO()
    Image.fromarray(binary, mode="L").save(buf_bin, format="PNG")
    seg2 = svc.segment_product(
        image_id=reg2.image_id,
        mask_base64=base64.b64encode(buf_bin.getvalue()).decode("ascii"),
        workspace_id="ws_bin",
    )
    zon2 = svc.declare_zones(image_id=reg2.image_id, mask_id=seg2.mask_id, workspace_id="ws_bin")
    cand2 = svc.compose_candidate(
        image_id=reg2.image_id, zones_id=zon2.zones_id, background_rgb=(255, 255, 255), workspace_id="ws_bin"
    )
    ver2 = svc.verify_candidate(
        image_id=reg2.image_id, zones_id=zon2.zones_id, candidate_id=cand2.candidate_id, workspace_id="ws_bin"
    )
    assert ver2.verdict == "Pass"
    a7_bin = next(c for c in ver2.checks if c.check == "A7_segmentation_uncertainty")
    assert a7_bin.result == "NotApplicable"
    assert a7_bin.limitation == "binary agent mask: boundary uncertainty not measured"


# ---------------------------------------------------------------------------
# End-to-end: all 8 MCP tools over stdio
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_stdio_all_8_tools(tmp_path: Path) -> None:
    img_path, _img_bytes, mask_bytes = _make_scene_pngs(tmp_path)
    data_root = tmp_path / "stdio_data"

    env = dict(os.environ)
    env["DATA_ROOT"] = str(data_root)
    env["SQLITE_PATH"] = str(data_root / "editproof.db")

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "editproof.server", "--transport", "stdio"],
        env=env,
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            assert ALL_8_TOOLS.issubset(names)

            reg = await _call_json(
                session,
                "register_image",
                {"source": {"path": str(img_path)}, "role": "main"},
            )
            assert reg["image_id"].startswith("img_")
            assert reg["artifact_url"] == f"/artifacts/{reg['image_id']}.png"

            seg = await _call_json(
                session,
                "segment_product",
                {
                    "image_id": reg["image_id"],
                    "mask_base64": base64.b64encode(mask_bytes).decode("ascii"),
                },
            )
            assert seg["mask_id"].startswith("msk_")

            zon = await _call_json(
                session,
                "declare_zones",
                {"image_id": reg["image_id"], "mask_id": seg["mask_id"]},
            )
            assert zon["zones_id"].startswith("zon_")

            cand = await _call_json(
                session,
                "compose_candidate",
                {
                    "image_id": reg["image_id"],
                    "zones_id": zon["zones_id"],
                    "background_rgb": [255, 255, 255],
                    "translate": [0, 0],
                    "pad": [10, 10, 10, 10],
                },
            )
            assert cand["candidate_id"].startswith("cand_")

            ver = await _call_json(
                session,
                "verify_candidate",
                {
                    "image_id": reg["image_id"],
                    "zones_id": zon["zones_id"],
                    "candidate_id": cand["candidate_id"],
                },
            )
            assert ver["verdict"] == "Pass"
            assert ver["attempt"] == 1

            appr = await _call_json(
                session,
                "approve",
                {"verification_id": ver["verification_id"], "reviewer": "stdio-reviewer"},
            )
            assert appr["approval_id"].startswith("appr_")
            assert appr["output_sha256"] == ver["verified_output_sha256"]

            rep = await _call_json(
                session,
                "export_report",
                {"approval_id": appr["approval_id"], "format": "json"},
            )
            assert rep["report_url"].startswith("/reports/rep_")

            cand_file = data_root / "artifacts" / f"{cand['candidate_id']}.png"
            match_res = await _call_json(
                session,
                "verify_artifact",
                {"approval_id": appr["approval_id"], "png": {"path": str(cand_file)}},
            )
            assert match_res["result"] == "Match"

            # Tamper 1 pixel -> STALE_ARTIFACT
            arr = np.asarray(Image.open(cand_file).convert("RGB")).copy()
            arr[0, 0, 0] = np.uint8((int(arr[0, 0, 0]) + 1) % 256)
            tampered_path = tmp_path / "tampered.png"
            tampered_path.write_bytes(encode_rgb_png(arr))
            stale_res = await _call_json(
                session,
                "verify_artifact",
                {"approval_id": appr["approval_id"], "png": {"path": str(tampered_path)}},
            )
            assert stale_res["result"] == "STALE_ARTIFACT"


# ---------------------------------------------------------------------------
# End-to-end: all 8 MCP tools over stateless streamable HTTP + custom routes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_e2e_http_stateless_all_8_tools_and_web_routes(tmp_path: Path) -> None:
    img_path, _img_bytes, mask_bytes = _make_scene_pngs(tmp_path)
    data_root = tmp_path / "http_data"
    service = EditProofService(Store(data_root=data_root))
    configure_service(service)

    port = _find_free_port()
    app = create_http_app(public_host="127.0.0.1")
    uv_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(uv_config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while not server.started:
        if time.monotonic() > deadline:
            pytest.fail("HTTP server did not start within 10s")
        time.sleep(0.05)

    try:
        # 0. Verify local 'path' inputs are disabled on HTTP transport (Decision 6)
        async with streamable_http_client(f"{base_url}/mcp") as (r0, w0):
            async with ClientSession(r0, w0) as s0:
                await s0.initialize()
                bad_path_res = await s0.call_tool(
                    "register_image",
                    {"source": {"path": str(img_path)}, "role": "main", "workspace_id": "ws_http"},
                )
                assert bad_path_res.is_error
                assert "INVALID_INPUT" in bad_path_res.content[0].text

        # Connection 1: register_image via base64 (stateless HTTP)
        async with streamable_http_client(f"{base_url}/mcp") as (r1, w1):
            async with ClientSession(r1, w1) as s1:
                await s1.initialize()
                reg = await _call_json(
                    s1,
                    "register_image",
                    {
                        "source": {"base64": base64.b64encode(_img_bytes).decode("ascii")},
                        "role": "main",
                        "workspace_id": "ws_http",
                    },
                )

        # Connection 2 (brand new stateless connection): segment_product finds the image!
        async with streamable_http_client(f"{base_url}/mcp") as (r2, w2):
            async with ClientSession(r2, w2) as s2:
                await s2.initialize()
                seg = await _call_json(
                    s2,
                    "segment_product",
                    {
                        "image_id": reg["image_id"],
                        "mask_base64": base64.b64encode(mask_bytes).decode("ascii"),
                        "workspace_id": "ws_http",
                    },
                )
                zon = await _call_json(
                    s2,
                    "declare_zones",
                    {"image_id": reg["image_id"], "mask_id": seg["mask_id"], "workspace_id": "ws_http"},
                )
                cand = await _call_json(
                    s2,
                    "compose_candidate",
                    {
                        "image_id": reg["image_id"],
                        "zones_id": zon["zones_id"],
                        "background_rgb": [255, 255, 255],
                        "translate": [0, 0],
                        "workspace_id": "ws_http",
                    },
                )
                ver = await _call_json(
                    s2,
                    "verify_candidate",
                    {
                        "image_id": reg["image_id"],
                        "zones_id": zon["zones_id"],
                        "candidate_id": cand["candidate_id"],
                        "workspace_id": "ws_http",
                    },
                )
                assert ver["verdict"] == "Pass"

                appr = await _call_json(
                    s2,
                    "approve",
                    {
                        "verification_id": ver["verification_id"],
                        "reviewer": "http-reviewer",
                        "workspace_id": "ws_http",
                    },
                )
                rep = await _call_json(
                    s2,
                    "export_report",
                    {"approval_id": appr["approval_id"], "format": "md", "workspace_id": "ws_http"},
                )
                cand_file = data_root / "artifacts" / f"{cand['candidate_id']}.png"
                va = await _call_json(
                    s2,
                    "verify_artifact",
                    {
                        "approval_id": appr["approval_id"],
                        "png": {"base64": base64.b64encode(cand_file.read_bytes()).decode("ascii")},
                        "workspace_id": "ws_http",
                    },
                )
                assert va["result"] == "Match"

        # Verify custom HTTP routes: /, /artifacts/{id}.png, /reports/*, /api/*
        async with httpx.AsyncClient() as client:
            r_home = await client.get(f"{base_url}/")
            assert r_home.status_code == 200
            assert "EditProof" in r_home.text and "/mcp" in r_home.text

            r_art = await client.get(f"{base_url}{cand['artifact_url']}")
            assert r_art.status_code == 200
            assert r_art.headers["content-type"].startswith("image/png")

            r_ov = await client.get(f"{base_url}{zon['overlay_artifact_url']}")
            assert r_ov.status_code == 200

            r_diff = await client.get(f"{base_url}{ver['diff_artifact_url']}")
            assert r_diff.status_code == 200

            r_rep = await client.get(f"{base_url}{rep['report_url']}")
            assert r_rep.status_code == 200
            assert "EditProof Verification Report" in r_rep.text

            r_list = await client.get(f"{base_url}/api/verifications?workspace=ws_http")
            assert r_list.status_code == 200
            assert len(r_list.json()["verifications"]) == 1

            # Workspace isolation via /api/verifications
            r_other = await client.get(f"{base_url}/api/verifications?workspace=ws_other")
            assert r_other.status_code == 200
            assert len(r_other.json()["verifications"]) == 0
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        configure_service(None)
