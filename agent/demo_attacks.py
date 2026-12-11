"""Deliberate failure-injection demo script (Proposal §8).

Runs four clearly labelled deliberate tests against the EditProof MCP server:
  (a) Crop cutting through the strap -> Reject (d_containment)
  (b) Alpha map fading the strap -> caught by A.4 thin-region opacity check (Review)
  (c) Recomputation-only baseline on (b) -> Pass (demonstrates Principle 3 gap)
  (d) Tampering with an approved exported PNG by 1 pixel -> STALE_ARTIFACT

All failures below are deliberate tests, never spontaneous agent behaviour.

Usage:
    uv run python agent/demo_attacks.py --transport stdio
    uv run python agent/demo_attacks.py --transport http --url http://127.0.0.1:8000/mcp
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from PIL import Image

from editproof.core.canonical import encode_rgb_png
from editproof.core.compose import compose_candidate
from editproof.core.placement import normalize_placement
from editproof.core.zones import compute_zones


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _encode_gray_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _make_bag_with_strap() -> tuple[np.ndarray, np.ndarray]:
    """Synthetic 160x160 backpack scene: 70x70 body + attached 3x40 strap."""
    rng = np.random.default_rng(2026)
    rgb = rng.integers(35, 215, size=(160, 160, 3), dtype=np.uint8)
    mask = np.zeros((160, 160), dtype=np.uint8)
    mask[70:140, 45:115] = 255  # body
    mask[30:70, 78:81] = 255    # attached thin strap (120 px >= thin_min_px=25)
    return rgb, mask


async def _call_json(session: ClientSession, name: str, args: dict[str, Any]) -> dict[str, Any]:
    res = await session.call_tool(name, args)
    text = res.content[0].text if res.content else ""
    if res.is_error:
        raise RuntimeError(f"Tool '{name}' failed: {text}")
    return json.loads(text)


async def run_deliberate_attacks(session: ClientSession, *, workspace_id: str) -> dict[str, Any]:
    await session.initialize()
    rgb, mask = _make_bag_with_strap()
    zones = compute_zones(mask)
    src_png = encode_rgb_png(rgb)
    mask_png = _encode_gray_png(mask)

    print("=== EditProof Deliberate Failure-Injection Demo (Proposal §8) ===")
    print("NOTE: Every failure below is a deliberate test, not spontaneous agent behaviour.\n")

    # ------------------------------------------------------------------
    # (a) Deliberate test: crop cutting through the strap -> Reject
    # ------------------------------------------------------------------
    reg_a = await _call_json(
        session, "register_image", {"source": {"base64": _b64(src_png)}, "workspace_id": workspace_id}
    )
    seg_a = await _call_json(
        session, "segment_product", {"image_id": reg_a["image_id"], "mask_base64": _b64(mask_png), "workspace_id": workspace_id}
    )
    zon_a = await _call_json(
        session, "declare_zones", {"image_id": reg_a["image_id"], "mask_id": seg_a["mask_id"], "workspace_id": workspace_id}
    )
    # Crop top 55 rows off, slicing directly through the strap (y=30..70)
    bad_crop = normalize_placement(160, 160, crop=(0, 55, 160, 160))
    cropped_rgb = rgb[55:160, 0:160]
    ver_a = await _call_json(
        session,
        "verify_candidate",
        {
            "image_id": reg_a["image_id"],
            "zones_id": zon_a["zones_id"],
            "external": {
                "png": {"base64": _b64(encode_rgb_png(cropped_rgb))},
                "placement": bad_crop.model_dump(),
                "background_rgb": [255, 255, 255],
            },
            "workspace_id": workspace_id,
        },
    )
    print(f"[Deliberate Test (a)] Crop cutting through strap -> Verdict: {ver_a['verdict']}")
    cont_chk = next(c for c in ver_a["checks"] if c["check"] == "d_containment")
    print(f"  Evidence: d_containment={cont_chk['result']} (dropped_d_pixels={cont_chk['measured']['dropped_d_pixels']})\n")

    # ------------------------------------------------------------------
    # (b) Deliberate test: alpha map fading 20% of the strap -> caught (Review)
    # ------------------------------------------------------------------
    faded_alpha = np.where(zones.M, np.uint8(255), np.uint8(0)).astype(np.uint8)
    strap_coords = np.argwhere(zones.thin_label_map == 1)
    fade_n = max(1, int(len(strap_coords) * 0.20))
    for y, x in strap_coords[:fade_n]:
        faded_alpha[y, x] = 64  # < 128 on 20% of thin strap -> A.4 Review

    placement_id = normalize_placement(160, 160)
    faded_cand = compose_candidate(rgb, zones, placement_id, (255, 255, 255), alpha=faded_alpha)
    ver_b = await _call_json(
        session,
        "verify_candidate",
        {
            "image_id": reg_a["image_id"],
            "zones_id": zon_a["zones_id"],
            "external": {
                "png": {"base64": _b64(faded_cand.png_bytes)},
                "alpha_png": {"base64": _b64(_encode_gray_png(faded_alpha))},
                "placement": placement_id.model_dump(),
                "background_rgb": [255, 255, 255],
            },
            "workspace_id": workspace_id,
        },
    )
    print(f"[Deliberate Test (b)] Alpha fading 20% of attached strap -> Verdict: {ver_b['verdict']}")
    thin_chk = next(c for c in ver_b["checks"] if c["check"] == "A4_thin_low_alpha")
    print(f"  Evidence: A4_thin_low_alpha={thin_chk['result']} (max_thin_low_fraction={thin_chk['measured']['max_thin_low_fraction']})\n")

    # ------------------------------------------------------------------
    # (c) Recomputation-only baseline on the exact same faded-strap candidate (b)
    # ------------------------------------------------------------------
    recomp_checks = {
        c["check"]: c["result"]
        for c in ver_b["checks"]
        if c["check"] in ("core_exact_equality", "band_recomputation", "background_exact_colour", "d_containment")
    }
    baseline_verdict = "Pass" if all(v == "Pass" for v in recomp_checks.values()) else "Reject"
    print(f"[Baseline Comparison (c)] Recomputation-only baseline on (b) -> Verdict: {baseline_verdict}")
    print(f"  Checks seen by baseline: {recomp_checks}")
    print("  Why this matters: recomputation alone passes the faded strap; A.3/A.4 catches it.\n")

    # ------------------------------------------------------------------
    # (d) Deliberate test: valid Pass -> Approve -> Tamper 1 pixel -> STALE_ARTIFACT
    # ------------------------------------------------------------------
    reg_d = await _call_json(
        session, "register_image", {"source": {"base64": _b64(src_png)}, "workspace_id": workspace_id}
    )
    seg_d = await _call_json(
        session, "segment_product", {"image_id": reg_d["image_id"], "mask_base64": _b64(mask_png), "workspace_id": workspace_id}
    )
    zon_d = await _call_json(
        session, "declare_zones", {"image_id": reg_d["image_id"], "mask_id": seg_d["mask_id"], "workspace_id": workspace_id}
    )
    cand_d = await _call_json(
        session,
        "compose_candidate",
        {
            "image_id": reg_d["image_id"],
            "zones_id": zon_d["zones_id"],
            "background_rgb": [255, 255, 255],
            "translate": [0, 0],
            "workspace_id": workspace_id,
        },
    )
    ver_d = await _call_json(
        session,
        "verify_candidate",
        {
            "image_id": reg_d["image_id"],
            "zones_id": zon_d["zones_id"],
            "candidate_id": cand_d["candidate_id"],
            "workspace_id": workspace_id,
        },
    )
    appr_d = await _call_json(
        session,
        "approve",
        {"verification_id": ver_d["verification_id"], "reviewer": "demo-merchant", "workspace_id": workspace_id},
    )

    valid_cand = compose_candidate(rgb, zones, placement_id, (255, 255, 255))
    match_d = await _call_json(
        session,
        "verify_artifact",
        {
            "approval_id": appr_d["approval_id"],
            "png": {"base64": _b64(valid_cand.png_bytes)},
            "workspace_id": workspace_id,
        },
    )
    tampered_arr = valid_cand.output_rgb.copy()
    tampered_arr[0, 0, 0] = np.uint8((int(tampered_arr[0, 0, 0]) + 1) % 256)
    stale_d = await _call_json(
        session,
        "verify_artifact",
        {
            "approval_id": appr_d["approval_id"],
            "png": {"base64": _b64(encode_rgb_png(tampered_arr))},
            "workspace_id": workspace_id,
        },
    )
    print(f"[Deliberate Test (d)] Post-approval tamper check:")
    print(f"  Original approved PNG -> {match_d['result']} (sha256={match_d['approved_output_sha256'][:16]}...)")
    print(f"  1-pixel tampered PNG  -> {stale_d['result']} (presented={stale_d['presented_canonical_sha256'][:16]}...)\n")

    return {
        "attack_a_crop_strap": ver_a["verdict"],
        "attack_b_faded_strap": ver_b["verdict"],
        "baseline_c_recomp_only_on_b": baseline_verdict,
        "attack_d_original": match_d["result"],
        "attack_d_tampered": stale_d["result"],
    }


async def _main_async(args: argparse.Namespace) -> None:
    if args.transport == "stdio":
        with tempfile.TemporaryDirectory() as td:
            env = dict(__import__("os").environ)
            env["DATA_ROOT"] = str(Path(td) / "data")
            env["SQLITE_PATH"] = str(Path(td) / "data" / "editproof.db")
            params = StdioServerParameters(
                command=sys.executable,
                args=["-m", "editproof.server", "--transport", "stdio"],
                env=env,
            )
            async with stdio_client(params) as (r, w):
                async with ClientSession(r, w) as session:
                    summary = await run_deliberate_attacks(session, workspace_id=args.workspace)
    else:
        async with streamable_http_client(args.url) as (r, w):
            async with ClientSession(r, w) as session:
                summary = await run_deliberate_attacks(session, workspace_id=args.workspace)

    print("Summary:", json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EditProof deliberate failure-injection demo.")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--url", default="http://127.0.0.1:8000/mcp")
    parser.add_argument("--workspace", default="demo_attacks")
    args = parser.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
