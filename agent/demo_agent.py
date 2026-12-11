"""Reference catalogue agent demonstrating EditProof MCP integration over stdio or streamable HTTP.

Usage:
    uv run python agent/demo_agent.py --image path/to/product.jpg --transport stdio
    uv run python agent/demo_agent.py --image path/to/product.jpg --transport http --url http://127.0.0.1:8000/mcp
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client


async def _call_tool_json(session: ClientSession, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    res = await session.call_tool(name, arguments)
    text = res.content[0].text if res.content else ""
    if res.is_error:
        raise RuntimeError(f"MCP tool '{name}' failed: {text}")
    return json.loads(text)


async def run_workflow(
    session: ClientSession,
    *,
    image_path: Path,
    mask_path: Path | None = None,
    background_rgb: tuple[int, int, int] = (255, 255, 255),
    pad: tuple[int, int, int, int] = (16, 16, 16, 16),
    reviewer: str = "demo-merchant",
    workspace_id: str = "default",
    use_base64: bool = False,
) -> dict[str, Any]:
    """Run full EditProof guardrail flow: register -> segment -> zones -> compose -> verify -> approve -> export -> verify_artifact."""
    await session.initialize()

    source_payload = (
        {"base64": base64.b64encode(image_path.read_bytes()).decode("ascii")}
        if use_base64
        else {"path": str(image_path.resolve())}
    )
    reg = await _call_tool_json(
        session,
        "register_image",
        {"source": source_payload, "role": "main", "workspace_id": workspace_id},
    )
    image_id = reg["image_id"]

    seg_args: dict[str, Any] = {"image_id": image_id, "workspace_id": workspace_id}
    if mask_path is not None:
        seg_args["mask_base64"] = base64.b64encode(mask_path.read_bytes()).decode("ascii")
    seg = await _call_tool_json(session, "segment_product", seg_args)
    mask_id = seg["mask_id"]

    zon = await _call_tool_json(
        session,
        "declare_zones",
        {"image_id": image_id, "mask_id": mask_id, "workspace_id": workspace_id},
    )
    zones_id = zon["zones_id"]

    cand = await _call_tool_json(
        session,
        "compose_candidate",
        {
            "image_id": image_id,
            "zones_id": zones_id,
            "background_rgb": list(background_rgb),
            "translate": [0, 0],
            "pad": list(pad),
            "alpha_mode": "binary",
            "workspace_id": workspace_id,
        },
    )
    candidate_id = cand["candidate_id"]

    ver = await _call_tool_json(
        session,
        "verify_candidate",
        {
            "image_id": image_id,
            "zones_id": zones_id,
            "candidate_id": candidate_id,
            "workspace_id": workspace_id,
        },
    )

    summary: dict[str, Any] = {
        "register": reg,
        "segment": seg,
        "zones": zon,
        "compose": cand,
        "verify": ver,
    }

    if ver["verdict"] == "Pass":
        appr = await _call_tool_json(
            session,
            "approve",
            {
                "verification_id": ver["verification_id"],
                "reviewer": reviewer,
                "workspace_id": workspace_id,
            },
        )
        rep = await _call_tool_json(
            session,
            "export_report",
            {
                "approval_id": appr["approval_id"],
                "format": "json",
                "workspace_id": workspace_id,
            },
        )
        summary["approve"] = appr
        summary["report"] = rep

    return summary


async def _main_async(args: argparse.Namespace) -> None:
    image_path = Path(args.image)
    mask_path = Path(args.mask) if args.mask else None

    if args.transport == "stdio":
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "editproof.server", "--transport", "stdio"],
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                result = await run_workflow(
                    session,
                    image_path=image_path,
                    mask_path=mask_path,
                    reviewer=args.reviewer,
                    workspace_id=args.workspace,
                    use_base64=True,
                )
    else:
        async with streamable_http_client(args.url) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                result = await run_workflow(
                    session,
                    image_path=image_path,
                    mask_path=mask_path,
                    reviewer=args.reviewer,
                    workspace_id=args.workspace,
                    use_base64=True,
                )

    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EditProof reference demo agent.")
    parser.add_argument("--image", required=True, help="Path to the input product photo.")
    parser.add_argument("--mask", default=None, help="Optional path to a grayscale mask PNG.")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--url", default="http://127.0.0.1:8000/mcp", help="MCP HTTP endpoint URL.")
    parser.add_argument("--reviewer", default="demo-merchant", help="Reviewer name for approval.")
    parser.add_argument("--workspace", default="default", help="Workspace ID.")
    args = parser.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
