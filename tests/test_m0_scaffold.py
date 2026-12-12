"""M0 scaffold smoke tests: MCPServer identity, stdio transport, streamable HTTP, and custom route."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import MCPServer

from editproof.server import SERVER_NAME, create_http_app, mcp


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_mcp_server_uses_sdk_v2_and_correct_name() -> None:
    assert isinstance(mcp, MCPServer)
    assert mcp.name == "editproof"
    assert SERVER_NAME == "editproof"


@pytest.mark.asyncio
async def test_stdio_transport_hello_tool() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "editproof.server", "--transport", "stdio"],
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = await session.list_tools()
            tool_names = [t.name for t in tools.tools]
            assert "hello" in tool_names

            result = await session.call_tool("hello", {"name": "stdio-test"})
            assert not result.is_error
            payload = json.loads(result.content[0].text)
            assert payload["server"] == "editproof"
            assert payload["status"] == "ok"
            assert "stdio-test" in payload["message"]


@pytest.mark.asyncio
async def test_streamable_http_transport_and_custom_route() -> None:
    port = _find_free_port()
    app = create_http_app(public_host="127.0.0.1")
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10.0
    while not server.started:
        if time.monotonic() > deadline:
            pytest.fail("Uvicorn server did not start within 10s")
        time.sleep(0.05)

    try:
        # 1. Verify @mcp.custom_route("/") responds
        async with httpx.AsyncClient() as client:
            resp = await client.get(f"{base_url}/")
            assert resp.status_code == 200
            assert "EditProof" in resp.text
            assert "/mcp" in resp.text

        # 2. Verify streamable HTTP MCP endpoint at /mcp
        async with streamable_http_client(f"{base_url}/mcp") as (
            read_stream,
            write_stream,
        ):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools = await session.list_tools()
                tool_names = [t.name for t in tools.tools]
                assert "hello" in tool_names

                result = await session.call_tool("hello", {"name": "http-test"})
                assert not result.is_error
                payload = json.loads(result.content[0].text)
                assert payload["server"] == "editproof"
                assert payload["status"] == "ok"
                assert "http-test" in payload["message"]
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_no_legacy_name_in_public_files() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    forbidden = (
        "shelf" + "ready",
        "sieva" + "xis",
        "omni" + "brand",
        "proposal " + "§",
        "tech stack " + "§",
    )
    skip_dirs = {
        "_internal",
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".hypothesis",
    }
    for path in repo_root.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_root).parts
        if rel_parts and rel_parts[0] == "data":
            continue
        if rel_parts[:2] in (("tests", "independent"), ("eval", "labels"), ("eval", "fixtures")):
            continue
        if rel_parts == ("eval", "make_fixtures.py"):
            continue
        if any(part in skip_dirs for part in rel_parts):
            continue
        try:
            text = path.read_text(encoding="utf-8").lower()
        except UnicodeDecodeError:
            continue
        for needle in forbidden:
            assert needle not in text, f"Forbidden internal/legacy term {needle!r} found in {path}"
