"""EditProof MCP server entrypoint (stdio and streamable HTTP)."""

from __future__ import annotations

import argparse
import os
from typing import TYPE_CHECKING

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel
from starlette.requests import Request
from starlette.responses import HTMLResponse

if TYPE_CHECKING:
    from starlette.applications import Starlette

SERVER_NAME = "editproof"
SERVER_VERSION = "0.1.0"
DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024

mcp = MCPServer(
    name=SERVER_NAME,
    version=SERVER_VERSION,
    instructions=(
        "EditProof verifies that AI product-photo edits preserve the product's "
        "declared core pixels and checks edge-band compositing deterministically."
    ),
)


class HelloResponse(BaseModel):
    """Response payload for the M0 scaffold hello tool."""

    server: str
    version: str
    status: str
    message: str


@mcp.tool()
def hello(name: str = "world") -> HelloResponse:
    """Smoke-test tool confirming the EditProof MCP server is reachable."""
    return HelloResponse(
        server=SERVER_NAME,
        version=SERVER_VERSION,
        status="ok",
        message=f"Hello, {name}! EditProof MCP server is running.",
    )


@mcp.custom_route("/", methods=["GET"])
async def index(request: Request) -> HTMLResponse:
    """Root landing page (replaced by the interactive web view in M4)."""
    html = (
        "<!doctype html>"
        "<html lang='en'><head><meta charset='utf-8'>"
        "<title>EditProof</title></head>"
        "<body><h1>EditProof</h1>"
        "<p>MCP server is running. Streamable HTTP endpoint: <code>/mcp</code>.</p>"
        "</body></html>"
    )
    return HTMLResponse(content=html, status_code=200)


def _build_transport_security(public_host: str) -> TransportSecuritySettings:
    """Build TransportSecuritySettings for local or deployed hosts."""
    if public_host in ("127.0.0.1", "localhost", "0.0.0.0"):
        return TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=["127.0.0.1:*", "localhost:*", "127.0.0.1", "localhost"],
            allowed_origins=[
                "http://127.0.0.1:*",
                "http://localhost:*",
                "http://127.0.0.1",
                "http://localhost",
            ],
        )
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[public_host, f"{public_host}:*"],
        allowed_origins=[f"https://{public_host}"],
    )


def create_http_app(
    *,
    public_host: str | None = None,
    max_request_body_size: int | None = None,
) -> Starlette:
    """Create the Starlette ASGI app for streamable HTTP and custom routes."""
    host = public_host or os.environ.get("PUBLIC_HOST", "127.0.0.1")
    body_limit = (
        max_request_body_size
        if max_request_body_size is not None
        else int(os.environ.get("MAX_BODY_BYTES", str(DEFAULT_MAX_BODY_BYTES)))
    )
    return mcp.streamable_http_app(
        stateless_http=True,
        max_request_body_size=body_limit,
        transport_security=_build_transport_security(host),
        host=host,
    )


def main() -> None:
    """CLI entrypoint supporting stdio (default) and streamable HTTP."""
    parser = argparse.ArgumentParser(description="Run the EditProof MCP server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default=os.environ.get("EDITPROOF_TRANSPORT", "stdio"),
        help="Transport to run: stdio (default) or http (streamable HTTP).",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("HOST", "127.0.0.1"),
        help="Bind host for HTTP transport.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "8000")),
        help="Bind port for HTTP transport.",
    )
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        app = create_http_app(public_host=os.environ.get("PUBLIC_HOST", args.host))
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
