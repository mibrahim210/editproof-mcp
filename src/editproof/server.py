"""EditProof MCP server entrypoint (stdio and streamable HTTP).

Contains MCP tool declarations, Starlette custom routes, and transport security only.
All integrity logic lives in `editproof.core.*` (invoked through `editproof.service`).
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response

from editproof.config import MAX_BODY_BYTES, PACKAGE_VERSION, SEGMENT_MODEL
from editproof.core.types import EditProofError
from editproof.io_utils import ALLOW_PATH_INPUTS, ImageSource
from editproof.service import (
    ApproveResponse,
    ComposeCandidateResponse,
    DeclareZonesResponse,
    EditProofService,
    ExportReportResponse,
    ExternalCandidateInput,
    RegisterImageResponse,
    SegmentProductResponse,
    VerifyArtifactResponse,
    VerifyCandidateResponse,
)
from editproof.store import DEFAULT_WORKSPACE_ID

if TYPE_CHECKING:
    from starlette.applications import Starlette

SERVER_NAME = "editproof"
SERVER_VERSION = PACKAGE_VERSION
DEFAULT_MAX_BODY_BYTES = MAX_BODY_BYTES
_WEB_INDEX_PATH = Path(__file__).resolve().parent.parent.parent / "web" / "index.html"

mcp = MCPServer(
    name=SERVER_NAME,
    version=SERVER_VERSION,
    instructions=(
        "EditProof verifies that AI product-photo edits preserve the product's "
        "declared core pixels and checks edge-band compositing deterministically. "
        "Tools exchange opaque IDs and /artifacts/{id}.png URLs, never raw image bytes."
    ),
)

_SERVICE: EditProofService | None = None


def get_service() -> EditProofService:
    """Return the process-wide stateless-HTTP-safe EditProofService."""
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = EditProofService()
    return _SERVICE


def configure_service(service: EditProofService | None) -> None:
    """Override the active service (useful for isolated tests)."""
    global _SERVICE
    _SERVICE = service


def _raise_tool_error(exc: EditProofError) -> None:
    raise ToolError(f"[{exc.code}] {exc.message}") from exc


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


@mcp.tool()
async def register_image(
    source: ImageSource,
    role: Literal["main", "detail", "scale", "infographic"] = "main",
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> RegisterImageResponse:
    """Register an opaque still product photo (path, HTTPS URL, or base64) and canonicalise to 8-bit sRGB RGB."""
    try:
        return await asyncio.to_thread(
            get_service().register_image,
            source=source,
            role=role,
            workspace_id=workspace_id,
        )
    except EditProofError as exc:
        _raise_tool_error(exc)


@mcp.tool()
async def segment_product(
    image_id: str,
    model: Literal["u2netp"] = SEGMENT_MODEL,  # type: ignore[assignment]
    mask_base64: str | None = None,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> SegmentProductResponse:
    """Generate a soft product mask using u2netp on CPU (or register an agent-supplied mask)."""
    try:
        return await asyncio.to_thread(
            get_service().segment_product,
            image_id=image_id,
            model=model,
            mask_base64=mask_base64,
            workspace_id=workspace_id,
        )
    except EditProofError as exc:
        _raise_tool_error(exc)


@mcp.tool()
async def declare_zones(
    image_id: str,
    mask_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> DeclareZonesResponse:
    """Partition the image into protected Core C, Edge Band D\\C, Background, and thin regions."""
    try:
        return await asyncio.to_thread(
            get_service().declare_zones,
            image_id=image_id,
            mask_id=mask_id,
            workspace_id=workspace_id,
        )
    except EditProofError as exc:
        _raise_tool_error(exc)


@mcp.tool()
async def compose_candidate(
    image_id: str,
    zones_id: str,
    background_rgb: tuple[int, int, int],
    translate: tuple[int, int] = (0, 0),
    crop: tuple[int, int, int, int] | None = None,
    pad: tuple[int, int, int, int] | None = None,
    alpha_mode: Literal["binary", "soft_from_model"] = "binary",
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> ComposeCandidateResponse:
    """Reference compositor: produce a candidate PNG with integer placement and frozen alpha."""
    try:
        return await asyncio.to_thread(
            get_service().compose_candidate,
            image_id=image_id,
            zones_id=zones_id,
            background_rgb=background_rgb,
            translate=translate,
            crop=crop,
            pad=pad,
            alpha_mode=alpha_mode,
            workspace_id=workspace_id,
        )
    except EditProofError as exc:
        _raise_tool_error(exc)


@mcp.tool()
async def verify_candidate(
    image_id: str,
    zones_id: str,
    candidate_id: str | None = None,
    external: ExternalCandidateInput | None = None,
    unsupported_material: bool = False,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> VerifyCandidateResponse:
    """Deterministically verify an internal or external candidate PNG and return Pass / Review / Reject."""
    try:
        return await asyncio.to_thread(
            get_service().verify_candidate,
            image_id=image_id,
            zones_id=zones_id,
            candidate_id=candidate_id,
            external=external,
            unsupported_material=unsupported_material,
            workspace_id=workspace_id,
        )
    except EditProofError as exc:
        _raise_tool_error(exc)


@mcp.tool()
async def approve(
    verification_id: str,
    reviewer: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> ApproveResponse:
    """Issue a hash-bound approval record; refused unless verdict is Pass and file on disk is unchanged."""
    try:
        return await asyncio.to_thread(
            get_service().approve,
            verification_id=verification_id,
            reviewer=reviewer,
            workspace_id=workspace_id,
        )
    except EditProofError as exc:
        _raise_tool_error(exc)


@mcp.tool()
async def export_report(
    approval_id: str,
    format: Literal["json", "md"] = "json",
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> ExportReportResponse:
    """Export an audit report (JSON or Markdown) for an approved candidate."""
    try:
        return await asyncio.to_thread(
            get_service().export_report,
            approval_id=approval_id,
            format=format,
            workspace_id=workspace_id,
        )
    except EditProofError as exc:
        _raise_tool_error(exc)


@mcp.tool()
async def verify_artifact(
    approval_id: str,
    png: ImageSource,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> VerifyArtifactResponse:
    """Re-decode a presented PNG and verify its canonical hash against an approval record (Match or STALE_ARTIFACT)."""
    try:
        return await asyncio.to_thread(
            get_service().verify_artifact,
            approval_id=approval_id,
            png=png,
            workspace_id=workspace_id,
        )
    except EditProofError as exc:
        _raise_tool_error(exc)


# ---------------------------------------------------------------------------
# Custom HTTP routes (@mcp.custom_route; never wrap in an outer Mount)
# ---------------------------------------------------------------------------


@mcp.custom_route("/", methods=["GET"])
async def index(request: Request) -> HTMLResponse:
    """Serve the static EditProof web view."""
    if _WEB_INDEX_PATH.is_file():
        return HTMLResponse(content=_WEB_INDEX_PATH.read_text(encoding="utf-8"), status_code=200)
    html = (
        "<!doctype html>"
        "<html lang='en'><head><meta charset='utf-8'>"
        "<title>EditProof</title></head>"
        "<body><h1>EditProof</h1>"
        "<p>MCP server is running. Streamable HTTP endpoint: <code>/mcp</code>.</p>"
        "</body></html>"
    )
    return HTMLResponse(content=html, status_code=200)


@mcp.custom_route("/artifacts/{artifact_id}.png", methods=["GET"])
async def get_artifact_png(request: Request) -> Response:
    """Read-only PNG artifact download by opaque 128-bit ID."""
    artifact_id = request.path_params["artifact_id"]
    try:
        data = await asyncio.to_thread(get_service().store.read_artifact, artifact_id, ext="png")
    except EditProofError as exc:
        return JSONResponse({"code": exc.code, "message": exc.message}, status_code=404)
    return Response(content=data, media_type="image/png", headers={"Cache-Control": "private, max-age=300"})


@mcp.custom_route("/reports/{report_name}", methods=["GET"])
async def get_report_file(request: Request) -> Response:
    """Read-only JSON or Markdown report download."""
    report_name = request.path_params["report_name"]
    if "." not in report_name:
        return JSONResponse({"code": "INVALID_INPUT", "message": "Missing report extension."}, status_code=400)
    report_id, ext = report_name.rsplit(".", 1)
    if ext not in ("json", "md"):
        return JSONResponse({"code": "INVALID_INPUT", "message": "Unsupported report extension."}, status_code=400)
    try:
        data = await asyncio.to_thread(get_service().store.read_artifact, report_id, ext=ext)
    except EditProofError as exc:
        return JSONResponse({"code": exc.code, "message": exc.message}, status_code=404)
    media = "application/json" if ext == "json" else "text/markdown; charset=utf-8"
    return Response(content=data, media_type=media)


@mcp.custom_route("/api/verifications", methods=["GET"])
async def api_list_verifications(request: Request) -> JSONResponse:
    """List verifications in the requested workspace for the web view."""
    ws = request.query_params.get("workspace", DEFAULT_WORKSPACE_ID)
    items = await asyncio.to_thread(get_service().list_workspace_verifications, ws)
    return JSONResponse({"workspace": ws, "verifications": items})


@mcp.custom_route("/api/verifications/{verification_id}", methods=["GET"])
async def api_get_verification(request: Request) -> JSONResponse:
    """Return detailed verification record, checks, and artifact URLs."""
    ws = request.query_params.get("workspace", DEFAULT_WORKSPACE_ID)
    ver_id = request.path_params["verification_id"]
    try:
        detail = await asyncio.to_thread(get_service().get_verification_detail, ver_id, ws)
    except EditProofError as exc:
        return JSONResponse({"code": exc.code, "message": exc.message}, status_code=404)
    return JSONResponse(detail)


@mcp.custom_route("/api/approve", methods=["POST"])
async def api_approve(request: Request) -> JSONResponse:
    """Approve a Passed verification from the web view."""
    ws = request.query_params.get("workspace", DEFAULT_WORKSPACE_ID)
    try:
        body: dict[str, Any] = await request.json()
    except Exception:
        return JSONResponse({"code": "INVALID_INPUT", "message": "Invalid JSON body."}, status_code=400)
    ver_id = str(body.get("verification_id", "")).strip()
    reviewer = str(body.get("reviewer", "")).strip()
    if not ver_id or not reviewer:
        return JSONResponse(
            {"code": "INVALID_INPUT", "message": "Both verification_id and reviewer are required."},
            status_code=400,
        )
    try:
        appr = await asyncio.to_thread(
            get_service().approve,
            verification_id=ver_id,
            reviewer=reviewer,
            workspace_id=ws,
        )
    except EditProofError as exc:
        status = 409 if exc.code in ("NOT_PASSED", "STALE_ARTIFACT") else 400
        return JSONResponse({"code": exc.code, "message": exc.message}, status_code=status)
    return JSONResponse(appr.model_dump(), status_code=200)


@mcp.custom_route("/api/export_report", methods=["POST"])
async def api_export_report(request: Request) -> JSONResponse:
    """Export JSON or Markdown report for an approval from the web view."""
    ws = request.query_params.get("workspace", DEFAULT_WORKSPACE_ID)
    try:
        body: dict[str, Any] = await request.json()
    except Exception:
        return JSONResponse({"code": "INVALID_INPUT", "message": "Invalid JSON body."}, status_code=400)
    approval_id = str(body.get("approval_id", "")).strip()
    fmt = body.get("format", "json")
    if not approval_id or fmt not in ("json", "md"):
        return JSONResponse(
            {"code": "INVALID_INPUT", "message": "approval_id and format ('json'|'md') are required."},
            status_code=400,
        )
    try:
        rep = await asyncio.to_thread(
            get_service().export_report,
            approval_id=approval_id,
            format=fmt,
            workspace_id=ws,
        )
    except EditProofError as exc:
        return JSONResponse({"code": exc.code, "message": exc.message}, status_code=400)
    return JSONResponse(rep.model_dump(), status_code=200)


# ---------------------------------------------------------------------------
# Transport security & CLI entrypoint
# ---------------------------------------------------------------------------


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


class _DisablePathInputsMiddleware(BaseHTTPMiddleware):
    """Disable local filesystem `path` ImageSource inputs on the HTTP transport."""

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        token = ALLOW_PATH_INPUTS.set(False)
        try:
            return await call_next(request)
        finally:
            ALLOW_PATH_INPUTS.reset(token)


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
    app = mcp.streamable_http_app(
        stateless_http=True,
        max_request_body_size=body_limit,
        transport_security=_build_transport_security(host),
        host=host,
    )
    app.add_middleware(_DisablePathInputsMiddleware)
    return app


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
