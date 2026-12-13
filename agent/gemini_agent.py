"""Real Gemini LLM catalogue agent driving EditProof over MCP.

Uses `google-genai` with `GEMINI_API_KEY` from the environment only.
Connects to the EditProof MCP server (stdio or streamable HTTP), discovers tools,
lets Gemini decide and invoke the verification workflow (register -> segment ->
declare_zones -> compose_candidate -> verify_candidate), and explains the verdict
in plain language. Never approves anything that is not `Pass`.

Usage:
    GEMINI_API_KEY=... uv run python agent/gemini_agent.py --image path/to/product.jpg
    GEMINI_API_KEY=... uv run python agent/gemini_agent.py --image path/to/product.jpg --transport http --url http://127.0.0.1:8000/mcp
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
MAX_TOOL_TURNS = 15

SYSTEM_INSTRUCTION = (
    "You are a careful e-commerce catalogue assistant using the EditProof MCP server. "
    "Given a product photo, your job is to:\n"
    "1. Call register_image to register the product photo.\n"
    "2. Call segment_product to segment the product (or use the provided mask if instructed).\n"
    "3. Call declare_zones to partition the product into Core, Edge Band, and Background.\n"
    "4. Call compose_candidate to create a clean white-background ([255, 255, 255]), "
    "lightly padded ([16, 16, 16, 16]) candidate.\n"
    "5. Call verify_candidate to verify the candidate deterministically.\n"
    "6. Explain the verdict (Pass, Review, or Reject) and key evidence in plain, honest language.\n"
    "HARD RULES:\n"
    "- NEVER call approve unless the verdict is strictly 'Pass' AND the user explicitly enabled --auto-approve.\n"
    "- NEVER claim that exact equality covers the edge band or unmasked parts; state only what the checks proved.\n"
    "- Never invent tool results or hashes."
)


def _resolve_refs(
    schema: Any,
    defs: dict[str, Any],
    _visited: frozenset[str] = frozenset(),
) -> Any:
    """Inline JSON Schema $ref pointers from $defs with cycle protection."""
    if isinstance(schema, list):
        return [_resolve_refs(item, defs, _visited) for item in schema]
    if not isinstance(schema, dict):
        return schema
    if "$ref" in schema and isinstance(schema["$ref"], str):
        ref_name = schema["$ref"].rsplit("/", 1)[-1]
        if ref_name in _visited:
            return {"type": "object"}
        if ref_name in defs:
            return _resolve_refs(dict(defs[ref_name]), defs, _visited | {ref_name})
    return {k: _resolve_refs(v, defs, _visited) for k, v in schema.items() if k != "$defs"}


def _strip_unsupported_schema_keys(schema: Any) -> Any:
    """Clean JSON Schema into a subset accepted by google-genai FunctionDeclaration."""
    if isinstance(schema, list):
        return [_strip_unsupported_schema_keys(item) for item in schema]
    if not isinstance(schema, dict):
        return schema

    # Resolve anyOf with null (Optional[T]) into the non-null branch
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        non_null = [s for s in schema["anyOf"] if not (isinstance(s, dict) and s.get("type") == "null")]
        if len(non_null) == 1:
            merged = dict(non_null[0])
            if "description" in schema and "description" not in merged:
                merged["description"] = schema["description"]
            return _strip_unsupported_schema_keys(merged)

    cleaned: dict[str, Any] = {}
    for k, v in schema.items():
        if k in ("$defs", "title", "default", "additionalProperties", "prefixItems", "maxItems", "minItems"):
            continue
        if k == "const":
            cleaned["enum"] = [v]
            continue
        cleaned[k] = _strip_unsupported_schema_keys(v)
    if cleaned.get("type") == "array" and "items" not in cleaned:
        cleaned["items"] = {"type": "integer"}
    return cleaned


def _mcp_tools_to_genai_declarations(mcp_tools: list[Any], *, allow_approve: bool) -> list[dict[str, Any]]:
    """Convert MCP tool definitions to Gemini function declarations."""
    decls: list[dict[str, Any]] = []
    for tool in mcp_tools:
        if tool.name == "hello":
            continue
        if tool.name == "approve" and not allow_approve:
            continue
        raw_schema = (
            getattr(tool, "input_schema", None)
            or getattr(tool, "inputSchema", None)
            or {"type": "object", "properties": {}}
        )
        defs = raw_schema.get("$defs", {}) if isinstance(raw_schema, dict) else {}
        resolved = _resolve_refs(raw_schema, defs)
        params = _strip_unsupported_schema_keys(resolved)
        decls.append(
            {
                "name": tool.name,
                "description": tool.description or f"EditProof MCP tool {tool.name}",
                "parameters": params,
            }
        )
    return decls


async def run_gemini_agent(
    session: ClientSession,
    *,
    image_path: Path,
    model_name: str = DEFAULT_GEMINI_MODEL,
    workspace_id: str = "gemini_demo",
    auto_approve: bool = False,
    reviewer: str = "gemini-demo-merchant",
    use_base64: bool = False,
) -> str:
    """Run the Gemini tool-calling loop against an active EditProof MCP session."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise SystemExit(
            "ERROR: GEMINI_API_KEY environment variable is not set. "
            "Export GEMINI_API_KEY and re-run (never commit API keys)."
        )

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise SystemExit(
            "ERROR: 'google-genai' package is not installed. "
            "Install it with: uv pip install google-genai"
        ) from exc

    await session.initialize()
    tools_resp = await session.list_tools()
    declarations = _mcp_tools_to_genai_declarations(tools_resp.tools, allow_approve=auto_approve)

    client = genai.Client(api_key=api_key)
    genai_tools = [types.Tool(function_declarations=declarations)]

    if use_base64:
        b64_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
        user_prompt = (
            f"Please process and verify this product photo in workspace '{workspace_id}'. "
            f"Use base64 input (HTTP transport disables local path inputs). "
            f"When calling register_image, pass source={{'base64': '<IMAGE_BASE64>'}} — "
            f"actually I will inject the base64 payload for you automatically if you pass "
            f"source={{'base64': '__INJECT_IMAGE_BASE64__'}}. "
            f"Compose a white-background ([255, 255, 255]) padded ([16, 16, 16, 16]) candidate, "
            f"verify it, and explain the verdict clearly."
        )
    else:
        b64_data = ""
        user_prompt = (
            f"Please register, segment, declare zones, compose a white-background ([255, 255, 255]) "
            f"padded ([16, 16, 16, 16]) candidate, and verify the product photo at: "
            f"{image_path.resolve()} in workspace '{workspace_id}'. "
            f"Then explain the verdict and key findings in plain language."
        )
    if auto_approve:
        user_prompt += f" Only if the verdict is strictly 'Pass', approve it as reviewer '{reviewer}'."

    contents: list[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=user_prompt)])]
    last_verdict: str | None = None

    for _turn in range(MAX_TOOL_TURNS):
        response = client.models.generate_content(
            model=model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=genai_tools,
                temperature=0.0,
            ),
        )

        candidate_content = response.candidates[0].content
        contents.append(candidate_content)

        function_calls = [
            part.function_call
            for part in (candidate_content.parts or [])
            if getattr(part, "function_call", None) is not None
        ]
        if not function_calls:
            return response.text or "(No explanation returned by model.)"

        tool_response_parts: list[Any] = []
        for fc in function_calls:
            tool_name = fc.name
            tool_args = dict(fc.args or {})

            # Inject real base64 payload when running over HTTP without bloating prompt tokens
            if (
                use_base64
                and tool_name == "register_image"
                and isinstance(tool_args.get("source"), dict)
                and tool_args["source"].get("base64") == "__INJECT_IMAGE_BASE64__"
            ):
                tool_args["source"]["base64"] = b64_data

            # Hard client-side safety guardrail: never approve non-Pass
            if tool_name == "approve" and last_verdict != "Pass":
                payload = {
                    "error": f"Client guardrail refused approve: last verdict was {last_verdict!r}, not 'Pass'."
                }
                print(f"[tool] {tool_name} -> BLOCKED by client guardrail (last_verdict={last_verdict})")
            else:
                print(f"[tool] Calling {tool_name} ...")
                res = await session.call_tool(tool_name, tool_args)
                raw_text = res.content[0].text if res.content else "{}"
                if res.is_error:
                    payload = {"error": raw_text}
                else:
                    try:
                        payload = json.loads(raw_text)
                    except json.JSONDecodeError:
                        payload = {"text": raw_text}
                if tool_name == "verify_candidate" and isinstance(payload, dict) and "verdict" in payload:
                    last_verdict = str(payload["verdict"])
                    print(f"[tool] verify_candidate -> Verdict: {last_verdict}")

            tool_response_parts.append(
                types.Part.from_function_response(name=tool_name, response=payload)
            )

        contents.append(types.Content(role="user", parts=tool_response_parts))

    return "Reached maximum tool-calling turns without a final summary."


async def _main_async(args: argparse.Namespace) -> None:
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        print(
            "ERROR: GEMINI_API_KEY environment variable is required to run gemini_agent.py. "
            "Set GEMINI_API_KEY in your shell environment and re-run.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    image_path = Path(args.image)
    if not image_path.is_file():
        print(f"ERROR: Image file not found: {image_path}", file=sys.stderr)
        raise SystemExit(1)

    if args.transport == "stdio":
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "editproof.server", "--transport", "stdio"],
        )
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as session:
                explanation = await run_gemini_agent(
                    session,
                    image_path=image_path,
                    model_name=args.model,
                    workspace_id=args.workspace,
                    auto_approve=args.auto_approve,
                    reviewer=args.reviewer,
                    use_base64=False,
                )
    else:
        async with streamable_http_client(args.url) as (r, w):
            async with ClientSession(r, w) as session:
                explanation = await run_gemini_agent(
                    session,
                    image_path=image_path,
                    model_name=args.model,
                    workspace_id=args.workspace,
                    auto_approve=args.auto_approve,
                    reviewer=args.reviewer,
                    use_base64=True,
                )

    print("\n=== Gemini Agent Summary ===")
    print(explanation)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the EditProof Gemini LLM agent.")
    parser.add_argument("--image", required=True, help="Path to the product photo.")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--url", default="http://127.0.0.1:8000/mcp")
    parser.add_argument("--model", default=DEFAULT_GEMINI_MODEL)
    parser.add_argument("--workspace", default="gemini_demo")
    parser.add_argument("--auto-approve", action="store_true", help="Allow agent to call approve if verdict is Pass.")
    parser.add_argument("--reviewer", default="gemini-demo-merchant")
    args = parser.parse_args()
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
