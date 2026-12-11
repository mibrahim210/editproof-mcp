"""M4b tests: deliberate failure-injection demo script and Gemini agent safety/CLI checks."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_attacks_runs_all_four_deliberate_tests_over_stdio() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "agent" / "demo_attacks.py"), "--transport", "stdio"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"demo_attacks.py failed: {proc.stderr}"
    out = proc.stdout
    assert "deliberate test" in out.lower()
    assert '"attack_a_crop_strap": "Reject"' in out
    assert '"attack_b_faded_strap": "Review"' in out
    assert '"baseline_c_recomp_only_on_b": "Pass"' in out
    assert '"attack_d_original": "Match"' in out
    assert '"attack_d_tampered": "STALE_ARTIFACT"' in out


def test_gemini_agent_exits_clearly_without_api_key(tmp_path: Path) -> None:
    dummy = tmp_path / "img.png"
    dummy.write_bytes(b"placeholder")
    env = dict(os.environ)
    env.pop("GEMINI_API_KEY", None)
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "agent" / "gemini_agent.py"), "--image", str(dummy)],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode != 0
    assert "GEMINI_API_KEY" in proc.stderr


def test_gemini_agent_schema_helper_excludes_approve_by_default() -> None:
    mod = _load_module("agent/gemini_agent.py", "gemini_agent")

    class _FakeTool:
        def __init__(self, name: str) -> None:
            self.name = name
            self.description = f"Tool {name}"
            self.inputSchema = {"type": "object", "properties": {"x": {"type": "string"}}}

    tools = [_FakeTool("hello"), _FakeTool("register_image"), _FakeTool("verify_candidate"), _FakeTool("approve")]
    decls_default = mod._mcp_tools_to_genai_declarations(tools, allow_approve=False)
    names_default = {d["name"] for d in decls_default}
    assert "register_image" in names_default
    assert "verify_candidate" in names_default
    assert "approve" not in names_default
    assert "hello" not in names_default

    decls_auto = mod._mcp_tools_to_genai_declarations(tools, allow_approve=True)
    assert "approve" in {d["name"] for d in decls_auto}
