"""Independent M0 check: raw JSON-RPC over stdio and raw HTTP against /mcp and /.

Deliberately does NOT use the project's tests or the SDK client, so a bug in
the SDK client wrapper cannot hide a server problem.
"""
import json
import os
import socket
import subprocess
import sys
import time

import httpx

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
INIT = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
    "protocolVersion": "2025-06-18", "capabilities": {},
    "clientInfo": {"name": "indep", "version": "0"}}}
HDRS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


def _sse_json(text):
    for line in text.splitlines():
        if line.startswith("data:"):
            return json.loads(line[5:].strip())
    return json.loads(text)


def test_stdio_raw_jsonrpc_hello():
    p = subprocess.Popen([sys.executable, "-m", "editproof.server", "--transport", "stdio"],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         text=True, cwd=ROOT)
    try:
        def send(m): p.stdin.write(json.dumps(m) + "\n"); p.stdin.flush()
        send(INIT); r = json.loads(p.stdout.readline())
        assert r["result"]["serverInfo"]["name"] == "editproof"
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
              "params": {"name": "hello", "arguments": {"name": "raw"}}})
        r = json.loads(p.stdout.readline())
        assert "raw" in json.dumps(r["result"]) and not r["result"].get("isError")
    finally:
        p.kill()


def test_http_raw_mcp_and_index_and_host_protection():
    port = _free_port()
    env = dict(os.environ, PUBLIC_HOST="127.0.0.1", PORT=str(port))
    p = subprocess.Popen([sys.executable, "-m", "editproof.server", "--transport", "http", "--port", str(port)],
                         env=env, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try: httpx.get(base + "/", timeout=0.5); break
            except Exception: time.sleep(0.1)
        r = httpx.get(base + "/"); assert r.status_code == 200 and "EditProof" in r.text
        r = httpx.post(base + "/mcp", json=INIT, headers=HDRS); assert r.status_code == 200, r.text
        assert _sse_json(r.text)["result"]["serverInfo"]["name"] == "editproof"
        # stateless: call a tool with no prior session
        call = {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                "params": {"name": "hello", "arguments": {"name": "stateless"}}}
        r = httpx.post(base + "/mcp", json=call, headers=HDRS); assert r.status_code == 200, r.text
        assert "stateless" in r.text
        # DNS-rebinding protection: foreign Host header must be refused
        r = httpx.post(base + "/mcp", json=INIT, headers={**HDRS, "Host": "evil.example"})
        assert r.status_code in (400, 403, 421), r.status_code
        # oversize body refused (>16 MiB)
        r = httpx.post(base + "/mcp", content=b"x" * (17 * 1024 * 1024), headers=HDRS, timeout=30)
        assert r.status_code in (400, 413), r.status_code
    finally:
        p.kill()
