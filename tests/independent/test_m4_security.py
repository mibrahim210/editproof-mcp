"""Independent M4 security checks: path traversal on the read routes, SSRF/URL loader, approve bypass,
stored-XSS sinks in web/index.html, and u2netp weights not committed. Written from the spec (the written spec)."""
import json
import re
import socket
import subprocess
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from editproof import server
from editproof.core.types import EditProofError
from editproof.io_utils import load_bytes_from_url, validate_safe_https_url
from editproof.service import EditProofService
from editproof.store import Store

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def client(tmp_path):
    svc = EditProofService(Store(tmp_path / "data"))
    server.configure_service(svc)
    # plant secrets OUTSIDE the stores that a traversal would reach
    (tmp_path / "secret.json").write_text('{"v": "LEAKMARK"}')
    (tmp_path / "secret.md").write_text("LEAKMARK")
    (tmp_path / "secret.png").write_bytes(b"\x89PNG-LEAKMARK")
    (tmp_path / "data" / "secret.png").write_bytes(b"\x89PNG-LEAKMARK-in-data-root")   # data root, not the artifact dir
    (tmp_path / "data" / "editproof.db.json").write_text("x")
    svc.store.write_artifact("img_known", b"\x89PNG-ok")
    c = TestClient(server.create_http_app(public_host="127.0.0.1"), base_url="http://127.0.0.1")
    c.tmp = tmp_path
    yield c
    server.configure_service(None)


TRAVERSAL = ["../secret", "..%2fsecret", "%2e%2e%2fsecret", "%2e%2e/secret", "..\\secret", "..%5csecret", "%2e%2e%5csecret",
             "....//secret", "/etc/passwd", "%2fetc%2fpasswd", "C:/Windows/win", "C%3a%5cWindows%5cwin", "..%252fsecret",
             "secret%00", "img_known/../secret"]


@pytest.mark.parametrize("p", TRAVERSAL)
def test_artifact_route_never_serves_outside_store(client, p):
    r = client.get(f"/artifacts/{p}.png")
    assert b"LEAKMARK" not in r.content, (p, r.status_code)
    assert r.status_code in (400, 404, 405), (p, r.status_code)


@pytest.mark.parametrize("p", TRAVERSAL)
@pytest.mark.parametrize("ext", ["json", "md"])
def test_report_route_never_serves_outside_store(client, p, ext):
    r = client.get(f"/reports/{p}.{ext}")
    assert b"LEAKMARK" not in r.content, (p, r.status_code)
    assert r.status_code in (400, 404, 405), (p, r.status_code)


def test_windows_drive_relative_and_stream_names_are_refused(client):
    """On Windows pathlib treats 'C:name' as drive-relative and 'a:b' as an NTFS stream. The id validator must refuse ':'."""
    (Path.cwd() / "zz_probe_cwd.png").write_bytes(b"\x89PNG-cwd-probe")
    (Path.cwd() / "zz_probe_cwd.md").write_text("cwd-probe")
    try:
        for url in ("/artifacts/C:zz_probe_cwd.png", "/artifacts/C%3Azz_probe_cwd.png", "/reports/C:zz_probe_cwd.md",
                    "/reports/C%3Azz_probe_cwd.md"):
            r = client.get(url)
            assert b"cwd-probe" not in r.content, f"{url} served a file from the process CWD (status {r.status_code})"
    finally:
        (Path.cwd() / "zz_probe_cwd.png").unlink(missing_ok=True)
        (Path.cwd() / "zz_probe_cwd.md").unlink(missing_ok=True)


def test_known_artifact_still_served(client):
    r = client.get("/artifacts/img_known.png")
    assert r.status_code == 200 and r.content == b"\x89PNG-ok"


# ---- URL loader
BAD_URLS = ["http://example.com/a.png", "file:///etc/passwd", "ftp://example.com/a.png", "https://127.0.0.1/a.png",
            "https://[::1]/a.png", "https://localhost/a.png", "https://localhost./a.png", "https://169.254.169.254/latest",
            "https://10.0.0.5/a.png", "https://192.168.1.1/a.png", "https://172.16.0.1/a.png", "https://0.0.0.0/a.png",
            "https://[::ffff:127.0.0.1]/a.png", "https://[::ffff:7f00:1]/a.png", "https://2130706433/a.png",
            "https://0x7f000001/a.png", "https://017700000001/a.png", "https://user@127.0.0.1/a.png",
            "https://100.64.0.1/a.png", "https://100.100.100.200/latest/meta-data", "https://[fd00::1]/a.png",
            "https://[fe80::1]/a.png", "https://metadata.google.internal/a.png", "https://foo.local/a.png",
            "https://192.0.0.8/a.png", "https://198.18.0.1/a.png", "https://[64:ff9b::7f00:1]/a.png"]


@pytest.mark.parametrize("u", BAD_URLS)
def test_url_validator_blocks_internal_targets(u):
    with pytest.raises(EditProofError):
        validate_safe_https_url(u)


def test_dns_rebinding_the_validated_ip_is_the_connected_ip(monkeypatch):
    """Validation resolves the name once; the HTTP client must then connect to THAT address, not re-resolve."""
    real = socket.getaddrinfo
    calls = {"n": 0}
    hits = []

    def flip(host, port, *a, **k):
        if host != "rebind.test":
            return real(host, port, *a, **k)
        calls["n"] += 1
        ip = "93.184.216.34" if calls["n"] == 1 else "127.0.0.1"   # public at check time, loopback at connect time
        hits.append(ip)
        fam = socket.AF_INET
        return [(fam, socket.SOCK_STREAM, 6, "", (ip, port))]

    monkeypatch.setattr(socket, "getaddrinfo", flip)
    # a listener on loopback:443 would be the "internal service"; if the port is busy we still learn from `hits`
    srv = None
    try:
        srv = socket.socket(); srv.bind(("127.0.0.1", 443)); srv.listen(1); srv.settimeout(3)
    except OSError:
        srv = None
    try:
        with pytest.raises(EditProofError):
            load_bytes_from_url("https://rebind.test/a.png", timeout=3)
    finally:
        reached = False
        if srv:
            try:
                srv.accept(); reached = True
            except OSError:
                pass
            srv.close()
    assert not reached and hits[1:] == [] , f"URL loader re-resolved the host ({calls['n']} lookups, answers {hits}); the loader connected to 127.0.0.1: {reached}"


def test_download_cap_is_enforced_while_streaming(monkeypatch):
    import contextlib
    import httpx
    from editproof import io_utils
    monkeypatch.setattr(io_utils, "validate_safe_https_url", lambda u: u)
    sent = {"n": 0}

    class R:
        status_code = 200
        headers = {}
        def raise_for_status(self): pass
        def iter_bytes(self, chunk_size=0):
            for _ in range(10_000):
                sent["n"] += 1
                yield b"x" * 65536

    @contextlib.contextmanager
    def fake(*a, **k):
        yield R()

    monkeypatch.setattr(httpx, "stream", fake)
    with pytest.raises(EditProofError):
        io_utils.load_bytes_from_url("https://x.test/a", max_bytes=1_000_000)
    assert sent["n"] < 40, f"consumed {sent['n']} chunks before stopping"


def test_redirects_are_not_followed(monkeypatch):
    import contextlib
    import httpx
    from editproof import io_utils
    monkeypatch.setattr(io_utils, "validate_safe_https_url", lambda u: u)
    seen = {}

    class R:
        status_code = 302
        headers = {"location": "https://127.0.0.1/"}
    @contextlib.contextmanager
    def fake(method, url, **k):
        seen.update(k); yield R()
    monkeypatch.setattr(httpx, "stream", fake)
    with pytest.raises(EditProofError):
        io_utils.load_bytes_from_url("https://x.test/a")
    assert seen.get("follow_redirects") is False


# ---- approve has no web bypass
def _png():
    import io
    import numpy as np
    from PIL import Image
    a = np.zeros((300, 300, 3), np.uint8); a[:] = (200, 190, 180); a[90:210, 90:210] = (120, 60, 30)
    b = io.BytesIO(); Image.fromarray(a).save(b, "PNG"); return b.getvalue()


def test_api_approve_refuses_non_pass_and_stale_exactly_like_the_tool(client, tmp_path):
    import base64
    import io
    import numpy as np
    from PIL import Image
    svc = server.get_service()
    reg = svc.register_image(source=server.ImageSource(base64=base64.b64encode(_png()).decode()))
    m = np.zeros((300, 300), np.uint8); m[90:210, 90:210] = 255
    mb = io.BytesIO(); Image.fromarray(m).save(mb, "PNG")
    seg = svc.segment_product(image_id=reg.image_id, mask_base64=base64.b64encode(mb.getvalue()).decode())
    z = svc.declare_zones(image_id=reg.image_id, mask_id=seg.mask_id)
    c = svc.compose_candidate(image_id=reg.image_id, zones_id=z.zones_id, background_rgb=(255, 255, 255))
    v = svc.verify_candidate(image_id=reg.image_id, zones_id=z.zones_id, candidate_id=c.candidate_id)
    assert v.verdict == "Pass"
    # reject path: an externally edited candidate with one core pixel changed
    cand = Image.open(io.BytesIO(svc.store.read_artifact(c.candidate_id, ext="png"))).convert("RGB")
    arr = np.asarray(cand).copy(); arr[150, 150, 0] ^= 1
    bb = io.BytesIO(); Image.fromarray(arr).save(bb, "PNG")
    svc2 = svc
    bad = svc2.verify_candidate(image_id=reg.image_id, zones_id=z.zones_id,
                                external=server.ExternalCandidateInput(png=server.ImageSource(base64=base64.b64encode(bb.getvalue()).decode()),
                                                                       placement={"canvas": [300, 300], "offset": [0, 0]}, background_rgb=(255, 255, 255)))
    assert bad.verdict == "Reject"
    r = client.post("/api/approve", json={"verification_id": bad.verification_id, "reviewer": "x"})
    assert r.status_code == 409 and r.json()["code"] == "NOT_PASSED"
    # stale: overwrite the stored candidate, then try the web route on the Pass verification
    svc.store.artifact_path(c.candidate_id).write_bytes(bb.getvalue())
    r = client.post("/api/approve", json={"verification_id": v.verification_id, "reviewer": "x"})
    assert r.status_code == 409 and r.json()["code"] == "STALE_ARTIFACT"
    # no approval rows exist
    import sqlite3
    n = sqlite3.connect(svc.store.sqlite_path).execute("select count(*) from approval").fetchone()[0]
    assert n == 0


# ---- web view sinks
def test_web_view_inserts_no_untrusted_string_with_innerhtml():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    bad = []
    for m in re.finditer(r"innerHTML\s*=\s*`([^`]*)`", html, re.S):
        for expr in re.findall(r"\$\{([^}]*)\}", m.group(1)):
            if not re.fullmatch(r"\s*(esc|escapeHtml|escapeHTML)\(.*\)\s*", expr):
                bad.append(expr.strip())
    assert not bad, f"unescaped interpolations in innerHTML templates: {sorted(set(bad))}"


def test_model_weights_and_real_photos_are_not_tracked():
    files = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    assert not [f for f in files if f.endswith((".onnx", ".pt", ".pth", ".bin", ".safetensors"))]
    assert not [f for f in files if f.startswith("eval/fixtures/real/") or re.match(r"fixtures/(?!licensed/).*\.(jpg|jpeg|png|webp)$", f)]
