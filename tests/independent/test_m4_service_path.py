"""Independent M4 end-to-end: my labelled fixtures through the tool-level service path
(register_image -> segment_product(agent mask) -> declare_zones -> verify_candidate(external)),
not by calling verify_candidate_bytes directly. Also an ICC-profile register_image check (synthetic profile)."""
import base64
import importlib.util
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from editproof.io_utils import ImageSource
from editproof.service import EditProofService, ExternalCandidateInput
from editproof.store import Store

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "eval"
LABELS = json.loads((EVAL / "labels" / "expected.json").read_text())["synthetic"]
b64 = lambda b: base64.b64encode(b).decode()


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    return EditProofService(Store(tmp_path_factory.mktemp("svc")))


def _run(svc, fid):
    d = json.loads((EVAL / "fixtures" / "synthetic" / fid / "fixture.json").read_text())
    f = d["files"]
    rd = lambda k: (EVAL / f[k]).read_bytes()
    ws = fid
    reg = svc.register_image(source=ImageSource(base64=b64(rd("source"))), workspace_id=ws)
    seg = svc.segment_product(image_id=reg.image_id, mask_base64=b64(rd("mask")), workspace_id=ws)
    z = svc.declare_zones(image_id=reg.image_id, mask_id=seg.mask_id, workspace_id=ws)
    ext = ExternalCandidateInput(png=ImageSource(base64=b64(rd("candidate"))),
                                 alpha_png=ImageSource(base64=b64(rd("alpha_png"))) if "alpha_png" in f else None,
                                 placement=d["placement"], background_rgb=tuple(d["background_rgb"]))
    return svc.verify_candidate(image_id=reg.image_id, zones_id=z.zones_id, external=ext, workspace_id=ws)


@pytest.mark.parametrize("fid", sorted(k for k in LABELS if not k.endswith("a_jpeg_candidate")))
def test_tool_path_matches_label(svc, fid):
    exp = LABELS[fid]
    r = _run(svc, fid)
    assert r.verdict == exp["expected_verdict"], (fid, exp["expected_reason"], [(c.check, c.result) for c in r.checks if c.result in ("Review", "Reject")])


def test_jpeg_candidate_via_tool_path_is_rejected(svc):
    fid = "syn_bottle__a_jpeg_candidate"
    d = json.loads((EVAL / "fixtures" / "synthetic" / fid / "fixture.json").read_text())
    f = d["files"]
    reg = svc.register_image(source=ImageSource(base64=b64((EVAL / f["source"]).read_bytes())), workspace_id="jpg")
    seg = svc.segment_product(image_id=reg.image_id, mask_base64=b64((EVAL / f["mask"]).read_bytes()), workspace_id="jpg")
    z = svc.declare_zones(image_id=reg.image_id, mask_id=seg.mask_id, workspace_id="jpg")
    ext = ExternalCandidateInput(png=ImageSource(base64=b64((EVAL / f["candidate"]).read_bytes())),
                                 alpha_png=ImageSource(base64=b64((EVAL / f["alpha_png"]).read_bytes())),
                                 placement=d["placement"], background_rgb=tuple(d["background_rgb"]))
    assert svc.verify_candidate(image_id=reg.image_id, zones_id=z.zones_id, external=ext, workspace_id="jpg").verdict == "Reject"


def _s15(x):
    return int(round(x * 65536)).to_bytes(4, "big", signed=True)


def _adobe_rgb_like_profile():
    """A hand-built ICC v2 matrix/TRC display profile (Adobe RGB primaries, D50, gamma 2.2), so the ICC test does not
    need a photo that carries a profile."""
    import struct

    def xyz(x, y, z):
        return b"XYZ " + bytes(4) + _s15(x) + _s15(y) + _s15(z)

    def curv(g):
        return b"curv" + bytes(4) + struct.pack(">I", 1) + struct.pack(">H", int(round(g * 256))) + bytes(2)

    def text(t):
        return b"text" + bytes(4) + t + b"\0"

    def desc(t):
        t = t + b"\0"
        return b"desc" + bytes(4) + struct.pack(">I", len(t)) + t + bytes(4 + 4 + 2 + 1 + 67)

    tags = {
        b"desc": desc(b"Test Adobe-like RGB"),
        b"cprt": text(b"public domain test profile"),
        b"wtpt": xyz(0.9642, 1.0, 0.8249),
        b"rXYZ": xyz(0.60974, 0.31111, 0.01947),
        b"gXYZ": xyz(0.20528, 0.62567, 0.06087),
        b"bXYZ": xyz(0.14919, 0.06322, 0.74457),
        b"rTRC": curv(2.19921875),
        b"gTRC": curv(2.19921875),
        b"bTRC": curv(2.19921875),
    }
    n = len(tags)
    offset = 128 + 4 + 12 * n
    table, body = b"", b""
    for sig, data in tags.items():
        pad = (-len(data)) % 4
        table += sig + struct.pack(">II", offset + len(body), len(data))
        body += data + bytes(pad)
    size = offset + len(body)
    header = (struct.pack(">I", size) + b"lcms" + struct.pack(">I", 0x02100000) + b"mntr" + b"RGB " + b"XYZ "
              + bytes(12) + b"acsp" + bytes(4 + 4 + 4 + 4 + 8) + struct.pack(">I", 0)
              + _s15(0.9642) + _s15(1.0) + _s15(0.8249) + b"lcms" + bytes(44))
    assert len(header) == 128
    return header + struct.pack(">I", n) + table + body


def test_icc_profiled_jpeg_registers_to_my_independent_srgb_conversion(svc, tmp_path):
    """A JPEG tagged with a non-sRGB profile must be converted to sRGB exactly like an independent ImageCms conversion
    (the old version of this test used a private photo and is skipped without it; this one is self-contained)."""
    rng = np.random.default_rng(7)
    base = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:96, 0:128]
    base[..., 0] = np.clip(xx * 2 + base[..., 0] // 8, 0, 255)  # saturated, gamut-relevant colours
    base[..., 1] = np.clip(yy * 2 + base[..., 1] // 8, 0, 255)
    p = tmp_path / "tagged.jpg"
    Image.fromarray(base).save(p, "JPEG", quality=95, subsampling=0, icc_profile=_adobe_rgb_like_profile())
    spec = importlib.util.spec_from_file_location("mf", EVAL / "make_fixtures.py")
    mf = importlib.util.module_from_spec(spec); spec.loader.exec_module(mf)
    mine = mf._canon(p)
    untagged = np.asarray(Image.open(p).convert("RGB"))
    assert np.abs(mine.astype(int) - untagged.astype(int)).max() > 5, "profile did not change any pixel: test is vacuous"
    reg = svc.register_image(source=ImageSource(path=str(p)), workspace_id="icc")
    assert any("icc" in c.lower() for c in reg.conversions), reg.conversions
    theirs = np.asarray(Image.open(io.BytesIO(svc.store.read_artifact(reg.image_id))).convert("RGB"))
    assert theirs.shape == mine.shape
    diff = np.abs(theirs.astype(int) - mine.astype(int))
    assert diff.max() == 0, f"canonical decode differs from an independent ImageCms conversion (max {diff.max()})"


def test_service_and_server_contain_no_verdict_or_threshold_logic():
    import ast
    for name in ("service.py", "server.py", "io_utils.py"):
        tree = ast.parse((ROOT / "src" / "editproof" / name).read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            if isinstance(n, ast.Compare):
                src = ast.unparse(n)
                assert "config." not in src and "THRESHOLD" not in src.upper() and "FRACTION" not in src.upper(), f"{name}:{n.lineno}: {src}"
            if isinstance(n, ast.Constant) and n.value in ("Reject", "Review", "Pass"):
                pytest.fail(f"{name}:{n.lineno} verdict literal {n.value!r}")
