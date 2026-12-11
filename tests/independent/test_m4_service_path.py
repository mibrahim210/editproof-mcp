"""Independent M4 end-to-end: my labelled fixtures through the tool-level service path
(register_image -> segment_product(agent mask) -> declare_zones -> verify_candidate(external)),
not by calling verify_candidate_bytes directly. Also the ICC-profile register_image check."""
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
    if exp.get("assumes_soft_agent_mask"):
        pytest.xfail("label assumes a grayscale agent mask is used as the A.7 soft mask; service.py passes soft_mask only "
                     "for source=='model' (see REVIEW M4)")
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


def test_icc_profiled_jpeg_registers_to_my_independent_srgb_conversion(svc):
    p = ROOT / "fixtures" / "bag3.jpg"
    if not p.exists():
        pytest.skip("real photo not present locally")
    spec = importlib.util.spec_from_file_location("mf", EVAL / "make_fixtures.py")
    mf = importlib.util.module_from_spec(spec); spec.loader.exec_module(mf)
    mine = mf._canon(p)
    reg = svc.register_image(source=ImageSource(path=str(p)), workspace_id="icc")
    assert any("icc" in c.lower() for c in reg.conversions), reg.conversions
    theirs = np.asarray(Image.open(io.BytesIO(svc.store.read_artifact(reg.image_id))).convert("RGB"))
    assert theirs.shape == mine.shape
    diff = np.abs(theirs.astype(int) - mine.astype(int))
    print("\nICC register_image vs independent conversion: max abs diff", diff.max(), "pixels differing", int((diff.any(2)).sum()))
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
