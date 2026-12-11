"""Independent M2 checks on approval binding, verify_artifact, attempt budget and workspace scoping.

Drives the project's Store + verify_candidate_bytes with my pre-labelled fixtures; the expectations come
from the spec (Tech Stack section 8, proposal 6.5/6.6, A.9), not from reading the implementation's tests.
"""
import hashlib
import io
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from editproof.config import CONFIG_VERSION
from editproof.core.placement import Placement
from editproof.core.types import EditProofError
from editproof.core.verify import verify_candidate_bytes
from editproof.core.zones import compute_zones
from editproof.store import Store

EVAL = Path(__file__).resolve().parents[2] / "eval"


def _fx(fid):
    d = json.loads((EVAL / "fixtures" / "synthetic" / fid / "fixture.json").read_text())
    f = d["files"]
    rd = lambda k: (EVAL / f[k]).read_bytes() if k in f else None
    return d, rd("source"), rd("mask"), rd("candidate"), rd("alpha_png"), f


def register(store, fid, ws="default", lone_image=None):
    d, src_b, mask_b, cand_b, alpha_b, f = _fx(fid)
    src = np.asarray(Image.open(io.BytesIO(src_b)).convert("RGB")).copy()
    mask = np.asarray(Image.open(io.BytesIO(mask_b)).convert("L")).copy()
    h, w = src.shape[:2]
    img = lone_image or store.save_image(workspace_id=ws, role="main", upload_sha256=hashlib.sha256(src_b).hexdigest(),
                                         canonical_sha256="0" * 64, width=w, height=h, conversions=[], canonical_png_bytes=src_b)
    msk = store.save_mask(workspace_id=ws, image_id=img["id"], source="agent", model="agent", weights_sha256="",
                          mask_sha256=hashlib.sha256(mask_b).hexdigest(), uncertain_fraction=None, scale={}, mask_png_bytes=mask_b)
    z = compute_zones(mask)
    zon = store.save_zones(workspace_id=ws, image_id=img["id"], mask_id=msk["id"], config_version=CONFIG_VERSION,
                           r_core=z.r_core_px, r_band=z.r_band_px, areas={"M": z.area_M, "C": z.area_C, "band": z.area_band},
                           hashes={"core": z.hash_core, "band": z.hash_band, "background": z.hash_background},
                           thin_regions=[r.model_dump() for r in z.thin_regions], findings=[])
    cand = store.save_candidate(workspace_id=ws, image_id=img["id"], zones_id=zon["id"], placement=d["placement"],
                                background_rgb=d["background_rgb"], candidate_png_bytes=cand_b, output_sha256=None,
                                file_sha256=hashlib.sha256(cand_b).hexdigest(), alpha_png_bytes=alpha_b)
    p = Placement(canvas=tuple(d["placement"]["canvas"]), offset=tuple(d["placement"]["offset"]))
    return dict(img=img, z=z, zon=zon, cand=cand, src=src, mask=mask, p=p, d=d, cand_b=cand_b, alpha_b=alpha_b)


def run(store, r, ws="default"):
    res = verify_candidate_bytes(r["src"], r["z"], r["cand_b"], r["p"], tuple(r["d"]["background_rgb"]),
                                 alpha_png_bytes=r["alpha_b"], soft_mask=r["mask"])
    ver = store.record_verification(workspace_id=ws, candidate_id=r["cand"]["id"], image_id=r["img"]["id"], zones_id=r["zon"]["id"],
                                    verdict=res.verdict, checks=res.checks, config_version=res.config_version,
                                    verified_output_sha256=res.verified_output_sha256)
    return res, ver


@pytest.fixture()
def store(tmp_path):
    return Store(tmp_path / "data")


def test_pass_approves_and_binds_to_output_hash(store):
    r = register(store, "syn_bottle__v_bg_swap_binary")
    res, ver = run(store, r)
    assert res.verdict == "Pass" and ver["verdict"] == "Pass" and ver["attempt"] == 1
    a = store.create_approval(verification_id=ver["id"], reviewer="Reviewer One")
    assert a.output_sha256 == res.verified_output_sha256 and len(a.output_sha256) == 64
    assert store.verify_approved_artifact(approval_id=a.approval_id, presented_png_bytes=r["cand_b"]).result == "Match"


@pytest.mark.parametrize("fid,verdict", [("syn_bottle__e_band_pixel_tamper", "Reject"), ("syn_bag_b__e_strap_faded_review", "Review")])
def test_approval_refused_unless_pass(store, fid, verdict):
    r = register(store, fid)
    res, ver = run(store, r)
    assert res.verdict == verdict
    with pytest.raises(EditProofError) as e:
        store.create_approval(verification_id=ver["id"], reviewer="x")
    assert e.value.code == "NOT_PASSED"


def test_file_changed_on_disk_after_verification_blocks_approval(store):
    r = register(store, "syn_bottle__v_bg_swap_binary")
    _, ver = run(store, r)
    d, _, _, _, _, f = _fx("syn_bottle__a_tamper_after_approval")
    tampered = (EVAL / f["candidate_tampered"]).read_bytes()
    store.artifact_path(r["cand"]["artifact_id"]).write_bytes(tampered)  # attacker edits the stored file
    with pytest.raises(EditProofError) as e:
        store.create_approval(verification_id=ver["id"], reviewer="x")
    assert e.value.code == "STALE_ARTIFACT"


def test_verify_artifact_tamper_reencode_and_jpeg(store):
    r = register(store, "syn_bottle__a_tamper_after_approval")
    res, ver = run(store, r)
    assert res.verdict == "Pass"
    a = store.create_approval(verification_id=ver["id"], reviewer="x")
    d, _, _, _, _, f = _fx("syn_bottle__a_tamper_after_approval")
    rd = lambda k: (EVAL / f[k]).read_bytes()
    check = lambda b: store.verify_approved_artifact(approval_id=a.approval_id, presented_png_bytes=b).result
    assert check(rd("candidate")) == "Match"
    assert check(rd("candidate_reencoded")) == "Match"          # same pixels, different bytes/metadata
    assert check(rd("candidate_tampered")) == "STALE_ARTIFACT"   # one bit in one core pixel
    jpg = io.BytesIO(); Image.open(io.BytesIO(r["cand_b"])).convert("RGB").save(jpg, "JPEG", quality=100)
    assert check(jpg.getvalue()) == "STALE_ARTIFACT"
    assert check(b"garbage") == "STALE_ARTIFACT"


def test_third_evaluated_candidate_is_refused_and_db_blocks_a_raw_insert(store):
    r1 = register(store, "syn_bottle__v_bg_swap_binary")
    run(store, r1)
    r2 = register(store, "syn_bottle__e_band_pixel_tamper", lone_image=r1["img"])
    # reuse same image id for 2nd + 3rd candidates
    _, v2 = run(store, r2)
    assert v2["attempt"] == 2
    r3 = register(store, "syn_bottle__b_pixel_off", lone_image=r1["img"])
    with pytest.raises(EditProofError) as e:
        run(store, r3)
    assert e.value.code == "ATTEMPT_LIMIT"
    con = sqlite3.connect(store.sqlite_path)
    with pytest.raises(sqlite3.IntegrityError):  # bypass the Python layer entirely
        con.execute("INSERT INTO verification (id,workspace_id,candidate_id,image_id,zones_id,attempt,verdict,checks_json,"
                    "config_version,created_at) VALUES ('x','default',?,?,?,3,'Pass','[]','v','t')",
                    (r3["cand"]["id"], r1["img"]["id"], r3["zon"]["id"]))
    con.close()


@pytest.mark.xfail(strict=False, reason="OBSERVATION (SHOULD-FIX): re-verifying the same candidate consumes attempt 2; see REVIEW M2")
def test_reverifying_the_same_candidate_does_not_burn_the_second_attempt(store):
    """OBSERVATION: the budget is two evaluated *candidates*; re-checking one candidate is not a new candidate."""
    r = register(store, "syn_bottle__e_band_pixel_tamper")
    run(store, r)
    _, v = run(store, r)
    assert v["attempt"] == 1, f"same candidate re-verified was counted as attempt {v['attempt']}"


def test_workspace_isolation_and_unguessable_ids(store):
    r = register(store, "syn_bottle__v_bg_swap_binary", ws="A")
    with pytest.raises(EditProofError):
        store.get_image(r["img"]["id"], workspace_id="B")
    with pytest.raises(EditProofError):
        store.get_candidate(r["cand"]["id"], workspace_id="B")
    for pre, obj in (("img", r["img"]), ("cand", r["cand"]), ("zon", r["zon"])):
        assert obj["id"].startswith(pre + "_") and len(obj["id"].split("_", 1)[1]) == 32
    _, ver = run(store, r, ws="A")
    with pytest.raises(EditProofError):
        store.create_approval(workspace_id="B", verification_id=ver["id"], reviewer="x")


def test_artifact_ids_cannot_traverse(store):
    for bad in ("../x", "a/b", "a\\b", "x\x00y"):
        with pytest.raises(EditProofError):
            store.write_artifact(bad, b"x")


def test_report_carries_realised_widths_config_version_and_no_payloads(store):
    from editproof.core.report import build_report_data, render_report_json, render_report_markdown
    r = register(store, "syn_bag_a__v_bg_swap_soft")
    res, ver = run(store, r)
    assert res.verdict == "Pass"
    a = store.create_approval(verification_id=ver["id"], reviewer="Reviewer One")
    rep = build_report_data(store, approval_id=a.approval_id)
    jb, _ = render_report_json(rep)
    mb, _ = render_report_markdown(rep)
    j = json.loads(jb)
    assert j["zones"]["r_core_px"] == r["z"].r_core_px == 4 and j["zones"]["r_band_px"] == 5
    assert j["config_version"] == CONFIG_VERSION
    assert j["approval"]["output_sha256"] == res.verified_output_sha256
    assert j["zones"]["thin_regions"], "thin regions must be disclosed in the report (A.3)"
    blob = (jb + mb).decode("utf-8", "ignore").lower()
    for forbidden in ("base64", "api_key", "gemini_api", "sandcovery_api", "iVBORw0KGgo".lower()):
        assert forbidden not in blob, forbidden
    assert "not" in blob and "certif" in blob  # non-certification disclaimer present


# ---- recomputation-only baseline (proposal 9): core + band + background equality, nothing else
RECOMPUTE_ONLY = {"core_exact_equality", "band_recomputation", "background_exact_colour", "d_containment",
                  "candidate_format", "canvas_dimensions"}


def _baseline(res):
    return "Reject" if any(c.result == "Reject" for c in res.checks if c.check in RECOMPUTE_ONLY) else "Pass"


def test_recompute_only_baseline_passes_faded_strap_cases_that_the_full_verifier_catches():
    labels = json.loads((EVAL / "labels" / "expected.json").read_text())["synthetic"]
    flagged = sorted(k for k, v in labels.items() if v["baseline_recompute_only_passes"])
    assert flagged
    miss, caught = [], []
    for fid in flagged:
        d, src_b, mask_b, cand_b, alpha_b, f = _fx(fid)
        src = np.asarray(Image.open(io.BytesIO(src_b)).convert("RGB")).copy()
        mask = np.asarray(Image.open(io.BytesIO(mask_b)).convert("L")).copy()
        p = Placement(canvas=tuple(d["placement"]["canvas"]), offset=tuple(d["placement"]["offset"]))
        res = verify_candidate_bytes(src, compute_zones(mask), cand_b, p, tuple(d["background_rgb"]),
                                     alpha_png_bytes=alpha_b, soft_mask=mask)
        assert _baseline(res) == "Pass", f"{fid}: recomputation-only should pass this candidate"
        (caught if res.verdict != "Pass" else miss).append((fid, res.verdict))
    print("\nbaseline passes all", len(flagged), "flagged; full verifier catches", len(caught), "misses", [m[0] for m in miss])
    assert any("strap_erased" in f for f, _ in caught) and any("strap_faded_review" in f for f, _ in caught)
