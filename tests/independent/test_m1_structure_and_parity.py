"""Independent M1 structure checks and zone parity against my own A.2/A.3 implementation."""
import ast
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from editproof.core.zones import compute_radii, compute_zones

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "src" / "editproof"
_spec = importlib.util.spec_from_file_location("mf", ROOT / "eval" / "make_fixtures.py")
mf = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(mf)


def _imports(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            out.add(base)
            out |= {f"{base}.{a.name}" if base else a.name for a in n.names}
    return out


@pytest.mark.parametrize("root", ["editproof.core.verify", "editproof.core.policy", "editproof.core.zones",
                                  "editproof.core.canonical", "editproof.core.report", "editproof.store"])
def test_verifier_side_modules_never_reach_compose_transitively(root):
    seen, todo = set(), [root]
    while todo:
        m = todo.pop()
        if m in seen or not m.startswith("editproof"):
            continue
        seen.add(m)
        p = PKG.joinpath(*m.split(".")[1:])
        f = p.with_suffix(".py") if p.with_suffix(".py").exists() else p / "__init__.py"
        if not f.exists():
            continue  # an imported name (function/class), not a module
        for i in _imports(f):
            assert "compose" not in i.lower().split("."), f"{m} imports {i}"
            todo.append(i)
    assert "editproof.core.compose" not in seen


def test_policy_has_no_image_or_array_imports():
    imps = _imports(PKG / "core" / "policy.py")
    banned = ("numpy", "PIL", "scipy", "cv2", "io", "hashlib")
    bad = [i for i in imps if i.split(".")[0] in banned]
    assert not bad, f"policy.py must only map measured values to verdicts; found imports {bad}"


@pytest.mark.xfail(strict=False, reason="SHOULD-FIX: evaluate_mask_and_zones calls zones.opening.sum() (array reduction) inside policy.py")
def test_policy_does_no_array_arithmetic():
    tree = ast.parse((PKG / "core" / "policy.py").read_text(encoding="utf-8"))
    array_methods = {"sum", "any", "all", "astype", "mean", "nonzero", "count_nonzero", "reshape", "tobytes"}
    hits = [f"line {n.lineno}: .{n.func.attr}()" for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in array_methods]
    assert not hits, hits


def test_verdict_words_only_decided_in_policy():
    for name in ("verify.py", "zones.py", "placement.py", "canonical.py", "compose.py"):
        src = (PKG / "core" / name).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and n.value in ("Reject", "Review", "Pass"):
                pytest.fail(f"{name}:{n.lineno} contains verdict literal {n.value!r}")


def test_server_has_no_integrity_imports():
    imps = _imports(PKG / "server.py")
    assert not any(i.startswith("editproof.core.verify") or i.startswith("editproof.core.zones") for i in imps)


def test_radii_rule_is_exact_integer_half_up():
    """Decision after M1: r = max(min, (k*s + 500) // 1000), k=3 core / k=4 band; no floats."""
    for s in list(range(1, 4097, 7)) + [500, 1125, 1500, 2500, 3500, 4096]:
        exp = (max(2, (3 * s + 500) // 1000), max(3, (4 * s + 500) // 1000))
        assert mf.radii(s, s + 100) == exp
        assert compute_radii(s, s + 100) == exp, f"s={s}"
    # boundary cases that half-to-even gets wrong
    assert compute_radii(1500, 1600) == (5, 6) and compute_radii(3500, 3600) == (11, 14)
    assert compute_radii(1125, 1200) == (3, 5)


def test_thin_min_is_exact_integer_half_up():
    for h, w in [(100, 100), (500, 500), (1500, 1200), (1234, 4000), (4096, 4096), (777, 1111)]:
        exp = max(25, (2 * h * w + 50000) // 100000)
        z = compute_zones(np.pad(np.ones((h - 40, w - 40), np.uint8) * 255, 20))
        assert z.thin_min_px == exp, (h, w)


def _random_masks():
    rng = np.random.default_rng(7)
    yield np.zeros((60, 80), bool)                 # empty mask
    yield np.ones((60, 80), bool)                  # full image (touches every border)
    for _ in range(40):
        h, w = int(rng.integers(40, 140)), int(rng.integers(40, 140))
        m = np.zeros((h, w), bool)
        for _ in range(int(rng.integers(1, 5))):
            y0, x0 = int(rng.integers(0, h - 6)), int(rng.integers(0, w - 6))
            m[y0:y0 + int(rng.integers(1, h - y0)), x0:x0 + int(rng.integers(1, w - x0))] = True
        yield m


def test_zone_parity_with_independent_implementation():
    mf.CONN8 = True  # the project labels T 8-connected
    try:
        for m in _random_masks():
            theirs = compute_zones((m * 255).astype(np.uint8))
            assert (theirs.opening <= theirs.M).all(), "opening not subset of M"
            if not m.any():
                assert not theirs.C.any() and not theirs.D.any()
                continue
            mine = mf.zones(m)
            assert np.array_equal(theirs.C, mine["C"]) and np.array_equal(theirs.D, mine["D"])
            assert np.array_equal(theirs.opening, mine["O"])
            assert sorted(r.area_px for r in theirs.thin_regions) == sorted(t["area"] for t in mine["thin"])
    finally:
        mf.CONN8 = False


@pytest.mark.parametrize("fid", ["syn_bag_a", "syn_bag_b", "syn_bottle", "syn_fuzzy"])
def test_zone_parity_on_challenge_sources(fid):
    from PIL import Image
    mask = np.asarray(Image.open(ROOT / "eval" / "fixtures" / "synthetic" / "sources" / fid / "mask.png").convert("L"))
    theirs = compute_zones(mask)
    mf.CONN8 = True
    try:
        mine = mf.zones(mask >= 128)
    finally:
        mf.CONN8 = False
    assert (theirs.r_core_px, theirs.r_band_px) == (mine["rc"], mine["rb"])
    assert np.array_equal(theirs.C, mine["C"]) and np.array_equal(theirs.D, mine["D"])
    assert sorted(r.area_px for r in theirs.thin_regions) == sorted(t["area"] for t in mine["thin"])
