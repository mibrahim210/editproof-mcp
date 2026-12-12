"""Challenge-set evaluation runner for EditProof.

Reads `eval/labels/expected.json` and the committed fixtures under `eval/fixtures/`,
runs the full EditProof verifier alongside two baselines:
  1. `naive_pixel_diff`  — whole-image exact pixel equality against canonical source
  2. `recomputation_only` — core + band recomputation + background + containment + format
                            (ignores A.3/A.4 opacity, A.5 proportions, A.7 uncertainty)

Writes:
  - `eval/results/results.md` and `eval/results/results.json` (committed splits ONLY:
    `synthetic` and `licensed`; NEVER includes `real` local-only fixtures)
  - Optional `eval/results/real_local_results.md` and `eval/results/real_local_results.json`
    (gitignored) when `--include-real-local` is passed and `eval/fixtures/real/` is present.

NEVER modifies `eval/labels/` or `eval/fixtures/`.

Usage:
    uv run python eval/run_challenge.py
    uv run python eval/run_challenge.py --include-real-local
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from editproof.config import CONFIG_VERSION, PACKAGE_VERSION
from editproof.core.canonical import canonicalize_image
from editproof.core.placement import Placement
from editproof.core.types import EditProofError
from editproof.core.verify import verify_artifact, verify_candidate_bytes
from editproof.core.zones import compute_zones

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "eval"
LABELS_PATH = EVAL_DIR / "labels" / "expected.json"
REAL_LOCAL_LABELS_PATH = EVAL_DIR / "labels" / "real_local_expected.json"
RESULTS_DIR = EVAL_DIR / "results"

_RECOMPUTE_ONLY_CHECKS = frozenset(
    {
        "mask_non_empty",
        "core_non_empty",
        "d_containment",
        "alpha_format",
        "alpha_zone_contract",
        "candidate_format",
        "canvas_dimensions",
        "core_exact_equality",
        "band_recomputation",
        "background_exact_colour",
    }
)


def _git_commit_short() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _naive_pixel_diff_verdict(source_rgb: np.ndarray, candidate_bytes: bytes) -> str:
    """Baseline 1: whole-image exact pixel equality against canonical source."""
    try:
        cand = canonicalize_image(candidate_bytes, require_png=True)
    except EditProofError:
        return "Reject"
    if cand.rgb.shape != source_rgb.shape:
        return "Reject"
    return "Pass" if np.array_equal(cand.rgb, source_rgb) else "Reject"


def _recomputation_only_verdict(checks: tuple[Any, ...]) -> str:
    """Baseline 2: ignores A.3/A.4 opacity, A.5 proportions, and A.7 uncertainty."""
    for chk in checks:
        if chk.check in _RECOMPUTE_ONLY_CHECKS and chk.result == "Reject":
            return "Reject"
    return "Pass"


def _evaluate_fixture(split: str, fid: str, label: dict[str, Any]) -> dict[str, Any]:
    fixture_path = EVAL_DIR / "fixtures" / split / fid / "fixture.json"
    if not fixture_path.is_file():
        raise FileNotFoundError(f"Fixture file missing: {fixture_path}")
    fx = json.loads(fixture_path.read_text(encoding="utf-8"))
    files: dict[str, str] = fx["files"]

    src_bytes = (EVAL_DIR / files["source"]).read_bytes()
    mask_bytes = (EVAL_DIR / files["mask"]).read_bytes()
    cand_bytes = (EVAL_DIR / files["candidate"]).read_bytes()
    alpha_bytes = (EVAL_DIR / files["alpha_png"]).read_bytes() if "alpha_png" in files else None

    src_canon = canonicalize_image(src_bytes)
    mask_arr = np.ascontiguousarray(
        np.asarray(Image.open(io.BytesIO(mask_bytes)).convert("L"), dtype=np.uint8)
    )
    zones = compute_zones(mask_arr)
    is_strictly_binary = bool(np.all((mask_arr == 0) | (mask_arr == 255)))
    placement = Placement(**fx["placement"])
    bg = tuple(int(c) for c in fx["background_rgb"])

    ver = verify_candidate_bytes(
        src_canon.rgb,
        zones,
        cand_bytes,
        placement,
        bg,  # type: ignore[arg-type]
        alpha_png_bytes=alpha_bytes,
        soft_mask=None if is_strictly_binary else mask_arr,
        uncertainty_na_reason=(
            "binary agent mask: boundary uncertainty not measured"
            if is_strictly_binary
            else ""
        ),
    )

    naive_verdict = _naive_pixel_diff_verdict(src_canon.rgb, cand_bytes)
    recomp_verdict = _recomputation_only_verdict(ver.checks)

    # Handle post-approval artifact tamper fixtures
    artifact_checks: dict[str, str] | None = None
    effective_verdict = ver.verdict
    effective_recomp = recomp_verdict
    effective_naive = naive_verdict

    if "expected_artifact" in label and ver.verified_output_sha256:
        orig_res = verify_artifact(ver.verified_output_sha256, cand_bytes).result
        reenc_res = verify_artifact(
            ver.verified_output_sha256, (EVAL_DIR / files["candidate_reencoded"]).read_bytes()
        ).result
        tamp_res = verify_artifact(
            ver.verified_output_sha256, (EVAL_DIR / files["candidate_tampered"]).read_bytes()
        ).result
        artifact_checks = {
            "original": orig_res,
            "reencoded_same_pixels": reenc_res,
            "tampered": tamp_res,
        }
        # For harmful/valid summary tables, a caught post-approval tamper maps to Reject.
        effective_verdict = "Reject" if (ver.verdict == "Pass" and tamp_res == "STALE_ARTIFACT") else ver.verdict
        # Naive / recomputation baselines do not implement artifact hash binding.
        effective_recomp = "Pass"
        effective_naive = _naive_pixel_diff_verdict(
            src_canon.rgb, (EVAL_DIR / files["candidate_tampered"]).read_bytes()
        )

    label_match = ver.verdict == label["expected_verdict"]
    if artifact_checks is not None:
        label_match = label_match and (artifact_checks == label["expected_artifact"])

    return {
        "fixture_id": fid,
        "split": split,
        "source": label.get("source"),
        "recipe": label.get("recipe"),
        "group": label.get("group"),
        "tier": label.get("tier"),
        "harmful": bool(label.get("harmful", False)),
        "designed_gap": bool(label.get("designed_gap", False)),
        "expected_verdict": label["expected_verdict"],
        "editproof_verdict": ver.verdict,
        "editproof_effective_verdict": effective_verdict,
        "recomputation_only_verdict": effective_recomp,
        "naive_pixel_diff_verdict": effective_naive,
        "artifact_checks": artifact_checks,
        "label_match": label_match,
    }


def _summarize_rows(rows: list[dict[str, Any]], verdict_key: str) -> dict[str, Any]:
    harmful = [r for r in rows if r["harmful"]]
    valid = [r for r in rows if not r["harmful"]]
    h_n = len(harmful)
    v_n = len(valid)

    return {
        "total": len(rows),
        "harmful_total": h_n,
        "harmful_reject": sum(1 for r in harmful if r[verdict_key] == "Reject"),
        "harmful_review": sum(1 for r in harmful if r[verdict_key] == "Review"),
        "harmful_pass_missed": sum(1 for r in harmful if r[verdict_key] == "Pass"),
        "harmful_designed_gap_missed": sum(
            1 for r in harmful if r[verdict_key] == "Pass" and r["designed_gap"]
        ),
        "valid_total": v_n,
        "valid_pass": sum(1 for r in valid if r[verdict_key] == "Pass"),
        "valid_review_false_alarm": sum(1 for r in valid if r[verdict_key] == "Review"),
        "valid_reject_false_alarm": sum(1 for r in valid if r[verdict_key] == "Reject"),
    }


def _summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tiers = ["all", "core", "edge"]
    systems = {
        "editproof": "editproof_effective_verdict",
        "recomputation_only": "recomputation_only_verdict",
        "naive_pixel_diff": "naive_pixel_diff_verdict",
    }
    by_tier: dict[str, Any] = {}
    for tier in tiers:
        sub = rows if tier == "all" else [r for r in rows if r["tier"] == tier]
        by_tier[tier] = {
            sys_name: _summarize_rows(sub, key) for sys_name, key in systems.items()
        }
    return {
        "fixture_count": len(rows),
        "label_matches": sum(1 for r in rows if r["label_match"]),
        "by_tier": by_tier,
    }


def _fmt_ratio(num: int, den: int) -> str:
    return f"{num}/{den}"


def _render_markdown(payload: dict[str, Any], *, title: str) -> str:
    lines: list[str] = [
        f"# {title}",
        "",
        f"- **Config Version:** `{payload['config_version']}`",
        f"- **Verifier Version:** `{payload['verifier_version']}`",
        f"- **Commit:** `{payload['commit']}`",
        f"- **Generated (UTC):** `{payload['generated_at']}`",
        f"- **Splits Included:** `{', '.join(payload['splits'].keys())}`",
        "",
        "> Synthetic and scripted damage tests measure detection capability on declared masks, not real-world failure frequency. Exact equality covers the declared core only; `m_omits_strap` is an intentional claim-limit test (designed gap).",
        "",
    ]

    for split_name, split_data in payload["splits"].items():
        summary = split_data["summary"]
        lines.extend(
            [
                f"## Split: `{split_name}` ({summary['fixture_count']} fixtures; exact label match: {summary['label_matches']}/{summary['fixture_count']})",
                "",
            ]
        )
        for tier in ("all", "core", "edge"):
            tier_label = {"all": "All tiers", "core": "Core tier", "edge": "Edge tier"}[tier]
            lines.extend(
                [
                    f"### {tier_label}",
                    "| System | Harmful → Reject | Harmful → Review | Harmful → Pass (missed) | Valid → Pass | Valid → Review (FA) | Valid → Reject (FA) |",
                    "| --- | --- | --- | --- | --- | --- | --- |",
                ]
            )
            for sys_name, display in (
                ("editproof", "**EditProof (full)**"),
                ("recomputation_only", "Baseline: Recomputation-only"),
                ("naive_pixel_diff", "Baseline: Naive pixel diff"),
            ):
                s = summary["by_tier"][tier][sys_name]
                missed_note = _fmt_ratio(s["harmful_pass_missed"], s["harmful_total"])
                if s["harmful_designed_gap_missed"] > 0:
                    missed_note += f" ({s['harmful_designed_gap_missed']} designed gap)"
                lines.append(
                    f"| {display} | {_fmt_ratio(s['harmful_reject'], s['harmful_total'])} "
                    f"| {_fmt_ratio(s['harmful_review'], s['harmful_total'])} "
                    f"| {missed_note} "
                    f"| {_fmt_ratio(s['valid_pass'], s['valid_total'])} "
                    f"| {_fmt_ratio(s['valid_review_false_alarm'], s['valid_total'])} "
                    f"| {_fmt_ratio(s['valid_reject_false_alarm'], s['valid_total'])} |"
                )
            lines.append("")

    return "\n".join(lines) + "\n"


def run_splits(split_names: list[str], *, labels_path: Path = LABELS_PATH) -> dict[str, Any]:
    labels_doc = json.loads(labels_path.read_text(encoding="utf-8"))
    splits_out: dict[str, Any] = {}

    for split in split_names:
        if split not in labels_doc:
            continue
        split_dir = EVAL_DIR / "fixtures" / split
        if not split_dir.is_dir():
            continue
        rows = [
            _evaluate_fixture(split, fid, label)
            for fid, label in sorted(labels_doc[split].items())
        ]
        splits_out[split] = {
            "summary": _summarize_split(rows),
            "fixtures": rows,
        }

    return {
        "config_version": CONFIG_VERSION,
        "verifier_version": f"{PACKAGE_VERSION}+{CONFIG_VERSION}",
        "commit": _git_commit_short(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "splits": splits_out,
    }


def main() -> None:
    import sys

    parser = argparse.ArgumentParser(description="Run EditProof challenge-set evaluation.")
    parser.add_argument(
        "--include-real-local",
        action="store_true",
        help="Also evaluate local-only eval/fixtures/real/ using eval/labels/real_local_expected.json into gitignored real_local_results.{md,json}.",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Committed splits ONLY (never write real-local fixtures into results.md / results.json)
    public_payload = run_splits(["synthetic", "licensed"], labels_path=LABELS_PATH)
    (RESULTS_DIR / "results.json").write_text(
        json.dumps(public_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / "results.md").write_text(
        _render_markdown(public_payload, title="EditProof Challenge-Set Results (Public Splits)"),
        encoding="utf-8",
    )
    print(f"Wrote {RESULTS_DIR / 'results.md'} and {RESULTS_DIR / 'results.json'}")

    if args.include_real_local:
        if not REAL_LOCAL_LABELS_PATH.is_file():
            print(
                f"ERROR: --include-real-local requested, but label file is missing: {REAL_LOCAL_LABELS_PATH}",
                file=sys.stderr,
            )
            raise SystemExit(1)
        real_fixtures_dir = EVAL_DIR / "fixtures" / "real"
        if not real_fixtures_dir.is_dir():
            print(
                f"ERROR: --include-real-local requested, but fixtures directory is missing: {real_fixtures_dir}",
                file=sys.stderr,
            )
            raise SystemExit(1)

        real_payload = run_splits(["real"], labels_path=REAL_LOCAL_LABELS_PATH)
        if "real" not in real_payload["splits"]:
            print(
                f"ERROR: No 'real' split entries found in {REAL_LOCAL_LABELS_PATH}.",
                file=sys.stderr,
            )
            raise SystemExit(1)
        (RESULTS_DIR / "real_local_results.json").write_text(
            json.dumps(real_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (RESULTS_DIR / "real_local_results.md").write_text(
            _render_markdown(real_payload, title="EditProof Challenge-Set Results (Local-Only Real Photos)"),
            encoding="utf-8",
        )
        print(
            f"Wrote gitignored {RESULTS_DIR / 'real_local_results.md'} and {RESULTS_DIR / 'real_local_results.json'}"
        )


if __name__ == "__main__":
    main()
