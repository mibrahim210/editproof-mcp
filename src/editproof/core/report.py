"""JSON and Markdown verification report generator.

Must not include secrets or full image payloads.
Records all hashes, conversions, realised morphology widths, parameters,
per-zone findings, attempt history, approval binding, and claim limits.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict

from editproof.config import PACKAGE_VERSION
from editproof.core.canonical import sha256_bytes
from editproof.store import DEFAULT_WORKSPACE_ID, Store

REPORT_SCHEMA_VERSION = "1.0"
NON_CERTIFICATION_DISCLAIMER = (
    "No claim of legal certification or authenticity follows from hashes. "
    "Exact equality covers the declared core only; the edge band is recomputed "
    "and checked, not proven."
)


class ReportData(BaseModel):
    """Structured audit report payload."""

    model_config = ConfigDict(frozen=True)

    report_schema_version: str
    verifier_version: str
    generated_at: str
    workspace_id: str
    config_version: str
    approval: dict[str, Any]
    image: dict[str, Any]
    mask: dict[str, Any]
    zones: dict[str, Any]
    candidate: dict[str, Any]
    verification: dict[str, Any]
    attempt_history: list[dict[str, Any]]
    disclaimer: str


def build_report_data(
    store: Store,
    *,
    approval_id: str,
    workspace_id: str = DEFAULT_WORKSPACE_ID,
) -> ReportData:
    """Assemble a complete verification report from stored records."""
    appr = store.get_approval(approval_id, workspace_id=workspace_id)
    ver = store.get_verification(appr["verification_id"], workspace_id=workspace_id)
    cand = store.get_candidate(ver["candidate_id"], workspace_id=workspace_id)
    zon = store.get_zones(ver["zones_id"], workspace_id=workspace_id)
    msk = store.get_mask(zon["mask_id"], workspace_id=workspace_id)
    img = store.get_image(ver["image_id"], workspace_id=workspace_id)
    history = store.list_verifications_for_image(ver["image_id"], workspace_id=workspace_id)

    attempt_history = [
        {
            "verification_id": h["id"],
            "candidate_id": h["candidate_id"],
            "attempt": h["attempt"],
            "verdict": h["verdict"],
            "verified_output_sha256": h["verified_output_sha256"],
            "config_version": h["config_version"],
            "backend": h["backend"],
            "fallback_used": h["fallback_used"],
            "created_at": h["created_at"],
        }
        for h in history
    ]

    return ReportData(
        report_schema_version=REPORT_SCHEMA_VERSION,
        verifier_version=f"{PACKAGE_VERSION}+{ver['config_version']}",
        generated_at=datetime.now(timezone.utc).isoformat(),
        workspace_id=workspace_id,
        config_version=ver["config_version"],
        approval={
            "approval_id": appr["id"],
            "verification_id": appr["verification_id"],
            "reviewer": appr["reviewer"],
            "output_sha256": appr["output_sha256"],
            "approved_at": appr["approved_at"],
        },
        image={
            "image_id": img["id"],
            "role": img["role"],
            "width": img["w"],
            "height": img["h"],
            "upload_sha256": img["upload_sha256"],
            "canonical_sha256": img["canonical_sha256"],
            "conversions": img["conversions"],
        },
        mask={
            "mask_id": msk["id"],
            "source": msk["source"],
            "model": msk["model"],
            "weights_sha256": msk["weights_sha256"],
            "mask_sha256": msk["mask_sha256"],
            "uncertain_fraction": msk["uncertain_fraction"],
            "scale": msk["scale"],
        },
        zones={
            "zones_id": zon["id"],
            "config_version": zon["config_version"],
            "r_core_px": zon["r_core"],
            "r_band_px": zon["r_band"],
            "areas": zon["areas"],
            "hashes": zon["hashes"],
            "thin_regions": zon["thin_regions"],
        },
        candidate={
            "candidate_id": cand["id"],
            "attempt": cand["attempt"],
            "placement": cand["placement"],
            "background_rgb": cand["background_rgb"],
            "alpha_sha256": cand["alpha_sha256"],
            "output_sha256": ver["verified_output_sha256"],
            "file_sha256": cand["file_sha256"],
        },
        verification={
            "verification_id": ver["id"],
            "attempt": ver["attempt"],
            "verdict": ver["verdict"],
            "verified_output_sha256": ver["verified_output_sha256"],
            "backend": ver["backend"],
            "sandbox_run_id": ver["sandbox_run_id"],
            "egress_mode": ver.get("egress_mode", "not_applicable"),
            "fallback_used": ver["fallback_used"],
            "checks": ver["checks"],
            "created_at": ver["created_at"],
        },
        attempt_history=attempt_history,
        disclaimer=NON_CERTIFICATION_DISCLAIMER,
    )


def render_report_json(report: ReportData) -> tuple[bytes, str]:
    """Render ReportData to deterministic UTF-8 JSON bytes and its SHA-256."""
    raw = (json.dumps(report.model_dump(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    return raw, sha256_bytes(raw)


def render_report_markdown(report: ReportData) -> tuple[bytes, str]:
    """Render ReportData to human-readable Markdown bytes and its SHA-256."""
    lines: list[str] = [
        "# EditProof Verification Report",
        "",
        f"- **Approval ID:** `{report.approval['approval_id']}`",
        f"- **Verdict:** **{report.verification['verdict']}**",
        f"- **Approved Output SHA-256:** `{report.approval['output_sha256']}`",
        f"- **Reviewer:** `{report.approval['reviewer']}` at `{report.approval['approved_at']}`",
        f"- **Config Version:** `{report.config_version}`",
        f"- **Verifier Version:** `{report.verifier_version}`",
        f"- **Backend:** `{report.verification['backend']}` (egress: `{report.verification['egress_mode']}`, fallback: `{report.verification['fallback_used']}`)",
        "",
        "## Source Image",
        f"- **Image ID:** `{report.image['image_id']}` (`{report.image['width']}x{report.image['height']}`, role `{report.image['role']}`)",
        f"- **Upload SHA-256:** `{report.image['upload_sha256']}`",
        f"- **Canonical SHA-256:** `{report.image['canonical_sha256']}`",
        f"- **Conversions:** `{', '.join(report.image['conversions'])}`",
        "",
        "## Mask & Zones",
        f"- **Mask ID:** `{report.mask['mask_id']}` (source `{report.mask['source']}`, model `{report.mask['model']}`)",
        f"- **Mask SHA-256:** `{report.mask['mask_sha256']}`",
        f"- **Weights SHA-256:** `{report.mask['weights_sha256']}`",
        f"- **Zones ID:** `{report.zones['zones_id']}` (`r_core_px={report.zones['r_core_px']}`, `r_band_px={report.zones['r_band_px']}`)",
        f"- **Zone Hashes:** core=`{report.zones['hashes'].get('core')}`, band=`{report.zones['hashes'].get('band')}`, background=`{report.zones['hashes'].get('background')}`",
        f"- **Thin Regions:** `{len(report.zones['thin_regions'])}`",
        "",
        "## Candidate & Parameters",
        f"- **Candidate ID:** `{report.candidate['candidate_id']}` (attempt `{report.candidate['attempt']}`)",
        f"- **Placement:** `{json.dumps(report.candidate['placement'])}`",
        f"- **Background RGB:** `{report.candidate['background_rgb']}`",
        f"- **Alpha SHA-256:** `{report.candidate['alpha_sha256']}`",
        "",
        "## Per-Check Findings",
        "| Check | Zone | Result | Method | Limitation |",
        "| --- | --- | --- | --- | --- |",
    ]
    for chk in report.verification["checks"]:
        lines.append(
            f"| `{chk['check']}` | `{chk['zone']}` | **{chk['result']}** | {chk['method']} | {chk['limitation']} |"
        )

    lines.extend(
        [
            "",
            "## Attempt History",
            "| Attempt | Verification ID | Verdict | Output SHA-256 |",
            "| --- | --- | --- | --- |",
        ]
    )
    for att in report.attempt_history:
        lines.append(
            f"| {att['attempt']} | `{att['verification_id']}` | **{att['verdict']}** | `{att['verified_output_sha256']}` |"
        )

    lines.extend(["", "## Disclaimer", report.disclaimer, ""])
    raw = "\n".join(lines).encode("utf-8")
    return raw, sha256_bytes(raw)
