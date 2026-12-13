"""Application service orchestrating EditProof core modules, segmentation, and SQLite store.

Keeps `server.py` thin (MCP tool schemas + Starlette HTTP routes only, no integrity logic).
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict

from editproof import config
from editproof.core.canonical import canonicalize_image, encode_rgb_png, sha256_bytes
from editproof.core.compose import compose_candidate as core_compose_candidate
from editproof.core.placement import Placement, normalize_placement
from editproof.core.policy import evaluate_mask_and_zones, evaluate_segmentation_flags
from editproof.core.report import build_report_data, render_report_json, render_report_markdown
from editproof.core.types import EditProofError, Finding, Verdict
from editproof.core.verify import compute_uncertain_fraction
from editproof.core.zones import ZoneMap, compute_zones
from editproof.io_utils import ImageSource, load_bytes_from_source
from editproof.models.segment import segment_image
from editproof.sandbox.backend import VerifyBackend, VerifyInputs, get_verify_backend
from editproof.store import DEFAULT_WORKSPACE_ID, Store, new_id


# ---------------------------------------------------------------------------
# Pydantic v2 Tool Input / Output Models
# ---------------------------------------------------------------------------


class RegisterImageResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    image_id: str
    upload_sha256: str
    canonical_sha256: str
    width: int
    height: int
    conversions: list[str]
    artifact_url: str


class SegmentProductResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    mask_id: str
    mask_sha256: str
    model: str
    weights_sha256: str
    uncertain_fraction: float
    flags: list[str]
    artifact_url: str


class DeclareZonesResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    zones_id: str
    config_version: str
    r_core_px: int
    r_band_px: int
    area: dict[str, int]
    hashes: dict[str, str]
    thin_regions: list[dict[str, Any]]
    findings: list[Finding]
    overlay_artifact_url: str


class ComposeCandidateResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    candidate_id: str
    alpha_id: str
    alpha_sha256: str
    output_sha256: str
    artifact_url: str
    params: dict[str, Any]


class ExternalCandidateInput(BaseModel):
    model_config = ConfigDict(frozen=True)

    png: ImageSource
    alpha_png: ImageSource | None = None
    placement: Placement
    background_rgb: tuple[int, int, int]


class VerifyCandidateResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    verification_id: str
    verdict: Verdict
    attempt: int
    checks: list[Finding]
    diff_artifact_url: str
    verified_output_sha256: str | None
    config_version: str


class ApproveResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    approval_id: str
    output_sha256: str
    approved_at: str


class ExportReportResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    report_url: str
    report_sha256: str


class VerifyArtifactResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    result: Literal["Match", "STALE_ARTIFACT"]
    approved_output_sha256: str
    presented_canonical_sha256: str | None


# ---------------------------------------------------------------------------
# Helper visualisations & decoding
# ---------------------------------------------------------------------------


def _encode_gray_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), mode="L").save(buf, format="PNG")
    return buf.getvalue()


def _decode_gray_png(raw: bytes, expected_w: int, expected_h: int) -> np.ndarray:
    try:
        img = Image.open(io.BytesIO(raw))
        if img.size != (expected_w, expected_h):
            raise EditProofError(
                "INVALID_INPUT",
                f"Mask size {img.size} does not match image size {(expected_w, expected_h)}.",
            )
        img.load()
        if img.mode == "1":
            return np.where(np.asarray(img, dtype=np.bool_), np.uint8(255), np.uint8(0))
        if img.mode != "L":
            img = img.convert("L")
        return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))
    except EditProofError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise EditProofError("INVALID_INPUT", f"Unable to decode mask PNG: {exc}") from exc


def _render_zone_overlay_png(rgb: np.ndarray, zones: ZoneMap) -> bytes:
    """Create a human-readable RGB zone overlay (Core=green, Band=amber, Thin=magenta, Bg=slate)."""
    base = rgb.astype(np.float32)
    out = base.copy()

    # Background: cool dim tint
    bg_color = np.array([30.0, 41.0, 59.0], dtype=np.float32)
    out[zones.background] = 0.45 * base[zones.background] + 0.55 * bg_color

    # Core C: subtle emerald green
    core_color = np.array([16.0, 185.0, 129.0], dtype=np.float32)
    out[zones.C] = 0.72 * base[zones.C] + 0.28 * core_color

    # Band D \ C: amber
    band_color = np.array([245.0, 158.0, 11.0], dtype=np.float32)
    out[zones.band] = 0.55 * base[zones.band] + 0.45 * band_color

    # Thin regions T_i: magenta highlight
    thin_mask = zones.thin_label_map > 0
    if np.any(thin_mask):
        thin_color = np.array([236.0, 72.0, 153.0], dtype=np.float32)
        out[thin_mask] = 0.35 * base[thin_mask] + 0.65 * thin_color

    return encode_rgb_png(np.clip(np.rint(out), 0, 255).astype(np.uint8))


def _render_diff_visual_png(diff_rgb: np.ndarray) -> bytes:
    """Render an aligned difference visualisation where any non-zero change is clearly visible."""
    changed = np.any(diff_rgb != 0, axis=2)
    vis = np.clip(diff_rgb.astype(np.uint16) * 6, 0, 255).astype(np.uint8)
    # Ensure even a +/-1 difference is clearly visible in red
    if np.any(changed):
        vis[changed, 0] = np.maximum(vis[changed, 0], np.uint8(180))
    return encode_rgb_png(vis)


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class EditProofService:
    """Stateless-HTTP-safe application service backed by SQLite + filesystem Store."""

    def __init__(
        self,
        store: Store | None = None,
        verify_backend: VerifyBackend | None = None,
    ) -> None:
        if store is None:
            data_root = Path(os.environ.get("DATA_ROOT", "./data"))
            sqlite_env = os.environ.get("SQLITE_PATH")
            sqlite_path = Path(sqlite_env) if sqlite_env else None
            store = Store(data_root=data_root, sqlite_path=sqlite_path)
        self.store = store
        self._verify_backend = verify_backend

    def _load_canonical_rgb(self, image_id: str, workspace_id: str) -> tuple[dict[str, Any], np.ndarray]:
        img_rec = self.store.get_image(image_id, workspace_id=workspace_id)
        png_bytes = self.store.read_artifact(img_rec["artifact_id"], ext="png")
        canon = canonicalize_image(png_bytes, require_png=True)
        return img_rec, canon.rgb

    def _load_mask_array(
        self, mask_id: str, expected_w: int, expected_h: int, workspace_id: str
    ) -> tuple[dict[str, Any], np.ndarray]:
        msk_rec = self.store.get_mask(mask_id, workspace_id=workspace_id)
        mask_bytes = self.store.read_artifact(msk_rec["artifact_id"], ext="png")
        arr = _decode_gray_png(mask_bytes, expected_w, expected_h)
        return msk_rec, arr

    def register_image(
        self,
        *,
        source: ImageSource,
        role: Literal["main", "detail", "scale", "infographic"] = "main",
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> RegisterImageResponse:
        raw_bytes = load_bytes_from_source(source)
        canon = canonicalize_image(raw_bytes)
        rec = self.store.save_image(
            workspace_id=workspace_id,
            role=role,
            upload_sha256=canon.upload_sha256,
            canonical_sha256=canon.canonical_sha256,
            width=canon.width,
            height=canon.height,
            conversions=canon.conversions,
            canonical_png_bytes=canon.png_bytes,
        )
        return RegisterImageResponse(
            image_id=rec["id"],
            upload_sha256=rec["upload_sha256"],
            canonical_sha256=rec["canonical_sha256"],
            width=rec["w"],
            height=rec["h"],
            conversions=rec["conversions"],
            artifact_url=f"/artifacts/{rec['artifact_id']}.png",
        )

    def segment_product(
        self,
        *,
        image_id: str,
        model: str = config.SEGMENT_MODEL,
        mask_base64: str | None = None,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> SegmentProductResponse:
        img_rec, rgb = self._load_canonical_rgb(image_id, workspace_id)
        w, h = int(img_rec["w"]), int(img_rec["h"])

        if mask_base64 is not None:
            raw_b64 = mask_base64.strip()
            if raw_b64.startswith("data:") and ";base64," in raw_b64:
                raw_b64 = raw_b64.split(";base64,", 1)[1]
            try:
                mask_raw = base64.b64decode(raw_b64, validate=True)
            except Exception as exc:
                raise EditProofError("INVALID_INPUT", f"Invalid mask_base64 payload: {exc}") from exc
            soft_mask = _decode_gray_png(mask_raw, w, h)
            source_kind = "agent"
            model_name = "agent-supplied"
            weights_sha = "none"
            scale_info: dict[str, Any] = {"source_width": w, "source_height": h, "scale_x": 1.0, "scale_y": 1.0}
        else:
            seg = segment_image(rgb, model=model)
            soft_mask = seg.soft_mask
            source_kind = "model"
            model_name = seg.model
            weights_sha = seg.weights_sha256
            scale_info = seg.scale

        zones_preview = compute_zones(soft_mask)
        unc_px, unc_frac = compute_uncertain_fraction(soft_mask, zones_preview.D)
        flags = evaluate_segmentation_flags(
            d_pixels=zones_preview.area_D,
            uncertain_pixels=unc_px,
            uncertain_fraction=unc_frac,
        )

        mask_png = _encode_gray_png(soft_mask)
        mask_sha = sha256_bytes(mask_png)
        rec = self.store.save_mask(
            workspace_id=workspace_id,
            image_id=image_id,
            source=source_kind,
            model=model_name,
            weights_sha256=weights_sha,
            mask_sha256=mask_sha,
            uncertain_fraction=round(unc_frac, 6),
            scale=scale_info,
            mask_png_bytes=mask_png,
        )
        return SegmentProductResponse(
            mask_id=rec["id"],
            mask_sha256=rec["mask_sha256"],
            model=rec["model"],
            weights_sha256=rec["weights_sha256"],
            uncertain_fraction=round(unc_frac, 6),
            flags=flags,
            artifact_url=f"/artifacts/{rec['artifact_id']}.png",
        )

    def declare_zones(
        self,
        *,
        image_id: str,
        mask_id: str,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> DeclareZonesResponse:
        img_rec, rgb = self._load_canonical_rgb(image_id, workspace_id)
        msk_rec, soft_mask = self._load_mask_array(mask_id, int(img_rec["w"]), int(img_rec["h"]), workspace_id)
        if msk_rec["image_id"] != image_id:
            raise EditProofError("INVALID_INPUT", f"Mask {mask_id!r} does not belong to image {image_id!r}.")

        zones = compute_zones(soft_mask)
        findings = evaluate_mask_and_zones(zones)
        areas = {"M": zones.area_M, "C": zones.area_C, "band": zones.area_band}
        hashes = {"core": zones.hash_core, "band": zones.hash_band, "background": zones.hash_background}
        thin_dicts = [r.model_dump() for r in zones.thin_regions]

        rec = self.store.save_zones(
            workspace_id=workspace_id,
            image_id=image_id,
            mask_id=mask_id,
            config_version=zones.config_version,
            r_core=zones.r_core_px,
            r_band=zones.r_band_px,
            areas=areas,
            hashes=hashes,
            thin_regions=thin_dicts,
            findings=findings,
        )

        overlay_id = f"{rec['id']}_overlay"
        self.store.write_artifact(overlay_id, _render_zone_overlay_png(rgb, zones), ext="png")

        return DeclareZonesResponse(
            zones_id=rec["id"],
            config_version=rec["config_version"],
            r_core_px=rec["r_core"],
            r_band_px=rec["r_band"],
            area=areas,
            hashes=hashes,
            thin_regions=thin_dicts,
            findings=findings,
            overlay_artifact_url=f"/artifacts/{overlay_id}.png",
        )

    def compose_candidate(
        self,
        *,
        image_id: str,
        zones_id: str,
        background_rgb: tuple[int, int, int],
        translate: tuple[int, int] = (0, 0),
        crop: tuple[int, int, int, int] | None = None,
        pad: tuple[int, int, int, int] | None = None,
        alpha_mode: Literal["binary", "soft_from_model"] = "binary",
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> ComposeCandidateResponse:
        img_rec, rgb = self._load_canonical_rgb(image_id, workspace_id)
        zon_rec = self.store.get_zones(zones_id, workspace_id=workspace_id)
        if zon_rec["image_id"] != image_id:
            raise EditProofError("INVALID_INPUT", f"Zones {zones_id!r} do not belong to image {image_id!r}.")

        _, soft_mask = self._load_mask_array(zon_rec["mask_id"], int(img_rec["w"]), int(img_rec["h"]), workspace_id)
        zones = compute_zones(soft_mask)
        placement = normalize_placement(
            int(img_rec["w"]),
            int(img_rec["h"]),
            translate=translate,
            crop=crop,
            pad=pad,
        )
        composed = core_compose_candidate(
            rgb,
            zones,
            placement,
            background_rgb,
            soft_mask=soft_mask,
            alpha_mode=alpha_mode,
        )
        alpha_png = _encode_gray_png(composed.alpha)
        rec = self.store.save_candidate(
            workspace_id=workspace_id,
            image_id=image_id,
            zones_id=zones_id,
            placement=placement.model_dump(),
            background_rgb=composed.background_rgb,
            candidate_png_bytes=composed.png_bytes,
            output_sha256=composed.output_sha256,
            file_sha256=composed.file_sha256,
            alpha_png_bytes=alpha_png,
            alpha_sha256=composed.alpha_sha256,
        )
        return ComposeCandidateResponse(
            candidate_id=rec["id"],
            alpha_id=rec["alpha_id"],
            alpha_sha256=composed.alpha_sha256,
            output_sha256=composed.output_sha256,
            artifact_url=f"/artifacts/{rec['artifact_id']}.png",
            params={
                "placement": placement.model_dump(),
                "background_rgb": list(composed.background_rgb),
                "alpha_mode": alpha_mode,
            },
        )

    def verify_candidate(
        self,
        *,
        image_id: str,
        zones_id: str,
        candidate_id: str | None = None,
        external: ExternalCandidateInput | None = None,
        unsupported_material: bool = False,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> VerifyCandidateResponse:
        if (candidate_id is None) == (external is None):
            raise EditProofError(
                "INVALID_INPUT",
                "verify_candidate requires exactly one of 'candidate_id' or 'external'.",
            )

        img_rec, rgb = self._load_canonical_rgb(image_id, workspace_id)
        zon_rec = self.store.get_zones(zones_id, workspace_id=workspace_id)
        if zon_rec["image_id"] != image_id:
            raise EditProofError("INVALID_INPUT", f"Zones {zones_id!r} do not belong to image {image_id!r}.")

        msk_rec, soft_mask = self._load_mask_array(
            zon_rec["mask_id"], int(img_rec["w"]), int(img_rec["h"]), workspace_id
        )
        zones = compute_zones(soft_mask)

        alpha_png_bytes: bytes | None = None
        if candidate_id is not None:
            cand_rec = self.store.get_candidate(candidate_id, workspace_id=workspace_id)
            if cand_rec["image_id"] != image_id or cand_rec["zones_id"] != zones_id:
                raise EditProofError(
                    "INVALID_INPUT",
                    f"Candidate {candidate_id!r} does not match image {image_id!r} / zones {zones_id!r}.",
                )
            cand_png_bytes = self.store.read_artifact(cand_rec["artifact_id"], ext="png")
            if cand_rec["alpha_id"]:
                alpha_png_bytes = self.store.read_artifact(cand_rec["alpha_id"], ext="png")
            placement = Placement(**cand_rec["placement"])
            bg_rgb = tuple(int(c) for c in cand_rec["background_rgb"])
            target_cand_id = cand_rec["id"]
        else:
            assert external is not None
            cand_png_bytes = load_bytes_from_source(external.png)
            if external.alpha_png is not None:
                alpha_png_bytes = load_bytes_from_source(external.alpha_png)
            placement = external.placement
            bg_rgb = external.background_rgb
            cand_rec = self.store.save_candidate(
                workspace_id=workspace_id,
                image_id=image_id,
                zones_id=zones_id,
                placement=placement.model_dump(),
                background_rgb=bg_rgb,
                candidate_png_bytes=cand_png_bytes,
                output_sha256=None,
                file_sha256=sha256_bytes(cand_png_bytes),
                alpha_png_bytes=alpha_png_bytes,
                alpha_sha256=sha256_bytes(alpha_png_bytes) if alpha_png_bytes else None,
            )
            target_cand_id = cand_rec["id"]

        # A.7 applies to model masks and any agent mask containing soft values;
        # strictly binary agent masks (values in {0, 255} only) report NotApplicable with an explicit reason.
        is_strictly_binary_agent = (
            msk_rec["source"] == "agent"
            and bool(np.all((soft_mask == 0) | (soft_mask == 255)))
        )
        backend = self._verify_backend or get_verify_backend()
        backend_res = backend.verify(
            VerifyInputs(
                source_rgb=rgb,
                zones=zones,
                mask_array=soft_mask,
                candidate_png_bytes=cand_png_bytes,
                placement=placement,
                background_rgb=bg_rgb,  # type: ignore[arg-type]
                alpha_png_bytes=alpha_png_bytes,
                use_soft_mask=not is_strictly_binary_agent,
                uncertainty_na_reason=(
                    "binary agent mask: boundary uncertainty not measured"
                    if is_strictly_binary_agent
                    else ""
                ),
                unsupported_material=unsupported_material,
            )
        )
        ver_res = backend_res.result

        diff_png = _render_diff_visual_png(ver_res.diff_rgb) if ver_res.diff_rgb is not None else None
        ver_rec = self.store.record_verification(
            workspace_id=workspace_id,
            candidate_id=target_cand_id,
            image_id=image_id,
            zones_id=zones_id,
            verdict=ver_res.verdict,
            checks=ver_res.checks,
            config_version=ver_res.config_version,
            verified_output_sha256=ver_res.verified_output_sha256,
            diff_png_bytes=diff_png,
            backend=backend_res.backend,
            sandbox_run_id=backend_res.sandbox_run_id,
            egress_mode=backend_res.egress_mode,
            fallback_used=backend_res.fallback_used,
        )

        diff_url = f"/artifacts/{ver_rec['diff_artifact_id']}.png" if ver_rec["diff_artifact_id"] else ""
        return VerifyCandidateResponse(
            verification_id=ver_rec["id"],
            verdict=ver_rec["verdict"],
            attempt=ver_rec["attempt"],
            checks=[Finding(**c) for c in ver_rec["checks"]],
            diff_artifact_url=diff_url,
            verified_output_sha256=ver_rec["verified_output_sha256"],
            config_version=ver_rec["config_version"],
        )

    def approve(
        self,
        *,
        verification_id: str,
        reviewer: str,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> ApproveResponse:
        appr = self.store.create_approval(
            workspace_id=workspace_id,
            verification_id=verification_id,
            reviewer=reviewer,
        )
        return ApproveResponse(
            approval_id=appr.approval_id,
            output_sha256=appr.output_sha256,
            approved_at=appr.approved_at,
        )

    def export_report(
        self,
        *,
        approval_id: str,
        format: Literal["json", "md"] = "json",
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> ExportReportResponse:
        if format not in ("json", "md"):
            raise EditProofError("INVALID_INPUT", f"Unsupported report format: {format!r}.")
        report_data = build_report_data(
            self.store, approval_id=approval_id, workspace_id=workspace_id
        )
        if format == "json":
            raw, sha = render_report_json(report_data)
        else:
            raw, sha = render_report_markdown(report_data)

        report_id = new_id("rep")
        self.store.write_artifact(report_id, raw, ext=format)
        return ExportReportResponse(
            report_url=f"/reports/{report_id}.{format}",
            report_sha256=sha,
        )

    def verify_artifact(
        self,
        *,
        approval_id: str,
        png: ImageSource,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> VerifyArtifactResponse:
        raw = load_bytes_from_source(png)
        res = self.store.verify_approved_artifact(
            workspace_id=workspace_id,
            approval_id=approval_id,
            presented_png_bytes=raw,
        )
        return VerifyArtifactResponse(
            result=res.result,
            approved_output_sha256=res.approved_output_sha256,
            presented_canonical_sha256=res.presented_canonical_sha256,
        )

    # ------------------------------------------------------------------
    # Read-only workspace listing helpers for web view `/api/*`
    # ------------------------------------------------------------------

    def list_workspace_verifications(self, workspace_id: str = DEFAULT_WORKSPACE_ID) -> list[dict[str, Any]]:
        with self.store._connect() as conn:
            rows = conn.execute(
                """
                SELECT v.id AS verification_id, v.image_id, v.zones_id, v.candidate_id,
                       v.attempt, v.verdict, v.verified_output_sha256, v.diff_artifact_id,
                       v.config_version, v.backend, v.created_at,
                       a.id AS approval_id, a.reviewer, a.approved_at
                FROM verification v
                LEFT JOIN approval a ON a.verification_id = v.id AND a.workspace_id = v.workspace_id
                WHERE v.workspace_id = ?
                ORDER BY v.created_at DESC
                """,
                (workspace_id,),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            d["image_url"] = f"/artifacts/{d['image_id']}.png"
            d["candidate_url"] = f"/artifacts/{d['candidate_id']}.png"
            d["overlay_url"] = f"/artifacts/{d['zones_id']}_overlay.png"
            d["diff_url"] = f"/artifacts/{d['diff_artifact_id']}.png" if d["diff_artifact_id"] else ""
            out.append(d)
        return out

    def get_verification_detail(
        self, verification_id: str, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> dict[str, Any]:
        ver = self.store.get_verification(verification_id, workspace_id=workspace_id)
        img = self.store.get_image(ver["image_id"], workspace_id=workspace_id)
        zon = self.store.get_zones(ver["zones_id"], workspace_id=workspace_id)
        cand = self.store.get_candidate(ver["candidate_id"], workspace_id=workspace_id)
        with self.store._connect() as conn:
            appr_row = conn.execute(
                "SELECT * FROM approval WHERE verification_id = ? AND workspace_id = ? LIMIT 1",
                (verification_id, workspace_id),
            ).fetchone()
        approval = dict(appr_row) if appr_row is not None else None
        return {
            "verification": ver,
            "image": img,
            "zones": zon,
            "candidate": cand,
            "approval": approval,
            "urls": {
                "original": f"/artifacts/{img['artifact_id']}.png",
                "candidate": f"/artifacts/{cand['artifact_id']}.png",
                "overlay": f"/artifacts/{zon['id']}_overlay.png",
                "diff": f"/artifacts/{ver['diff_artifact_id']}.png" if ver["diff_artifact_id"] else "",
            },
        }
