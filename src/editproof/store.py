"""SQLite state store and atomic filesystem artifact store.

- WAL mode + busy timeout
- Every row scoped by `workspace_id` (default `"default"`)
- Unguessable 128-bit IDs for all entities and artifacts
- Attempt budget (`attempt IN (1, 2)` and `UNIQUE(image_id, attempt)`) enforced at the DB level
- Approval refused unless verdict == 'Pass' and the candidate PNG on disk still matches its hash
- Never holds a DB transaction open during image processing
"""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from editproof.config import MAX_IMAGES_PER_SESSION, RETENTION_HOURS
from editproof.core.types import EditProofError, Finding
from editproof.core.verify import ArtifactVerificationResult, verify_artifact

DEFAULT_WORKSPACE_ID = "default"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS workspace (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS image (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspace(id),
    role TEXT NOT NULL,
    upload_sha256 TEXT NOT NULL,
    canonical_sha256 TEXT NOT NULL,
    w INTEGER NOT NULL,
    h INTEGER NOT NULL,
    conversions_json TEXT NOT NULL,
    artifact_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_image_ws ON image(workspace_id);

CREATE TABLE IF NOT EXISTS mask (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspace(id),
    image_id TEXT NOT NULL REFERENCES image(id),
    source TEXT NOT NULL CHECK(source IN ('model', 'agent')),
    model TEXT NOT NULL,
    weights_sha256 TEXT NOT NULL,
    mask_sha256 TEXT NOT NULL,
    uncertain_fraction REAL,
    scale_json TEXT NOT NULL,
    artifact_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mask_ws_img ON mask(workspace_id, image_id);

CREATE TABLE IF NOT EXISTS zones (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspace(id),
    image_id TEXT NOT NULL REFERENCES image(id),
    mask_id TEXT NOT NULL REFERENCES mask(id),
    config_version TEXT NOT NULL,
    r_core INTEGER NOT NULL,
    r_band INTEGER NOT NULL,
    areas_json TEXT NOT NULL,
    hashes_json TEXT NOT NULL,
    thin_regions_json TEXT NOT NULL,
    findings_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_zones_ws_img ON zones(workspace_id, image_id);

CREATE TABLE IF NOT EXISTS candidate (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspace(id),
    image_id TEXT NOT NULL REFERENCES image(id),
    zones_id TEXT NOT NULL REFERENCES zones(id),
    attempt INTEGER CHECK(attempt IS NULL OR attempt IN (1, 2)),
    placement_json TEXT NOT NULL,
    background_rgb TEXT NOT NULL,
    alpha_id TEXT,
    alpha_sha256 TEXT,
    output_sha256 TEXT,
    file_sha256 TEXT NOT NULL,
    artifact_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(image_id, attempt)
);
CREATE INDEX IF NOT EXISTS idx_candidate_ws_img ON candidate(workspace_id, image_id);

CREATE TABLE IF NOT EXISTS verification (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspace(id),
    candidate_id TEXT NOT NULL REFERENCES candidate(id),
    image_id TEXT NOT NULL REFERENCES image(id),
    zones_id TEXT NOT NULL REFERENCES zones(id),
    attempt INTEGER NOT NULL CHECK(attempt IN (1, 2)),
    verdict TEXT NOT NULL CHECK(verdict IN ('Pass', 'Review', 'Reject')),
    checks_json TEXT NOT NULL,
    config_version TEXT NOT NULL,
    verified_output_sha256 TEXT,
    diff_artifact_id TEXT,
    backend TEXT NOT NULL DEFAULT 'local',
    sandbox_run_id TEXT,
    egress_mode TEXT NOT NULL DEFAULT 'not_applicable',
    fallback_used INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(image_id, attempt)
);
CREATE INDEX IF NOT EXISTS idx_verification_ws_img ON verification(workspace_id, image_id);

CREATE TABLE IF NOT EXISTS approval (
    id TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL REFERENCES workspace(id),
    verification_id TEXT NOT NULL REFERENCES verification(id),
    reviewer TEXT NOT NULL,
    output_sha256 TEXT NOT NULL,
    approved_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_approval_ws ON approval(workspace_id);
"""


def new_id(prefix: str) -> str:
    """Generate an unguessable 128-bit hex ID with a typed prefix."""
    return f"{prefix}_{secrets.token_hex(16)}"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_artifact_id(artifact_id: str) -> None:
    if (
        not artifact_id
        or "/" in artifact_id
        or "\\" in artifact_id
        or ".." in artifact_id
        or "\x00" in artifact_id
    ):
        raise EditProofError("INVALID_INPUT", f"Invalid artifact ID: {artifact_id!r}.")


@dataclass(frozen=True)
class ApprovalRecord:
    approval_id: str
    workspace_id: str
    verification_id: str
    reviewer: str
    output_sha256: str
    approved_at: str


class Store:
    """SQLite metadata store + atomic filesystem artifact store."""

    def __init__(self, data_root: Path, sqlite_path: Path | None = None) -> None:
        self.data_root = Path(data_root)
        self.artifacts_dir = self.data_root / "artifacts"
        self.reports_dir = self.data_root / "reports"
        self.sqlite_path = Path(sqlite_path) if sqlite_path is not None else (self.data_root / "editproof.db")

        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.sqlite_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute("PRAGMA foreign_keys=ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(verification)").fetchall()}
            if "egress_mode" not in cols:
                conn.execute(
                    "ALTER TABLE verification ADD COLUMN egress_mode TEXT NOT NULL DEFAULT 'not_applicable'"
                )

    # ------------------------------------------------------------------
    # Atomic artifact filesystem I/O
    # ------------------------------------------------------------------

    def _atomic_write(self, target: Path, data: bytes) -> Path:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        return target

    def write_artifact(self, artifact_id: str, data: bytes, *, ext: str = "png") -> Path:
        _validate_artifact_id(artifact_id)
        safe_ext = ext.lstrip(".")
        if safe_ext not in ("png", "npy", "json", "md"):
            raise EditProofError("INVALID_INPUT", f"Unsupported artifact extension: {ext!r}.")
        base_dir = self.reports_dir if safe_ext in ("json", "md") else self.artifacts_dir
        return self._atomic_write(base_dir / f"{artifact_id}.{safe_ext}", data)

    def artifact_path(self, artifact_id: str, *, ext: str = "png") -> Path:
        _validate_artifact_id(artifact_id)
        safe_ext = ext.lstrip(".")
        base_dir = self.reports_dir if safe_ext in ("json", "md") else self.artifacts_dir
        return base_dir / f"{artifact_id}.{safe_ext}"

    def read_artifact(self, artifact_id: str, *, ext: str = "png") -> bytes:
        path = self.artifact_path(artifact_id, ext=ext)
        if not path.is_file():
            raise EditProofError("INVALID_INPUT", f"Artifact {artifact_id!r} not found.")
        return path.read_bytes()

    # ------------------------------------------------------------------
    # Workspace helpers
    # ------------------------------------------------------------------

    def ensure_workspace(self, workspace_id: str = DEFAULT_WORKSPACE_ID) -> str:
        ws = workspace_id or DEFAULT_WORKSPACE_ID
        now = datetime.now(timezone.utc)
        expires = now + timedelta(hours=RETENTION_HOURS)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO workspace (id, created_at, expires_at) VALUES (?, ?, ?)",
                (ws, now.isoformat(), expires.isoformat()),
            )
        return ws

    # ------------------------------------------------------------------
    # Images
    # ------------------------------------------------------------------

    def save_image(
        self,
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        role: str,
        upload_sha256: str,
        canonical_sha256: str,
        width: int,
        height: int,
        conversions: list[str] | tuple[str, ...],
        canonical_png_bytes: bytes,
    ) -> dict[str, Any]:
        ws = self.ensure_workspace(workspace_id)
        image_id = new_id("img")
        self.write_artifact(image_id, canonical_png_bytes, ext="png")
        created_at = _utc_now_iso()

        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM image WHERE workspace_id = ?", (ws,)
            ).fetchone()
            if int(row["cnt"]) >= MAX_IMAGES_PER_SESSION:
                self.artifact_path(image_id, ext="png").unlink(missing_ok=True)
                raise EditProofError(
                    "INVALID_INPUT",
                    f"Workspace image limit ({MAX_IMAGES_PER_SESSION}) reached.",
                )
            conn.execute(
                """
                INSERT INTO image
                  (id, workspace_id, role, upload_sha256, canonical_sha256, w, h, conversions_json, artifact_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    image_id,
                    ws,
                    role,
                    upload_sha256,
                    canonical_sha256,
                    width,
                    height,
                    json.dumps(list(conversions)),
                    image_id,
                    created_at,
                ),
            )
        return {
            "id": image_id,
            "workspace_id": ws,
            "role": role,
            "upload_sha256": upload_sha256,
            "canonical_sha256": canonical_sha256,
            "w": width,
            "h": height,
            "conversions": list(conversions),
            "artifact_id": image_id,
            "created_at": created_at,
        }

    def get_image(self, image_id: str, *, workspace_id: str = DEFAULT_WORKSPACE_ID) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM image WHERE id = ? AND workspace_id = ?",
                (image_id, workspace_id),
            ).fetchone()
        if row is None:
            raise EditProofError("INVALID_INPUT", f"Image {image_id!r} not found in workspace {workspace_id!r}.")
        d = dict(row)
        d["conversions"] = json.loads(d["conversions_json"])
        return d

    # ------------------------------------------------------------------
    # Masks
    # ------------------------------------------------------------------

    def save_mask(
        self,
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        image_id: str,
        source: str,
        model: str,
        weights_sha256: str,
        mask_sha256: str,
        uncertain_fraction: float | None,
        scale: dict[str, Any],
        mask_png_bytes: bytes,
    ) -> dict[str, Any]:
        # Verify image exists in this workspace
        self.get_image(image_id, workspace_id=workspace_id)
        mask_id = new_id("msk")
        self.write_artifact(mask_id, mask_png_bytes, ext="png")
        created_at = _utc_now_iso()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO mask
                  (id, workspace_id, image_id, source, model, weights_sha256, mask_sha256, uncertain_fraction, scale_json, artifact_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mask_id,
                    workspace_id,
                    image_id,
                    source,
                    model,
                    weights_sha256,
                    mask_sha256,
                    uncertain_fraction,
                    json.dumps(scale),
                    mask_id,
                    created_at,
                ),
            )
        return {
            "id": mask_id,
            "workspace_id": workspace_id,
            "image_id": image_id,
            "source": source,
            "model": model,
            "weights_sha256": weights_sha256,
            "mask_sha256": mask_sha256,
            "uncertain_fraction": uncertain_fraction,
            "scale": scale,
            "artifact_id": mask_id,
            "created_at": created_at,
        }

    def get_mask(self, mask_id: str, *, workspace_id: str = DEFAULT_WORKSPACE_ID) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM mask WHERE id = ? AND workspace_id = ?",
                (mask_id, workspace_id),
            ).fetchone()
        if row is None:
            raise EditProofError("INVALID_INPUT", f"Mask {mask_id!r} not found in workspace {workspace_id!r}.")
        d = dict(row)
        d["scale"] = json.loads(d["scale_json"])
        return d

    # ------------------------------------------------------------------
    # Zones
    # ------------------------------------------------------------------

    def save_zones(
        self,
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        image_id: str,
        mask_id: str,
        config_version: str,
        r_core: int,
        r_band: int,
        areas: dict[str, int],
        hashes: dict[str, str],
        thin_regions: list[dict[str, Any]],
        findings: list[Finding],
    ) -> dict[str, Any]:
        self.get_image(image_id, workspace_id=workspace_id)
        self.get_mask(mask_id, workspace_id=workspace_id)
        zones_id = new_id("zon")
        created_at = _utc_now_iso()
        findings_dicts = [f.model_dump() for f in findings]

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO zones
                  (id, workspace_id, image_id, mask_id, config_version, r_core, r_band, areas_json, hashes_json, thin_regions_json, findings_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    zones_id,
                    workspace_id,
                    image_id,
                    mask_id,
                    config_version,
                    r_core,
                    r_band,
                    json.dumps(areas),
                    json.dumps(hashes),
                    json.dumps(thin_regions),
                    json.dumps(findings_dicts),
                    created_at,
                ),
            )
        return {
            "id": zones_id,
            "workspace_id": workspace_id,
            "image_id": image_id,
            "mask_id": mask_id,
            "config_version": config_version,
            "r_core": r_core,
            "r_band": r_band,
            "areas": areas,
            "hashes": hashes,
            "thin_regions": thin_regions,
            "findings": findings_dicts,
            "created_at": created_at,
        }

    def get_zones(self, zones_id: str, *, workspace_id: str = DEFAULT_WORKSPACE_ID) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM zones WHERE id = ? AND workspace_id = ?",
                (zones_id, workspace_id),
            ).fetchone()
        if row is None:
            raise EditProofError("INVALID_INPUT", f"Zones {zones_id!r} not found in workspace {workspace_id!r}.")
        d = dict(row)
        d["areas"] = json.loads(d["areas_json"])
        d["hashes"] = json.loads(d["hashes_json"])
        d["thin_regions"] = json.loads(d["thin_regions_json"])
        d["findings"] = json.loads(d["findings_json"])
        return d

    # ------------------------------------------------------------------
    # Candidates
    # ------------------------------------------------------------------

    def save_candidate(
        self,
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        image_id: str,
        zones_id: str,
        placement: dict[str, Any],
        background_rgb: tuple[int, int, int] | list[int],
        candidate_png_bytes: bytes,
        output_sha256: str | None,
        file_sha256: str,
        alpha_png_bytes: bytes | None = None,
        alpha_sha256: str | None = None,
    ) -> dict[str, Any]:
        self.get_image(image_id, workspace_id=workspace_id)
        self.get_zones(zones_id, workspace_id=workspace_id)
        cand_id = new_id("cand")
        self.write_artifact(cand_id, candidate_png_bytes, ext="png")

        alpha_id: str | None = None
        if alpha_png_bytes is not None:
            alpha_id = new_id("alp")
            self.write_artifact(alpha_id, alpha_png_bytes, ext="png")

        created_at = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO candidate
                  (id, workspace_id, image_id, zones_id, attempt, placement_json, background_rgb, alpha_id, alpha_sha256, output_sha256, file_sha256, artifact_id, created_at)
                VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cand_id,
                    workspace_id,
                    image_id,
                    zones_id,
                    json.dumps(placement),
                    json.dumps(list(background_rgb)),
                    alpha_id,
                    alpha_sha256,
                    output_sha256,
                    file_sha256,
                    cand_id,
                    created_at,
                ),
            )
        return {
            "id": cand_id,
            "workspace_id": workspace_id,
            "image_id": image_id,
            "zones_id": zones_id,
            "attempt": None,
            "placement": placement,
            "background_rgb": list(background_rgb),
            "alpha_id": alpha_id,
            "alpha_sha256": alpha_sha256,
            "output_sha256": output_sha256,
            "file_sha256": file_sha256,
            "artifact_id": cand_id,
            "created_at": created_at,
        }

    def get_candidate(self, candidate_id: str, *, workspace_id: str = DEFAULT_WORKSPACE_ID) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM candidate WHERE id = ? AND workspace_id = ?",
                (candidate_id, workspace_id),
            ).fetchone()
        if row is None:
            raise EditProofError(
                "INVALID_INPUT", f"Candidate {candidate_id!r} not found in workspace {workspace_id!r}."
            )
        d = dict(row)
        d["placement"] = json.loads(d["placement_json"])
        d["background_rgb"] = json.loads(d["background_rgb"])
        return d

    # ------------------------------------------------------------------
    # Verifications (enforces 2-candidate attempt budget at DB level)
    # ------------------------------------------------------------------

    def record_verification(
        self,
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        candidate_id: str,
        image_id: str,
        zones_id: str,
        verdict: str,
        checks: list[Finding] | tuple[Finding, ...],
        config_version: str,
        verified_output_sha256: str | None,
        diff_png_bytes: bytes | None = None,
        backend: str = "local",
        sandbox_run_id: str | None = None,
        egress_mode: str = "not_applicable",
        fallback_used: bool = False,
    ) -> dict[str, Any]:
        cand = self.get_candidate(candidate_id, workspace_id=workspace_id)

        # Idempotent re-verification: re-verifying the same candidate_id or a candidate
        # with identical output bytes for the same (image_id, zones_id) returns the
        # existing verification without consuming another attempt.
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT v.* FROM verification v
                JOIN candidate c ON c.id = v.candidate_id
                WHERE v.workspace_id = ?
                  AND v.image_id = ?
                  AND v.zones_id = ?
                  AND (v.candidate_id = ? OR c.file_sha256 = ?)
                ORDER BY v.attempt ASC
                LIMIT 1
                """,
                (workspace_id, image_id, zones_id, candidate_id, cand["file_sha256"]),
            ).fetchone()
            if existing is not None:
                d = dict(existing)
                d["checks"] = json.loads(d["checks_json"])
                d["fallback_used"] = bool(d["fallback_used"])
                return d

        verification_id = new_id("ver")
        diff_artifact_id: str | None = None
        if diff_png_bytes is not None:
            diff_artifact_id = new_id("diff")
            self.write_artifact(diff_artifact_id, diff_png_bytes, ext="png")

        created_at = _utc_now_iso()
        checks_dicts = [c.model_dump() for c in checks]

        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT COUNT(DISTINCT candidate_id) AS cnt FROM verification WHERE image_id = ?",
                    (image_id,),
                ).fetchone()
                next_attempt = int(row["cnt"]) + 1
                if next_attempt > 2:
                    raise EditProofError(
                        "ATTEMPT_LIMIT",
                        f"Maximum of 2 evaluated candidates reached for image {image_id!r}; stop and keep the original.",
                    )
                conn.execute(
                    "UPDATE candidate SET attempt = ? WHERE id = ? AND workspace_id = ?",
                    (next_attempt, candidate_id, workspace_id),
                )
                conn.execute(
                    """
                    INSERT INTO verification
                      (id, workspace_id, candidate_id, image_id, zones_id, attempt, verdict, checks_json, config_version, verified_output_sha256, diff_artifact_id, backend, sandbox_run_id, egress_mode, fallback_used, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        verification_id,
                        workspace_id,
                        candidate_id,
                        image_id,
                        zones_id,
                        next_attempt,
                        verdict,
                        json.dumps(checks_dicts),
                        config_version,
                        verified_output_sha256,
                        diff_artifact_id,
                        backend,
                        sandbox_run_id,
                        egress_mode,
                        1 if fallback_used else 0,
                        created_at,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            if diff_artifact_id is not None:
                self.artifact_path(diff_artifact_id, ext="png").unlink(missing_ok=True)
            raise EditProofError(
                "ATTEMPT_LIMIT",
                f"Attempt budget constraint violated for image {image_id!r}: {exc}",
            ) from exc

        return {
            "id": verification_id,
            "workspace_id": workspace_id,
            "candidate_id": candidate_id,
            "image_id": image_id,
            "zones_id": zones_id,
            "attempt": next_attempt,
            "verdict": verdict,
            "checks": checks_dicts,
            "config_version": config_version,
            "verified_output_sha256": verified_output_sha256,
            "diff_artifact_id": diff_artifact_id,
            "backend": backend,
            "sandbox_run_id": sandbox_run_id,
            "egress_mode": egress_mode,
            "fallback_used": fallback_used,
            "created_at": created_at,
        }

    def get_verification(
        self, verification_id: str, *, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM verification WHERE id = ? AND workspace_id = ?",
                (verification_id, workspace_id),
            ).fetchone()
        if row is None:
            raise EditProofError(
                "INVALID_INPUT",
                f"Verification {verification_id!r} not found in workspace {workspace_id!r}.",
            )
        d = dict(row)
        d["checks"] = json.loads(d["checks_json"])
        d["fallback_used"] = bool(d["fallback_used"])
        return d

    def list_verifications_for_image(
        self, image_id: str, *, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM verification
                WHERE image_id = ? AND workspace_id = ?
                ORDER BY attempt ASC
                """,
                (image_id, workspace_id),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            d = dict(row)
            d["checks"] = json.loads(d["checks_json"])
            d["fallback_used"] = bool(d["fallback_used"])
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Approvals (bound to verified output hash on disk; Pass only)
    # ------------------------------------------------------------------

    def create_approval(
        self,
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        verification_id: str,
        reviewer: str,
    ) -> ApprovalRecord:
        if not reviewer or not reviewer.strip():
            raise EditProofError("INVALID_INPUT", "Reviewer name must be non-empty.")

        ver = self.get_verification(verification_id, workspace_id=workspace_id)
        if ver["verdict"] != "Pass":
            raise EditProofError(
                "NOT_PASSED",
                f"Cannot approve verification {verification_id!r}: verdict is {ver['verdict']!r} (only 'Pass' may be approved).",
            )
        expected_hash = ver["verified_output_sha256"]
        if not expected_hash:
            raise EditProofError(
                "NOT_PASSED",
                f"Verification {verification_id!r} has no verified output hash.",
            )

        # Re-decode candidate PNG from disk before issuing approval
        cand = self.get_candidate(ver["candidate_id"], workspace_id=workspace_id)
        cand_bytes = self.read_artifact(cand["artifact_id"], ext="png")
        art_check = verify_artifact(expected_hash, cand_bytes)
        if art_check.result != "Match":
            raise EditProofError(
                "STALE_ARTIFACT",
                f"Candidate file on disk no longer matches verified hash {expected_hash}.",
            )

        approval_id = new_id("appr")
        approved_at = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO approval (id, workspace_id, verification_id, reviewer, output_sha256, approved_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    approval_id,
                    workspace_id,
                    verification_id,
                    reviewer.strip(),
                    expected_hash,
                    approved_at,
                ),
            )
        return ApprovalRecord(
            approval_id=approval_id,
            workspace_id=workspace_id,
            verification_id=verification_id,
            reviewer=reviewer.strip(),
            output_sha256=expected_hash,
            approved_at=approved_at,
        )

    def get_approval(
        self, approval_id: str, *, workspace_id: str = DEFAULT_WORKSPACE_ID
    ) -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM approval WHERE id = ? AND workspace_id = ?",
                (approval_id, workspace_id),
            ).fetchone()
        if row is None:
            raise EditProofError(
                "INVALID_INPUT", f"Approval {approval_id!r} not found in workspace {workspace_id!r}."
            )
        return dict(row)

    def verify_approved_artifact(
        self,
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
        approval_id: str,
        presented_png_bytes: bytes,
    ) -> ArtifactVerificationResult:
        """Re-decode presented PNG and compare its canonical hash against the approval record."""
        appr = self.get_approval(approval_id, workspace_id=workspace_id)
        return verify_artifact(appr["output_sha256"], presented_png_bytes)
