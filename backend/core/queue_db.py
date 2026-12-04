"""Persistência da fila de jobs em SQLite WAL e política automática de Garbage Collection."""

from __future__ import annotations

import shutil
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from core.exceptions import ArtifactValidationError
from core.models import JobState, JobStatus
from core.storage import JobWorkspace, load_and_validate_model


class JobQueueDB:
    """Armazena metadados e estado da fila de jobs em SQLite WAL com queries parametrizadas."""

    def __init__(self, jobs_root: Path) -> None:
        self.jobs_root = jobs_root
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.jobs_root / "novelacut_jobs.db"
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    job_dir TEXT NOT NULL,
                    input_sha256 TEXT NOT NULL,
                    source_filename TEXT NOT NULL,
                    status TEXT NOT NULL,
                    overall_progress_pct REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at DESC);")

    def upsert_job(self, state: JobState, job_dir: Path) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, job_dir, input_sha256, source_filename,
                    status, overall_progress_pct, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    job_dir = excluded.job_dir,
                    status = excluded.status,
                    overall_progress_pct = excluded.overall_progress_pct,
                    updated_at = excluded.updated_at
                """,
                (
                    state.job_id,
                    str(job_dir.resolve()),
                    state.input_sha256,
                    state.source_filename,
                    state.status.value,
                    float(state.overall_progress_pct),
                    state.created_at,
                    state.updated_at,
                ),
            )

    def get_job_dir(self, job_id: str) -> Path | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT job_dir FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is not None:
            p = Path(row["job_dir"])
            if p.exists() and (p / "job_state.json").exists():
                return p
        for child in self.jobs_root.iterdir():
            if child.is_dir() and child.name.endswith(f"_{job_id}") and (child / "job_state.json").exists():
                try:
                    st = load_and_validate_model(child / "job_state.json", JobState)
                    self.upsert_job(st, child)
                except ArtifactValidationError:
                    pass
                return child
        return None

    def sync_from_filesystem(self) -> int:
        synced = 0
        for child in self.jobs_root.iterdir():
            state_file = child / "job_state.json"
            if not child.is_dir() or not state_file.exists():
                continue
            try:
                st = load_and_validate_model(state_file, JobState)
                self.upsert_job(st, child)
                synced += 1
            except ArtifactValidationError:
                continue
        return synced

    def list_jobs(self, limit: int = 100) -> list[dict[str, Any]]:
        self.sync_from_filesystem()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT job_id, job_dir, source_filename, status, overall_progress_pct, created_at, updated_at
                FROM jobs ORDER BY created_at DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()

        items: list[dict[str, Any]] = []
        for r in rows:
            jdir = Path(r["job_dir"])
            if not jdir.exists():
                continue
            status_val, pct_val, updated_val = r["status"], float(r["overall_progress_pct"]), r["updated_at"]
            state_file = jdir / "job_state.json"
            if state_file.exists():
                try:
                    st = load_and_validate_model(state_file, JobState)
                    status_val, pct_val, updated_val = st.status.value, st.overall_progress_pct, st.updated_at
                except ArtifactValidationError:
                    pass
            items.append(
                {
                    "job_id": r["job_id"],
                    "source_filename": r["source_filename"],
                    "status": status_val,
                    "overall_progress_pct": pct_val,
                    "created_at": r["created_at"],
                    "updated_at": updated_val,
                }
            )
        return items

    def run_garbage_collection(
        self,
        *,
        keep_hours: int = 72,
        min_free_gb: float = 10.0,
        exclude_job_id: str | None = None,
    ) -> int:
        self.sync_from_filesystem()
        cutoff = datetime.now(timezone.utc) - timedelta(hours=keep_hours)
        freed_total = 0
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT job_id, job_dir, status, updated_at
                FROM jobs WHERE status IN (?, ?, ?) ORDER BY updated_at ASC
                """,
                (JobStatus.COMPLETED.value, JobStatus.CANCELLED.value, JobStatus.FAILED.value),
            ).fetchall()

        for r in rows:
            if r["job_id"] == exclude_job_id:
                continue
            jdir = Path(r["job_dir"])
            if not jdir.exists():
                continue
            try:
                updated_dt = datetime.strptime(r["updated_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if updated_dt < cutoff:
                freed_total += JobWorkspace(jdir).cleanup_heavy_temporaries()

        min_free_bytes = int(min_free_gb * (1024**3))
        if shutil.disk_usage(self.jobs_root).free < min_free_bytes:
            for r in rows:
                if r["job_id"] == exclude_job_id:
                    continue
                if shutil.disk_usage(self.jobs_root).free >= min_free_bytes:
                    break
                jdir = Path(r["job_dir"])
                if jdir.exists():
                    freed_total += JobWorkspace(jdir).cleanup_heavy_temporaries()

        return freed_total
