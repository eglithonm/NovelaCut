"""Worker isolado em subprocesso (spawn) para execução segura do DAG sem bloquear a API."""

from __future__ import annotations

import multiprocessing
import threading
from pathlib import Path

from core.config import AppSettings, detect_hardware_profile
from core.exceptions import ArtifactValidationError, JobCancelledError, NovelaCutError
from core.models import JobState, JobStatus, utc_now_iso
from core.process_manager import CancellationToken
from core.queue_db import JobQueueDB
from core.storage import JobWorkspace, atomic_write_model, load_and_validate_model
from pipeline.orchestrator import PipelineOrchestrator


def _worker_entrypoint(job_dir_str: str, stop_before_render: bool) -> None:
    job_dir = Path(job_dir_str)
    workspace = JobWorkspace(job_dir)
    settings = AppSettings()
    queue_db = JobQueueDB(settings.resolved_jobs_dir())

    try:
        state = load_and_validate_model(workspace.job_state_path, JobState)
    except ArtifactValidationError:
        return

    hardware = detect_hardware_profile(
        ffmpeg_bin=settings.ffmpeg_bin,
        ffprobe_bin=settings.ffprobe_bin,
        speed_mode=state.config.speed_mode,
    )
    state.hardware_profile = hardware
    cancel_token = CancellationToken(workspace.cancel_sentinel_path)

    orch = PipelineOrchestrator(
        workspace=workspace,
        settings=settings,
        hardware=hardware,
        state=state,
        cancel_token=cancel_token,
    )
    try:
        orch.run_all(stop_before_render=stop_before_render)
    except (JobCancelledError, NovelaCutError):
        pass
    finally:
        try:
            fresh = load_and_validate_model(workspace.job_state_path, JobState)
            queue_db.upsert_job(fresh, job_dir)
            queue_db.run_garbage_collection(
                keep_hours=settings.gc_keep_work_video_hours,
                exclude_job_id=fresh.job_id,
            )
        except Exception:
            pass


class WorkerManager:
    """Gerencia processos worker isolados por job_id com cancelamento seguro."""

    def __init__(self) -> None:
        self._ctx = multiprocessing.get_context("spawn")
        self._lock = threading.Lock()
        self._procs: dict[str, multiprocessing.Process] = {}

    def start_job(self, job_id: str, workspace: JobWorkspace, *, stop_before_render: bool = False) -> None:
        with self._lock:
            existing = self._procs.get(job_id)
            if existing is not None and existing.is_alive():
                return
            if workspace.cancel_sentinel_path.exists():
                try:
                    workspace.cancel_sentinel_path.unlink()
                except OSError:
                    pass
            proc = self._ctx.Process(
                target=_worker_entrypoint,
                args=(str(workspace.root), stop_before_render),
                name=f"novelacut-worker-{job_id}",
                daemon=False,
            )
            proc.start()
            self._procs[job_id] = proc

    def is_running(self, job_id: str) -> bool:
        with self._lock:
            proc = self._procs.get(job_id)
            return bool(proc is not None and proc.is_alive())

    def cancel_job(self, job_id: str, workspace: JobWorkspace) -> bool:
        token = CancellationToken(workspace.cancel_sentinel_path)
        token.cancel()
        with self._lock:
            proc = self._procs.get(job_id)
        if proc is not None and proc.is_alive():
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=3.0)
        if workspace.job_state_path.exists():
            try:
                st = load_and_validate_model(workspace.job_state_path, JobState)
                if st.status in {JobStatus.QUEUED, JobStatus.RUNNING}:
                    st.status = JobStatus.CANCELLED
                    st.updated_at = utc_now_iso()
                    atomic_write_model(workspace.job_state_path, st)
            except ArtifactValidationError:
                pass
        return True
