"""API REST FastAPI do NovelaCut Engine para integração com Front-end Web (Local, Vercel ou Colab)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import uuid
from pathlib import Path
from typing import Any

# Garante imports absolutos (core.*, pipeline.*) independente do diretório de execução
BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import ValidationError

from core.config import AppSettings, JobConfig, SpeedMode, detect_hardware_profile
from core.exceptions import ArtifactValidationError
from core.models import JobState, JobStatus, PlaylistOrder, SegmentsData, StageStatus, utc_now_iso
from core.queue_db import JobQueueDB
from core.storage import JobWorkspace, atomic_write_model, load_and_validate_model
from pipeline.orchestrator import STAGE_ORDER
from pipeline.worker import WorkerManager

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")
_ALLOWED_EXTENSIONS = {".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi"}

settings = AppSettings()
jobs_root = settings.resolved_jobs_dir()
queue_db = JobQueueDB(jobs_root)
worker_manager = WorkerManager()

app = FastAPI(
    title="NovelaCut Engine API",
    version="1.0.0",
    description="API de processamento 16:9 -> 9:16 TikTok com ASD, Câmera Virtual e Segmentação DP.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_CACHED_HW_PROFILE = None


def _get_cached_hardware_profile():
    global _CACHED_HW_PROFILE
    if _CACHED_HW_PROFILE is None:
        _CACHED_HW_PROFILE = detect_hardware_profile(
            ffmpeg_bin=settings.ffmpeg_bin,
            ffprobe_bin=settings.ffprobe_bin,
            speed_mode=SpeedMode.QUALITY,
        )
    return _CACHED_HW_PROFILE


def _validate_job_id(job_id: str) -> str:
    if not _JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="Identificador job_id inválido.")
    return job_id


def _resolve_workspace(job_id: str) -> JobWorkspace:
    _validate_job_id(job_id)
    job_dir = queue_db.get_job_dir(job_id)
    if job_dir is None or not job_dir.exists():
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' não encontrado.")
    return JobWorkspace(job_dir)


def _safe_output_file(workspace: JobWorkspace, filename: str) -> Path:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name or safe_name.startswith("."):
        raise HTTPException(status_code=400, detail="Nome de arquivo inválido.")
    base_dir = workspace.output_dir.resolve()
    target = (base_dir / safe_name).resolve()
    if not str(target).startswith(str(base_dir) + os.sep):
        raise HTTPException(status_code=403, detail="Acesso negado fora do diretório de saída.")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Arquivo solicitado não encontrado.")
    return target


def _tail_log_lines(log_path: Path, max_lines: int = 40) -> list[str]:
    if not log_path.exists():
        return []
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-max_lines:]
    except OSError:
        return []


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Verifica status do servidor, FFmpeg/FFprobe e hardware disponível (GPU CUDA / MPS / CPU)."""
    hw = _get_cached_hardware_profile()
    ffmpeg_ok = shutil.which(settings.ffmpeg_bin) is not None
    ffprobe_ok = shutil.which(settings.ffprobe_bin) is not None
    disk_free_gb = round(shutil.disk_usage(jobs_root).free / (1024**3), 2)
    return {
        "status": "ok" if (ffmpeg_ok and ffprobe_ok) else "degraded",
        "service": "NovelaCut Engine",
        "version": "1.0.0",
        "ffmpeg_available": ffmpeg_ok,
        "ffprobe_available": ffprobe_ok,
        "disk_free_gb": disk_free_gb,
        "hardware": hw.model_dump(mode="json"),
    }


@app.get("/jobs")
def list_jobs() -> dict[str, Any]:
    return {"jobs": queue_db.list_jobs(limit=50)}


@app.post("/jobs")
async def create_job(
    file: UploadFile = File(...),
    config_json: str | None = Form(default=None),
    stop_before_render: bool = Form(default=False),
) -> dict[str, Any]:
    """Recebe upload streaming de vídeo horizontal 16:9 e dispara a pipeline DAG em background."""
    original_name = Path(file.filename or "video.mp4").name
    ext = Path(original_name).suffix.lower() or ".mp4"
    if ext not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Extensão '{ext}' não suportada. Use MP4, MKV, WEBM ou MOV.",
        )

    try:
        job_config = JobConfig.model_validate_json(config_json) if config_json else JobConfig()
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=f"Configuração inválida: {exc}") from exc

    job_id = uuid.uuid4().hex[:10]
    tmp_upload = jobs_root / f".upload_{job_id}{ext}"
    max_bytes = int(settings.max_upload_size_gb * (1024**3))
    hasher = hashlib.sha256()
    total_written = 0

    try:
        with tmp_upload.open("wb") as out_fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Arquivo excede o limite de {settings.max_upload_size_gb:.1f} GB.",
                    )
                hasher.update(chunk)
                out_fh.write(chunk)
    except HTTPException:
        if tmp_upload.exists():
            tmp_upload.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if tmp_upload.exists():
            tmp_upload.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Falha ao gravar upload: {exc}") from exc
    finally:
        await file.close()

    if total_written < 1024:
        tmp_upload.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Arquivo de vídeo vazio ou corrompido.")

    input_sha = hasher.hexdigest()
    workspace = JobWorkspace.create(jobs_root, input_sha, job_id)
    final_input = workspace.root / f"input{ext}"
    shutil.move(str(tmp_upload), str(final_input))

    hardware = detect_hardware_profile(
        ffmpeg_bin=settings.ffmpeg_bin,
        ffprobe_bin=settings.ffprobe_bin,
        speed_mode=job_config.speed_mode,
    )
    state = JobState(
        job_id=job_id,
        input_sha256=input_sha,
        source_filename=original_name,
        status=JobStatus.QUEUED,
        hardware_profile=hardware,
        config=job_config,
    )
    atomic_write_model(workspace.job_state_path, state)
    queue_db.upsert_job(state, workspace.root)
    worker_manager.start_job(job_id, workspace, stop_before_render=stop_before_render)

    return {
        "job_id": job_id,
        "status": state.status.value,
        "source_filename": original_name,
        "hardware": hardware.model_dump(mode="json"),
    }


@app.get("/jobs/{job_id}/status")
def get_job_status(job_id: str) -> dict[str, Any]:
    """Retorna estágio atual, percentual global, logs recentes, segmentos e lista de partes MP4."""
    workspace = _resolve_workspace(job_id)
    try:
        state = load_and_validate_model(workspace.job_state_path, JobState)
    except ArtifactValidationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    current_stage = "s0_ingest"
    for st_name in STAGE_ORDER:
        rec = state.stages.get(st_name)
        if rec and rec.status == StageStatus.RUNNING:
            current_stage = st_name
            break
        if rec and rec.status == StageStatus.COMPLETED:
            current_stage = st_name

    segments_payload: dict[str, Any] | None = None
    if workspace.segments_path.exists():
        try:
            segments_payload = load_and_validate_model(workspace.segments_path, SegmentsData).model_dump(mode="json")
        except ArtifactValidationError:
            segments_payload = None

    playlist_payload: dict[str, Any] | None = None
    parts_list: list[dict[str, Any]] = []
    if workspace.playlist_path.exists():
        try:
            pl = load_and_validate_model(workspace.playlist_path, PlaylistOrder)
            playlist_payload = pl.model_dump(mode="json")
            for item in pl.posting_sequence:
                parts_list.append(
                    {
                        **item.model_dump(mode="json"),
                        "download_url": f"/jobs/{job_id}/download/{item.filename}",
                    }
                )
        except ArtifactValidationError:
            playlist_payload = None

    return {
        "job_id": state.job_id,
        "source_filename": state.source_filename,
        "status": state.status.value,
        "current_stage": current_stage,
        "overall_progress_pct": state.overall_progress_pct,
        "overall_eta_sec": state.overall_eta_sec,
        "worker_alive": worker_manager.is_running(job_id),
        "hardware": state.hardware_profile.model_dump(mode="json"),
        "stages": {k: v.model_dump(mode="json") for k, v in state.stages.items()},
        "error": state.error,
        "logs": _tail_log_lines(workspace.job_log_path, max_lines=50),
        "segments": segments_payload,
        "playlist": playlist_payload,
        "parts": parts_list,
        "zip_download_url": f"/jobs/{job_id}/download-zip" if (playlist_payload and playlist_payload.get("zip_filename")) else None,
        "updated_at": state.updated_at,
    }


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    workspace = _resolve_workspace(job_id)
    worker_manager.cancel_job(job_id, workspace)
    return {"job_id": job_id, "status": "cancelled"}


@app.post("/jobs/{job_id}/render")
def rerender_job(job_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Re-executa apenas os estágios impactados (cache hit em ingestão/ASR/ASD) com novos cortes/câmera."""
    workspace = _resolve_workspace(job_id)
    state = load_and_validate_model(workspace.job_state_path, JobState)
    if worker_manager.is_running(job_id):
        raise HTTPException(status_code=409, detail="Job já está em execução.")

    if payload:
        merged = state.config.model_dump(mode="json")
        if "manual_cut_points_sec" in payload:
            merged["manual_cut_points_sec"] = payload["manual_cut_points_sec"]
        if "camera" in payload and isinstance(payload["camera"], dict):
            merged["camera"].update(payload["camera"])
        try:
            state.config = JobConfig.model_validate(merged)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    state.status = JobStatus.QUEUED
    state.updated_at = utc_now_iso()
    atomic_write_model(workspace.job_state_path, state)
    worker_manager.start_job(job_id, workspace, stop_before_render=False)
    return {"job_id": job_id, "status": "queued"}


@app.get("/jobs/{job_id}/download/{filename}")
def download_part(job_id: str, filename: str) -> FileResponse:
    workspace = _resolve_workspace(job_id)
    target = _safe_output_file(workspace, filename)
    media_type = "video/mp4" if target.suffix.lower() == ".mp4" else "application/json"
    return FileResponse(path=str(target), filename=target.name, media_type=media_type)


@app.get("/jobs/{job_id}/download-zip")
def download_zip(job_id: str) -> FileResponse:
    workspace = _resolve_workspace(job_id)
    if not workspace.playlist_path.exists():
        raise HTTPException(status_code=404, detail="Pacote .zip ainda não foi gerado para este job.")
    playlist = load_and_validate_model(workspace.playlist_path, PlaylistOrder)
    if not playlist.zip_filename:
        raise HTTPException(status_code=404, detail="Nenhum arquivo .zip registrado no manifesto.")
    target = _safe_output_file(workspace, playlist.zip_filename)
    return FileResponse(path=str(target), filename=target.name, media_type="application/zip")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api_server:app", host=settings.host, port=settings.port, reload=False)
