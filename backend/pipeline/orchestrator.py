"""Orquestrador DAG idempotente com checkpointing por config_hash, ETA e retomada automática."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

from pydantic import BaseModel

from core.config import AppSettings, HardwareProfile, JobConfig
from core.exceptions import ArtifactValidationError, JobCancelledError, NovelaCutError
from core.logging_utils import setup_job_logger
from core.models import (
    CameraPathData,
    JobState,
    JobStatus,
    MediaMetadata,
    PlaylistOrder,
    ScenesData,
    SegmentsData,
    SpeakerTracksData,
    StageRecord,
    StageStatus,
    TranscriptData,
    utc_now_iso,
)
from core.process_manager import CancellationToken, ProcessRegistry
from core.storage import (
    JobWorkspace,
    atomic_write_model,
    compute_stage_config_hash,
    load_and_validate_model,
)
from pipeline.asd_tracker import run_asd_tracking
from pipeline.ingestion import run_ingestion
from pipeline.renderer import run_render_pipeline
from pipeline.scene_detection import run_scene_detection
from pipeline.segmentation import run_segmentation
from pipeline.transcription import run_transcription
from pipeline.virtual_camera import run_virtual_camera

ModelT = TypeVar("ModelT", bound=BaseModel)

STAGE_ORDER = [
    "s0_ingest",
    "s1a_scenes",
    "s1b_asr",
    "s2_face_asd",
    "s3a_camera_fsm",
    "s3b_segmenter",
    "s4_render",
]

STAGE_WEIGHTS: dict[str, float] = {
    "s0_ingest": 0.10,
    "s1a_scenes": 0.08,
    "s1b_asr": 0.24,
    "s2_face_asd": 0.22,
    "s3a_camera_fsm": 0.05,
    "s3b_segmenter": 0.03,
    "s4_render": 0.28,
}


class PipelineOrchestrator:
    """Executa o DAG de 7 estágios com invalidação seletiva em cascata e retomada determinística."""

    def __init__(
        self,
        *,
        workspace: JobWorkspace,
        settings: AppSettings,
        hardware: HardwareProfile,
        state: JobState,
        cancel_token: CancellationToken | None = None,
    ) -> None:
        self.workspace = workspace
        self.settings = settings
        self.hardware = hardware
        self.state = state
        self.cancel_token = cancel_token or CancellationToken(workspace.cancel_sentinel_path)
        self.registry = ProcessRegistry()
        self.logger: logging.Logger = setup_job_logger(state.job_id, workspace.job_log_path)

        for name in STAGE_ORDER:
            self.state.stages.setdefault(name, StageRecord())

    def _persist_state(self) -> None:
        total_pct = 0.0
        for st_name, weight in STAGE_WEIGHTS.items():
            rec = self.state.stages.get(st_name)
            if rec is None:
                continue
            if rec.status == StageStatus.COMPLETED:
                total_pct += weight * 100.0
            elif rec.status == StageStatus.RUNNING:
                total_pct += weight * rec.progress_pct
        self.state.overall_progress_pct = round(min(100.0, total_pct), 2)
        self.state.updated_at = utc_now_iso()
        atomic_write_model(self.workspace.job_state_path, self.state)

    def _stage_progress_cb(self, stage_name: str, started_mono: float) -> Callable[[float, str], None]:
        def _cb(pct: float, msg: str) -> None:
            rec = self.state.stages[stage_name]
            rec.progress_pct = round(max(0.0, min(100.0, pct)), 2)
            rec.message = msg
            elapsed = time.monotonic() - started_mono
            if pct > 3.0:
                rec.eta_sec = round(max(0.0, elapsed * (100.0 - pct) / pct), 1)
            self._persist_state()

        return _cb

    def _run_or_load_stage(
        self,
        *,
        stage_name: str,
        stage_version: str,
        params: dict[str, Any],
        upstream_hashes: dict[str, str | None],
        artifact_path: Path,
        model_cls: type[ModelT],
        runner: Callable[[Callable[[float, str], None]], ModelT],
        compress_gz: bool = False,
    ) -> tuple[ModelT, str]:
        self.cancel_token.raise_if_cancelled(stage=stage_name)
        cfg_hash = compute_stage_config_hash(stage_version, params, upstream_hashes)
        rec = self.state.stages[stage_name]

        if rec.status == StageStatus.COMPLETED and rec.config_hash == cfg_hash and artifact_path.exists():
            try:
                loaded = load_and_validate_model(artifact_path, model_cls, compressed_gz=compress_gz)
                self.logger.info("[%s] Cache hit (hash=%s) -> artefato reaproveitado.", stage_name, cfg_hash)
                return loaded, cfg_hash
            except ArtifactValidationError:
                self.logger.warning("[%s] Artefato em cache inválido; recalculando estágio.", stage_name)

        started_mono = time.monotonic()
        rec.status = StageStatus.RUNNING
        rec.config_hash = cfg_hash
        rec.started_at = utc_now_iso()
        rec.finished_at = None
        rec.progress_pct = 0.0
        rec.message = "Iniciando..."
        self._persist_state()

        result = runner(self._stage_progress_cb(stage_name, started_mono))
        atomic_write_model(artifact_path, result, compress_gz=compress_gz)

        rec.status = StageStatus.COMPLETED
        rec.finished_at = utc_now_iso()
        rec.duration_sec = round(time.monotonic() - started_mono, 3)
        rec.progress_pct = 100.0
        rec.eta_sec = 0.0
        rec.artifact = artifact_path.name
        rec.message = "Concluído"
        self._persist_state()
        return result, cfg_hash

    def run_all(self, *, stop_before_render: bool = False) -> PlaylistOrder | None:
        """Executa o DAG completo (ou até S3b para revisão de cortes)."""
        self.workspace.cleanup_stale_tmp_files()
        input_path = self.workspace.find_input_video()
        if input_path is None:
            raise NovelaCutError("Vídeo de entrada ausente no workspace do job.", stage="s0_ingest")

        self.state.status = JobStatus.RUNNING
        self.state.error = None
        self._persist_state()

        cfg: JobConfig = self.state.config
        try:
            metadata, h_s0 = self._run_or_load_stage(
                stage_name="s0_ingest",
                stage_version="1.0",
                params={"input_sha256": self.state.input_sha256, "out_w": cfg.render.output_width, "out_h": cfg.render.output_height},
                upstream_hashes={},
                artifact_path=self.workspace.media_metadata_path,
                model_cls=MediaMetadata,
                runner=lambda cb: run_ingestion(
                    input_path=input_path,
                    workspace=self.workspace,
                    config=cfg,
                    hardware=self.hardware,
                    logger=self.logger,
                    cancel_token=self.cancel_token,
                    registry=self.registry,
                    progress_cb=cb,
                ),
            )

            scenes, h_s1a = self._run_or_load_stage(
                stage_name="s1a_scenes",
                stage_version="1.0",
                params={"min_scene_duration_sec": 0.40},
                upstream_hashes={"s0_ingest": h_s0},
                artifact_path=self.workspace.scenes_path,
                model_cls=ScenesData,
                runner=lambda cb: run_scene_detection(
                    metadata=metadata,
                    logger=self.logger,
                    cancel_token=self.cancel_token,
                    progress_cb=cb,
                ),
            )

            transcript, h_s1b = self._run_or_load_stage(
                stage_name="s1b_asr",
                stage_version="1.0",
                params={
                    "language": cfg.language,
                    "speed_mode": cfg.speed_mode.value,
                    "enable_vocal_separation": cfg.enable_vocal_separation,
                    "asr_model": self.hardware.asr_model,
                },
                upstream_hashes={"s0_ingest": h_s0},
                artifact_path=self.workspace.transcript_path,
                model_cls=TranscriptData,
                runner=lambda cb: run_transcription(
                    metadata=metadata,
                    workspace=self.workspace,
                    config=cfg,
                    hardware=self.hardware,
                    models_dir=self.settings.resolved_models_dir(),
                    logger=self.logger,
                    cancel_token=self.cancel_token,
                    progress_cb=cb,
                ),
            )

            tracks, h_s2 = self._run_or_load_stage(
                stage_name="s2_face_asd",
                stage_version="1.0",
                params={
                    "face_sample_stride": self.hardware.face_sample_stride,
                    "min_face_area_ratio": cfg.camera.min_face_area_ratio,
                },
                upstream_hashes={"s0_ingest": h_s0, "s1a_scenes": h_s1a, "s1b_asr": h_s1b},
                artifact_path=self.workspace.speaker_tracks_path,
                model_cls=SpeakerTracksData,
                compress_gz=True,
                runner=lambda cb: run_asd_tracking(
                    metadata=metadata,
                    scenes=scenes,
                    transcript=transcript,
                    config=cfg,
                    hardware=self.hardware,
                    models_dir=self.settings.resolved_models_dir(),
                    logger=self.logger,
                    cancel_token=self.cancel_token,
                    progress_cb=cb,
                ),
            )

            camera_path, h_s3a = self._run_or_load_stage(
                stage_name="s3a_camera_fsm",
                stage_version="2.0",
                params=cfg.camera.model_dump(mode="json"),
                upstream_hashes={"s0_ingest": h_s0, "s1a_scenes": h_s1a, "s2_face_asd": h_s2},
                artifact_path=self.workspace.camera_path,
                model_cls=CameraPathData,
                runner=lambda cb: run_virtual_camera(
                    metadata=metadata,
                    scenes=scenes,
                    speaker_tracks=tracks,
                    cfg=cfg.camera,
                    logger=self.logger,
                ),
            )

            segments, h_s3b = self._run_or_load_stage(
                stage_name="s3b_segmenter",
                stage_version="1.0",
                params={
                    "segmentation": cfg.segmentation.model_dump(mode="json"),
                    "manual_cut_points_sec": cfg.manual_cut_points_sec,
                },
                upstream_hashes={"s1a_scenes": h_s1a, "s1b_asr": h_s1b, "s2_face_asd": h_s2},
                artifact_path=self.workspace.segments_path,
                model_cls=SegmentsData,
                runner=lambda cb: run_segmentation(
                    metadata=metadata,
                    scenes=scenes,
                    transcript=transcript,
                    speaker_tracks=tracks,
                    cfg=cfg.segmentation,
                    manual_cut_points_sec=cfg.manual_cut_points_sec,
                    logger=self.logger,
                ),
            )

            if stop_before_render:
                self.state.status = JobStatus.AWAITING_REVIEW
                self._persist_state()
                return None

            # Estágio S4: Renderização final 9:16 com câmera frenética e selo PARTE k/N (5s)
            playlist, _ = self._run_or_load_stage(
                stage_name="s4_render",
                stage_version="2.0",
                params={
                    "render": cfg.render.model_dump(mode="json"),
                    "badge": cfg.badge.model_dump(mode="json"),
                },
                upstream_hashes={"s3a_camera_fsm": h_s3a, "s3b_segmenter": h_s3b},
                artifact_path=self.workspace.playlist_path,
                model_cls=PlaylistOrder,
                runner=lambda cb: run_render_pipeline(
                    job_id=self.state.job_id,
                    source_title=self.state.source_filename,
                    metadata=metadata,
                    camera_path=camera_path,
                    segments=segments,
                    workspace=self.workspace,
                    config=cfg,
                    hardware=self.hardware,
                    fonts_dir=self.settings.resolved_fonts_dir(),
                    logger=self.logger,
                    cancel_token=self.cancel_token,
                    registry=self.registry,
                    progress_cb=cb,
                ),
            )

            self.state.status = JobStatus.COMPLETED
            self.state.overall_progress_pct = 100.0
            self.state.overall_eta_sec = 0.0
            self._persist_state()
            return playlist

        except JobCancelledError as exc:
            self.registry.terminate_all()
            self.state.status = JobStatus.CANCELLED
            self.state.error = exc.to_dict()
            for rec in self.state.stages.values():
                if rec.status == StageStatus.RUNNING:
                    rec.status = StageStatus.CANCELLED
            self._persist_state()
            self.logger.warning("Job cancelado pelo usuário: %s", exc)
            raise
        except NovelaCutError as exc:
            self.registry.terminate_all()
            self.state.status = JobStatus.FAILED
            self.state.error = exc.to_dict()
            if exc.stage and exc.stage in self.state.stages:
                self.state.stages[exc.stage].status = StageStatus.FAILED
                self.state.stages[exc.stage].message = exc.message
            self._persist_state()
            self.logger.error("Falha controlada na pipeline: %s", exc)
            raise
        except Exception as exc:
            self.registry.terminate_all()
            wrapped = NovelaCutError(f"Erro inesperado na pipeline: {exc}")
            self.state.status = JobStatus.FAILED
            self.state.error = wrapped.to_dict()
            self._persist_state()
            self.logger.exception("Erro inesperado durante execução do DAG")
            raise wrapped from exc
