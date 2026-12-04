"""Persistência atômica, hashing de configuração, verificação de disco e workspace de jobs."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from core.exceptions import ArtifactValidationError, InsufficientDiskSpaceError

ModelT = TypeVar("ModelT", bound=BaseModel)


def compute_file_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_stage_config_hash(
    stage_version: str,
    params: dict[str, Any],
    upstream_hashes: dict[str, str | None],
) -> str:
    payload = {"stage_version": stage_version, "params": params, "upstream": upstream_hashes}
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def atomic_write_bytes(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}.{time.time_ns()}")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def atomic_write_text(target_path: Path, text: str) -> None:
    atomic_write_bytes(target_path, text.encode("utf-8"))


def atomic_write_model(
    target_path: Path,
    model: BaseModel,
    *,
    indent: int | None = 2,
    compress_gz: bool = False,
) -> None:
    raw = model.model_dump_json(indent=indent).encode("utf-8")
    if compress_gz:
        raw = gzip.compress(raw, compresslevel=5)
    atomic_write_bytes(target_path, raw)


def load_and_validate_model(
    source_path: Path,
    model_cls: type[ModelT],
    *,
    compressed_gz: bool = False,
) -> ModelT:
    if not source_path.exists():
        raise ArtifactValidationError(f"Artefato esperado não encontrado: {source_path}")
    try:
        raw = source_path.read_bytes()
        if compressed_gz or source_path.suffix == ".gz":
            raw = gzip.decompress(raw)
        return model_cls.model_validate_json(raw)
    except (OSError, ValidationError, gzip.BadGzipFile, UnicodeDecodeError) as exc:
        raise ArtifactValidationError(
            f"Falha ao validar artefato {source_path.name} ({model_cls.__name__}): {exc}",
            details={"path": str(source_path)},
        ) from exc


def check_disk_space(target_dir: Path, required_bytes: int, stage: str = "s0_ingest") -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    if usage.free < required_bytes:
        raise InsufficientDiskSpaceError(
            f"Espaço livre insuficiente: {usage.free / (1024**3):.2f} GB livres, "
            f"mínimo exigido {required_bytes / (1024**3):.2f} GB.",
            stage=stage,
        )


class JobWorkspace:
    def __init__(self, job_dir: Path) -> None:
        self.root = job_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(cls, jobs_root: Path, input_sha256: str, job_id: str) -> "JobWorkspace":
        return cls(jobs_root / f"{input_sha256[:12]}_{job_id}")

    @property
    def job_state_path(self) -> Path:
        return self.root / "job_state.json"

    @property
    def job_log_path(self) -> Path:
        return self.root / "job.log"

    @property
    def cancel_sentinel_path(self) -> Path:
        return self.root / ".cancel_requested"

    @property
    def media_metadata_path(self) -> Path:
        return self.root / "media_metadata.json"

    @property
    def work_video_path(self) -> Path:
        return self.root / "work_cfr.mkv"

    @property
    def audio_analysis_wav_path(self) -> Path:
        return self.root / "audio_analysis_16k.wav"

    @property
    def audio_master_flac_path(self) -> Path:
        return self.root / "audio_master_48k.flac"

    @property
    def scenes_path(self) -> Path:
        return self.root / "scenes.json"

    @property
    def transcript_path(self) -> Path:
        return self.root / "transcript.json"

    @property
    def speaker_tracks_path(self) -> Path:
        return self.root / "speaker_tracks.json.gz"

    @property
    def camera_path(self) -> Path:
        return self.root / "camera_path.json"

    @property
    def segments_path(self) -> Path:
        return self.root / "segments.json"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    @property
    def playlist_path(self) -> Path:
        return self.output_dir / "playlist_ordem.json"

    def find_input_video(self) -> Path | None:
        for ext in (".mp4", ".mkv", ".webm", ".mov", ".m4v", ".avi"):
            candidate = self.root / f"input{ext}"
            if candidate.exists():
                return candidate
        return None

    def cleanup_heavy_temporaries(self) -> int:
        freed_bytes = 0
        for path in (self.work_video_path, self.audio_analysis_wav_path):
            if path.exists():
                try:
                    freed_bytes += path.stat().st_size
                    path.unlink()
                except OSError:
                    pass
        return freed_bytes

    def cleanup_stale_tmp_files(self) -> None:
        for tmp in self.root.rglob("*.tmp.*"):
            if tmp.is_file():
                try:
                    tmp.unlink()
                except OSError:
                    pass
