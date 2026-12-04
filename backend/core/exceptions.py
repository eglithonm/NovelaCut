"""Hierarquia de exceções tipadas de domínio do NovelaCut Engine."""

from __future__ import annotations

from typing import Any


class NovelaCutError(Exception):
    """Exceção base para todos os erros controlados da pipeline."""

    def __init__(
        self,
        message: str,
        *,
        stage: str | None = None,
        stderr: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.stage = stage
        self.stderr = stderr
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "stage": self.stage,
            "stderr_tail": self.stderr[-2000:] if self.stderr else None,
            "details": self.details,
        }

    def __str__(self) -> str:
        prefix = f"[{self.stage}] " if self.stage else ""
        if self.stderr:
            tail = self.stderr.strip().splitlines()[-5:]
            return f"{prefix}{self.message} (stderr: {' | '.join(tail)})"
        return f"{prefix}{self.message}"


class ConfigurationError(NovelaCutError):
    """Erro em parâmetros de configuração ou limites inválidos."""


class HardwareError(NovelaCutError):
    """Erro na detecção ou inicialização de aceleradores/binários."""


class InsufficientDiskSpaceError(NovelaCutError):
    """Espaço livre em disco abaixo do mínimo seguro."""


class ArtifactValidationError(NovelaCutError):
    """Artefato JSON intermediário corrompido ou fora do contrato Pydantic."""


class MediaIngestionError(NovelaCutError):
    """Erro na inspeção ffprobe, saneamento VFR->CFR, cropdetect ou extração de áudio."""


class SceneDetectionError(NovelaCutError):
    """Erro durante a detecção híbrida de cortes de cena."""


class TranscriptionError(NovelaCutError):
    """Erro durante VAD, separação vocal ou transcrição Faster-Whisper."""


class SegmentationError(NovelaCutError):
    """Erro no algoritmo de particionamento narrativo sequencial (DP)."""


class TrackingError(NovelaCutError):
    """Erro na detecção facial, ByteTrack ou cálculo de Active Speaker Detection."""


class VirtualCameraError(NovelaCutError):
    """Erro no cálculo da máquina de estados ou suavização da câmera virtual 9:16."""


class BadgeOverlayError(NovelaCutError):
    """Erro na renderização do selo de sequência PARTE k/N."""


class RenderError(NovelaCutError):
    """Erro na renderização FFmpeg, pipe rawvideo ou normalização loudnorm."""


class JobCancelledError(NovelaCutError):
    """Sinalização controlada de cancelamento solicitado pelo usuário."""
