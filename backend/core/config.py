"""Configurações centralizadas, câmera frenética 9:16, selo de parte e profiler de hardware."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from enum import Enum
from pathlib import Path
from typing import Literal

import psutil
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AcceleratorType(str, Enum):
    CUDA = "cuda"
    MPS = "mps"
    CPU = "cpu"


class SpeedMode(str, Enum):
    FAST = "fast"
    QUALITY = "quality"


class FallbackNoFaceMode(str, Enum):
    SALIENCY_CENTER = "saliency_center"
    STATIC_CENTER = "static_center"
    LAST_VALID_HOLD = "last_valid_hold"


class SafeZoneSpec(BaseModel):
    """Geometria exata em pixels das áreas seguras do TikTok (1080x1920) e posição do selo."""

    model_config = ConfigDict(frozen=True)

    canvas_w: int = 1080
    canvas_h: int = 1920
    top_forbidden_y: int = 220
    bottom_forbidden_y: int = 1440
    right_forbidden_x: int = 900
    right_forbidden_y_start: int = 680
    left_margin_x: int = 60
    # Posição do selo "PARTE k/N": proporcionalmente mais alinhada ao centro horizontal (14.5%)
    # e ao centro vertical (19.5%) dentro da safe zone superior esquerda do TikTok.
    badge_x_ratio: float = 0.145
    badge_y_ratio: float = 0.195
    badge_x: int = 157
    badge_y: int = 374


class SegmentationConfig(BaseModel):
    """Parâmetros e pesos calibrados do Segmentador Narrativo (Programação Dinâmica)."""

    min_part_sec: float = Field(default=60.0, ge=15.0, le=300.0)
    target_part_sec: float = Field(default=90.0, ge=20.0, le=300.0)
    max_part_sec: float = Field(default=120.0, ge=30.0, le=600.0)
    w_scene: float = 30.0
    w_silence: float = 22.0
    w_punct: float = 25.0
    w_speaker: float = 10.0
    w_cliffhanger: float = 13.0
    clause_penalty: float = 65.0
    stopword_clause_penalty: float = 90.0
    scene_tolerance_sec: float = 0.25
    fade_tolerance_sec: float = 0.35
    word_guard_epsilon_sec: float = 0.015
    alpha_balance: float = 40.0
    sigma_balance: float = 15.0
    beta_target: float = 15.0
    sigma_target: float = 20.0
    lambda_part_count_reg: float = 0.25
    silent_block_threshold_sec: float = 12.0
    silent_block_grid_sec: float = 2.0

    @model_validator(mode="after")
    def validate_duration_bounds(self) -> "SegmentationConfig":
        if not (self.min_part_sec <= self.target_part_sec <= self.max_part_sec):
            raise ValueError(
                f"Limites inválidos: min ({self.min_part_sec}s) <= target ({self.target_part_sec}s) "
                f"<= max ({self.max_part_sec}s) deve ser satisfeito."
            )
        return self


class VirtualCameraConfig(BaseModel):
    """Parâmetros da Câmera Virtual Frenética 9:16 (100% em movimento + zoom agressivo no rosto)."""

    # Movimento frenético contínuo ativado por padrão
    frenetic_motion: bool = True
    # Fração alvo da largura da tela 9:16 ocupada pelo rosto durante close-ups agressivos (80%)
    face_fill_ratio: float = Field(default=0.80, ge=0.45, le=0.95)
    # Faixa de zoom dinâmico (mínimo >1.0 garante folga vertical para pans cima/baixo constantes)
    frenetic_min_zoom: float = Field(default=1.08, ge=1.0, le=1.60)
    frenetic_max_zoom: float = Field(default=3.20, ge=1.50, le=4.50)
    # Cadência média (em segundos) entre transições abruptas de zoom/pan frenético
    frenetic_beat_sec: float = Field(default=1.35, ge=0.50, le=3.50)
    # Amplitudes de varredura direcional (esquerda<->direita e cima<->baixo)
    frenetic_pan_x_amp: float = Field(default=0.24, ge=0.04, le=0.45)
    frenetic_pan_y_amp: float = Field(default=0.18, ge=0.04, le=0.40)

    # Resposta ultra-rápida para troca de falante e perseguição facial
    deadzone_ratio: float = Field(default=0.015, ge=0.0, le=0.25)
    gmc_deadzone_ratio: float = Field(default=0.03, ge=0.0, le=0.30)
    gmc_pan_threshold_px_per_frame: float = Field(default=2.5, ge=0.5, le=20.0)
    lead_room_ratio: float = Field(default=0.04, ge=0.0, le=0.15)
    min_hold_sec: float = Field(default=0.55, ge=0.15, le=5.0)
    confirm_window_sec: float = Field(default=0.15, ge=0.05, le=2.0)
    score_margin: float = Field(default=0.16, ge=0.05, le=0.60)
    score_ratio_min: float = Field(default=1.20, ge=1.02, le=3.0)
    pan_distance_threshold_ratio: float = Field(default=0.55, ge=0.15, le=1.20)
    pan_max_speed_ratio: float = Field(default=1.80, ge=0.15, le=4.00)
    pan_min_sec: float = Field(default=0.16, ge=0.08, le=1.5)
    pan_max_sec: float = Field(default=0.36, ge=0.15, le=2.5)
    eye_line_target_ratio: float = Field(default=0.38, ge=0.20, le=0.55)
    eye_line_min_ratio: float = Field(default=0.28, ge=0.15, le=0.45)
    eye_line_max_ratio: float = Field(default=0.46, ge=0.25, le=0.60)
    kalman_q_ratio: float = Field(default=0.85, ge=0.02, le=3.0)
    kalman_r_ratio: float = Field(default=0.015, ge=0.002, le=0.5)
    asd_window_sec: float = Field(default=0.40, ge=0.20, le=1.0)
    min_face_area_ratio: float = Field(default=0.0035, ge=0.0005, le=0.05)
    min_face_relative_ratio: float = Field(default=0.25, ge=0.05, le=0.80)
    short_scene_freeze_sec: float = Field(default=0.0, ge=0.0, le=3.0)
    enable_split_screen: bool = False
    fallback_no_face: FallbackNoFaceMode = FallbackNoFaceMode.SALIENCY_CENTER


class SequenceBadgeConfig(BaseModel):
    """Configuração do selo 'PARTE k/N' idêntico ao preview (sempre nos 5 primeiros segundos)."""

    enabled: bool = True
    duration_sec: float = Field(default=5.0, ge=5.0, le=5.0)
    font_name: str = "Plus Jakarta Sans"
    font_filename: str = "PlusJakartaSans-Bold.ttf"
    fade_in_sec: float = Field(default=0.18, ge=0.0, le=1.0)
    fade_out_sec: float = Field(default=0.35, ge=0.0, le=1.5)
    safe_zones: SafeZoneSpec = Field(default_factory=SafeZoneSpec)


class RenderConfig(BaseModel):
    """Parâmetros de codificação TikTok-Ready (H.264 + AAC + EBU R128 2-pass)."""

    output_width: int = 1080
    output_height: int = 1920
    crf_cpu: int = Field(default=18, ge=14, le=28)
    cpu_preset: Literal["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow"] = "medium"
    cq_nvenc: int = Field(default=19, ge=14, le=30)
    nvenc_preset: Literal["p1", "p2", "p3", "p4", "p5", "p6", "p7"] = "p6"
    videotoolbox_q: int = Field(default=68, ge=40, le=90)
    video_bitrate: str = "8M"
    video_maxrate: str = "12M"
    video_bufsize: str = "16M"
    audio_bitrate: str = "192k"
    audio_sample_rate: int = 48000
    loudnorm_i: float = -14.0
    loudnorm_tp: float = -1.0
    loudnorm_lra: float = 11.0
    min_free_disk_gb: float = 2.0


class JobConfig(BaseModel):
    """Configuração completa de um job de processamento."""

    model_config = ConfigDict(extra="ignore")

    speed_mode: SpeedMode = SpeedMode.QUALITY
    language: str = "pt"
    enable_vocal_separation: bool = False
    segmentation: SegmentationConfig = Field(default_factory=SegmentationConfig)
    camera: VirtualCameraConfig = Field(default_factory=VirtualCameraConfig)
    badge: SequenceBadgeConfig = Field(default_factory=SequenceBadgeConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
    manual_cut_points_sec: list[float] | None = None

    @model_validator(mode="after")
    def validate_manual_cuts(self) -> "JobConfig":
        if self.manual_cut_points_sec is not None:
            cleaned = sorted(set(round(float(x), 3) for x in self.manual_cut_points_sec if x > 0))
            self.manual_cut_points_sec = cleaned
        return self


class HardwareProfile(BaseModel):
    """Perfil de hardware detectado automaticamente no host local."""

    accelerator: AcceleratorType
    device_name: str
    cpu_count: int
    ram_gb: float
    vram_gb: float | None = None
    asr_model: str
    asr_compute_type: str
    asr_beam_size: int
    video_encoder: str
    available_encoders: list[str]
    ffmpeg_path: str
    ffprobe_path: str
    face_sample_stride: int
    max_parallel_renders: int


class AppSettings(BaseSettings):
    """Configurações globais do backend (variáveis NOVELACUT_*)."""

    model_config = SettingsConfigDict(env_prefix="NOVELACUT_", env_file=".env", extra="ignore")

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    jobs_dir: Path | None = None
    models_cache_dir: Path | None = None
    fonts_dir: Path | None = None
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    host: str = "0.0.0.0"
    port: int = 8000
    gc_keep_work_video_hours: int = 72
    max_upload_size_gb: float = 8.0

    def resolved_jobs_dir(self) -> Path:
        path = self.jobs_dir or (self.project_root / "jobs")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def resolved_models_dir(self) -> Path:
        path = self.models_cache_dir or (self.project_root / "models_cache")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def resolved_fonts_dir(self) -> Path:
        path = self.fonts_dir or (self.project_root / "assets" / "fonts")
        path.mkdir(parents=True, exist_ok=True)
        return path


def _query_ffmpeg_encoders(ffmpeg_path: str) -> list[str]:
    try:
        proc = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        output = proc.stdout + "\n" + proc.stderr
    except (OSError, subprocess.SubprocessError):
        return []

    candidates = ["h264_nvenc", "h264_videotoolbox", "h264_qsv", "h264_vaapi", "libx264"]
    return [enc for enc in candidates if f" {enc} " in output or f"\t{enc}" in output or f" {enc}\n" in output]


def _test_hw_encoder_usable(ffmpeg_path: str, encoder: str) -> bool:
    try:
        proc = subprocess.run(
            [
                ffmpeg_path, "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.1",
                "-frames:v", "1", "-c:v", encoder, "-pix_fmt", "yuv420p", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _detect_cuda_info() -> tuple[bool, str | None, float | None]:
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return True, str(props.name), round(props.total_memory / (1024**3), 2)
    except Exception:
        pass

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                gpu_name = parts[0]
                vram_gb = round(float(parts[1]) / 1024.0, 2) if len(parts) > 1 else None
                ct2_cuda = False
                try:
                    import ctranslate2  # type: ignore

                    ct2_cuda = ctranslate2.get_cuda_device_count() > 0
                except Exception:
                    ct2_cuda = False
                if ct2_cuda:
                    return True, gpu_name, vram_gb
        except (OSError, ValueError, subprocess.SubprocessError):
            pass

    return False, None, None


def detect_hardware_profile(
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    speed_mode: SpeedMode = SpeedMode.QUALITY,
) -> HardwareProfile:
    """Detecta automaticamente o melhor perfil de execução (CUDA / Apple MPS / CPU)."""
    ffmpeg_path = shutil.which(ffmpeg_bin) or ffmpeg_bin
    ffprobe_path = shutil.which(ffprobe_bin) or ffprobe_bin
    cpu_count = os.cpu_count() or 4
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 2)
    available_encoders = _query_ffmpeg_encoders(ffmpeg_path) if shutil.which(ffmpeg_bin) else []

    has_cuda, gpu_name, vram_gb = _detect_cuda_info()
    is_apple_silicon = platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}

    if has_cuda:
        accelerator = AcceleratorType.CUDA
        device_name = gpu_name or "NVIDIA CUDA GPU"
        high_vram = (vram_gb or 0.0) >= 7.5
        if speed_mode == SpeedMode.FAST:
            asr_model, asr_compute_type, asr_beam_size, face_stride = (
                ("medium" if high_vram else "small"),
                ("float16" if high_vram else "int8_float16"),
                2,
                5,
            )
        else:
            asr_model, asr_compute_type, asr_beam_size, face_stride = (
                ("large-v3-turbo" if high_vram else "medium"),
                ("float16" if high_vram else "int8_float16"),
                (5 if high_vram else 3),
                3,
            )
        if "h264_nvenc" in available_encoders and _test_hw_encoder_usable(ffmpeg_path, "h264_nvenc"):
            video_encoder, max_parallel = "h264_nvenc", (2 if high_vram else 1)
        else:
            video_encoder, max_parallel = "libx264", 1
    elif is_apple_silicon:
        accelerator = AcceleratorType.MPS
        device_name = f"Apple Silicon ({platform.machine()})"
        asr_model = "small" if speed_mode == SpeedMode.FAST else "medium"
        asr_compute_type = "int8"
        asr_beam_size = 2 if speed_mode == SpeedMode.FAST else 4
        face_stride = 2 if speed_mode == SpeedMode.FAST else 1
        if "h264_videotoolbox" in available_encoders and _test_hw_encoder_usable(ffmpeg_path, "h264_videotoolbox"):
            video_encoder, max_parallel = "h264_videotoolbox", 2
        else:
            video_encoder, max_parallel = "libx264", 1
    else:
        accelerator = AcceleratorType.CPU
        device_name = platform.processor() or f"CPU ({cpu_count} threads)"
        if speed_mode == SpeedMode.FAST:
            asr_model, asr_beam_size, face_stride = "small", 2, 3
        else:
            asr_model = "medium" if (cpu_count >= 12 and ram_gb >= 14.0) else "small"
            asr_beam_size, face_stride = 4, 2
        asr_compute_type, video_encoder, max_parallel = "int8", "libx264", 1

    return HardwareProfile(
        accelerator=accelerator,
        device_name=device_name,
        cpu_count=cpu_count,
        ram_gb=ram_gb,
        vram_gb=vram_gb,
        asr_model=asr_model,
        asr_compute_type=asr_compute_type,
        asr_beam_size=asr_beam_size,
        video_encoder=video_encoder,
        available_encoders=available_encoders,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        face_sample_stride=face_stride,
        max_parallel_renders=max_parallel,
    )
