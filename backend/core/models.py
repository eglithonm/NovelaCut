"""Contratos de dados Pydantic v2 para todos os 8 artefatos JSON da pipeline DAG."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from core.config import HardwareProfile, JobConfig


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    AWAITING_REVIEW = "awaiting_review"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StageRecord(BaseModel):
    status: StageStatus = StageStatus.PENDING
    config_hash: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    duration_sec: float | None = None
    progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    eta_sec: float | None = None
    message: str = ""
    artifact: str | None = None


class JobState(BaseModel):
    schema_version: str = "1.0"
    job_id: str
    input_sha256: str
    source_filename: str
    status: JobStatus = JobStatus.QUEUED
    hardware_profile: HardwareProfile
    config: JobConfig
    stages: dict[str, StageRecord] = Field(default_factory=dict)
    overall_progress_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    overall_eta_sec: float | None = None
    error: dict[str, Any] | None = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class ActiveCropBox(BaseModel):
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)

    @field_validator("w", "h")
    @classmethod
    def ensure_even(cls, v: int) -> int:
        if v % 2 != 0:
            raise ValueError(f"Dimensão da área ativa deve ser par para yuv420p (recebido: {v}).")
        return v


class VideoStreamInfo(BaseModel):
    codec: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    sar: str = "1:1"
    dar: str = "16:9"
    pix_fmt: str = "yuv420p"
    color_space: str = "bt709"
    r_frame_rate: str
    avg_frame_rate: str
    is_vfr: bool
    vfr_jitter_ratio: float = Field(ge=0.0)
    rotation_deg: int = 0


class AudioStreamInfo(BaseModel):
    has_audio: bool = True
    codec: str = "none"
    sample_rate: int = Field(default=48000, ge=8000)
    channels: int = Field(default=2, ge=1)
    channel_layout: str = "stereo"
    integrated_lufs_raw: float | None = None
    true_peak_dbtp_raw: float | None = None


class SourceMediaInfo(BaseModel):
    container: str
    duration_sec: float = Field(gt=0.0)
    file_size_bytes: int = Field(gt=0)
    video_stream: VideoStreamInfo
    audio_stream: AudioStreamInfo


class WorkVideoInfo(BaseModel):
    path: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps_num: int = Field(gt=0)
    fps_den: int = Field(gt=0)
    fps_float: float = Field(gt=0.0)
    total_frames: int = Field(gt=0)
    duration_sec: float = Field(gt=0.0)

    @field_validator("width", "height")
    @classmethod
    def ensure_even_work(cls, v: int) -> int:
        if v % 2 != 0:
            raise ValueError(f"Dimensão do vídeo de trabalho deve ser par (recebido: {v}).")
        return v


class VerticalCropGeometry(BaseModel):
    crop_w: int = Field(gt=0)
    crop_h: int = Field(gt=0)
    target_out_w: int = 1080
    target_out_h: int = 1920
    upscale_factor: float = Field(gt=0.0)
    is_already_vertical: bool = False
    quality_warning: str | None = None

    @field_validator("crop_w", "crop_h", "target_out_w", "target_out_h")
    @classmethod
    def ensure_even_crop(cls, v: int) -> int:
        if v % 2 != 0:
            raise ValueError(f"Geometria vertical deve ter dimensões pares (recebido: {v}).")
        return v


class SanitizationInfo(BaseModel):
    letterbox_detected: bool
    active_crop_box: ActiveCropBox
    cfr_normalized: bool
    work_video: WorkVideoInfo
    vertical_crop_geometry: VerticalCropGeometry
    audio_analysis_wav: str
    audio_master_flac: str


class MediaMetadata(BaseModel):
    schema_version: str = "1.0"
    source: SourceMediaInfo
    sanitization: SanitizationInfo


class BoundaryType(str, Enum):
    VIDEO_START = "video_start"
    VIDEO_END = "video_end"
    HARD_CUT = "hard_cut"
    FADE_TO_BLACK = "fade_to_black"
    FADE_FROM_BLACK = "fade_from_black"
    CROSS_DISSOLVE = "cross_dissolve"


class SceneRecord(BaseModel):
    scene_id: int = Field(ge=0)
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    duration_sec: float = Field(gt=0.0)
    boundary_in_type: BoundaryType = BoundaryType.HARD_CUT
    boundary_out_type: BoundaryType = BoundaryType.HARD_CUT
    transition_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    mean_luma: float = Field(default=64.0, ge=0.0, le=255.0)
    is_black_segment: bool = False

    @model_validator(mode="after")
    def validate_scene_bounds(self) -> "SceneRecord":
        if self.end_frame < self.start_frame:
            raise ValueError(f"Cena {self.scene_id}: end_frame < start_frame.")
        if self.end_sec <= self.start_sec:
            raise ValueError(f"Cena {self.scene_id}: end_sec <= start_sec.")
        return self


class ScenesData(BaseModel):
    schema_version: str = "1.0"
    fps_float: float = Field(gt=0.0)
    total_frames: int = Field(gt=0)
    min_scene_duration_sec: float = Field(default=0.40, gt=0.0)
    scenes: list[SceneRecord] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_contiguous_scenes(self) -> "ScenesData":
        if self.scenes[0].start_frame != 0:
            raise ValueError("Primeira cena deve começar no frame 0.")
        for idx in range(len(self.scenes) - 1):
            if self.scenes[idx].end_frame + 1 != self.scenes[idx + 1].start_frame:
                raise ValueError("Lacuna ou sobreposição entre cenas adjacentes.")
        if self.scenes[-1].end_frame != self.total_frames - 1:
            raise ValueError("Última cena não alcança total_frames - 1.")
        return self


class VadInterval(BaseModel):
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    mean_prob: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_bounds(self) -> "VadInterval":
        if self.end_sec <= self.start_sec:
            raise ValueError("VadInterval inválido.")
        return self


class WordTimestamp(BaseModel):
    word_id: int = Field(ge=0)
    text: str = Field(min_length=1)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    prob: float = Field(default=1.0, ge=0.0, le=1.0)
    aligned: bool = True

    @model_validator(mode="after")
    def validate_ms(self) -> "WordTimestamp":
        if self.end_ms < self.start_ms:
            raise ValueError(f"WordTimestamp inválido ({self.text}).")
        return self

    @property
    def start_sec(self) -> float:
        return self.start_ms / 1000.0

    @property
    def end_sec(self) -> float:
        return self.end_ms / 1000.0


class Utterance(BaseModel):
    utterance_id: int = Field(ge=0)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    text: str
    end_punctuation: str = ""
    avg_logprob: float = -0.3
    rms_energy_db: float = -24.0
    pitch_rise_end: bool = False
    words: list[WordTimestamp] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_utterance(self) -> "Utterance":
        if self.end_sec < self.start_sec:
            raise ValueError(f"Utterance {self.utterance_id}: end_sec < start_sec.")
        return self


class TranscriptData(BaseModel):
    schema_version: str = "1.0"
    language: str = "pt"
    language_probability: float = Field(default=1.0, ge=0.0, le=1.0)
    vocal_separation_used: bool = False
    estimated_vocal_snr_db: float = 10.0
    vad_intervals: list[VadInterval] = Field(default_factory=list)
    utterances: list[Utterance] = Field(default_factory=list)

    def all_words(self) -> list[WordTimestamp]:
        words: list[WordTimestamp] = []
        for utt in self.utterances:
            words.extend(utt.words)
        return words


class FaceObservation(BaseModel):
    frame_idx: int = Field(ge=0)
    bbox: tuple[int, int, int, int]
    det_conf: float = Field(ge=0.0, le=1.0)
    eye_center_px: tuple[float, float]
    interocular_px: float = Field(ge=0.0)
    yaw_deg_est: float = 0.0
    mar_norm: float = Field(ge=0.0)
    mar_var_400ms: float = Field(ge=0.0)
    vad_active: bool = False
    asd_score: float = Field(ge=0.0, le=1.0)


class FaceTrack(BaseModel):
    track_id: str
    first_frame: int = Field(ge=0)
    last_frame: int = Field(ge=0)
    mean_face_area_ratio: float = Field(ge=0.0, le=1.0)
    is_background_extra: bool = False
    observations: list[FaceObservation] = Field(default_factory=list)


class FrameActiveSpeaker(BaseModel):
    frame_idx: int = Field(ge=0)
    active_track_id: str | None = None
    top_score: float = Field(default=0.0, ge=0.0, le=1.0)
    runner_up_track_id: str | None = None
    runner_up_score: float = Field(default=0.0, ge=0.0, le=1.0)
    vad_active: bool = False
    gmc_dx: float = 0.0
    saliency_center_x: float | None = None


class SceneTrackingData(BaseModel):
    scene_id: int = Field(ge=0)
    global_motion_median_dx_px: float = 0.0
    tracks: list[FaceTrack] = Field(default_factory=list)
    frame_active_speaker: list[FrameActiveSpeaker] = Field(default_factory=list)


class SpeakerTracksData(BaseModel):
    schema_version: str = "1.0"
    sample_stride: int = Field(ge=1)
    work_width: int = Field(gt=0)
    work_height: int = Field(gt=0)
    scenes_tracking: list[SceneTrackingData] = Field(default_factory=list)


class CameraFSMState(str, Enum):
    SCENE_INIT = "SCENE_INIT"
    LOCKED_SPEAKER = "LOCKED_SPEAKER"
    HOLD_HYSTERESIS = "HOLD_HYSTERESIS"
    SMOOTH_PAN = "SMOOTH_PAN"
    VIRTUAL_HARD_CUT = "VIRTUAL_HARD_CUT"
    FALLBACK_NO_FACE = "FALLBACK_NO_FACE"
    FALLBACK_MULTI = "FALLBACK_MULTI"
    FALLBACK_OFFSCREEN = "FALLBACK_OFFSCREEN"
    SHORT_SCENE_FREEZE = "SHORT_SCENE_FREEZE"
    PASSTHROUGH_VERTICAL = "PASSTHROUGH_VERTICAL"


class RenderMode(str, Enum):
    SINGLE_CROP = "single_crop"
    SPLIT_SCREEN_VERTICAL = "split_screen_vertical"
    PASSTHROUGH_VERTICAL = "passthrough_vertical"


class CameraFrame(BaseModel):
    frame_idx: int = Field(ge=0)
    scene_id: int = Field(ge=0)
    fsm_state: CameraFSMState
    active_track_id: str | None = None
    render_mode: RenderMode = RenderMode.SINGLE_CROP
    crop_x: int = Field(ge=0)
    crop_y: int = Field(ge=0)
    crop_w: int = Field(gt=0)
    crop_h: int = Field(gt=0)
    split_secondary_crop: tuple[int, int, int, int] | None = None

    @field_validator("crop_w", "crop_h")
    @classmethod
    def ensure_even_dimensions(cls, v: int) -> int:
        if v % 2 != 0:
            raise ValueError(f"Crop do frame deve ter dimensões pares (recebido: {v}).")
        return v


class CameraPathData(BaseModel):
    schema_version: str = "1.0"
    work_width: int = Field(gt=0)
    work_height: int = Field(gt=0)
    base_crop_w: int = Field(gt=0)
    base_crop_h: int = Field(gt=0)
    fps_float: float = Field(gt=0.0)
    total_frames: int = Field(gt=0)
    virtual_cuts_frames: list[int] = Field(default_factory=list)
    frames: list[CameraFrame] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_camera_bounds(self) -> "CameraPathData":
        if len(self.frames) != self.total_frames:
            raise ValueError("Contagem de frames divergente em camera_path.json.")
        w, h = self.work_width, self.work_height
        for expected_idx, f in enumerate(self.frames):
            if f.frame_idx != expected_idx:
                raise ValueError(f"Índice fora de ordem: {f.frame_idx} != {expected_idx}.")
            if f.crop_x + f.crop_w > w or f.crop_y + f.crop_h > h:
                raise ValueError(f"Frame {f.frame_idx}: crop excede limites ({w}x{h}).")
            if f.split_secondary_crop is not None:
                sx, sy, sw, sh = f.split_secondary_crop
                if sw <= 0 or sh <= 0 or sw % 2 != 0 or sh % 2 != 0 or sx < 0 or sy < 0 or sx + sw > w or sy + sh > h:
                    raise ValueError(f"Frame {f.frame_idx}: split_secondary_crop inválido.")
        return self


class CutReason(BaseModel):
    cut_score: float = 0.0
    aligned_with_scene_cut: bool = False
    silence_gap_sec: float = 0.0
    end_punctuation: str = ""
    speaker_changed: bool = False
    cliffhanger_detected: bool = False
    manual_override: bool = False
    first_words_preview: str = ""
    last_words_preview: str = ""


class SegmentRecord(BaseModel):
    part_index: int = Field(ge=1)
    total_parts: int = Field(ge=1)
    start_frame: int = Field(ge=0)
    end_frame: int = Field(ge=0)
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    duration_sec: float = Field(gt=0.0)
    cut_reason: CutReason = Field(default_factory=CutReason)
    output_filename: str

    @model_validator(mode="after")
    def validate_segment(self) -> "SegmentRecord":
        if self.end_sec <= self.start_sec or self.end_frame < self.start_frame:
            raise ValueError(f"Segmento inválido na Parte {self.part_index}.")
        return self


class SegmentsConstraints(BaseModel):
    min_sec: float
    target_sec: float
    max_sec: float


class SegmentsData(BaseModel):
    schema_version: str = "1.0"
    total_duration_sec: float = Field(gt=0.0)
    total_frames: int = Field(gt=0)
    constraints: SegmentsConstraints
    dp_total_cost: float = 0.0
    coverage_verified: bool = True
    word_split_violations: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)
    segments: list[SegmentRecord] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_full_coverage(self) -> "SegmentsData":
        if self.segments[0].start_frame != 0 or abs(self.segments[0].start_sec) > 0.002:
            raise ValueError("Parte 1 deve começar no frame 0 / 0.0s.")
        for i in range(len(self.segments) - 1):
            if self.segments[i].end_frame + 1 != self.segments[i + 1].start_frame:
                raise ValueError("Descontinuidade entre segmentos adjacentes.")
        if self.segments[-1].end_frame != self.total_frames - 1:
            raise ValueError("Última parte não alcança total_frames - 1.")
        return self


class VideoSpecSummary(BaseModel):
    resolution: str = "1080x1920"
    aspect_ratio: str = "9:16"
    fps: float
    codec: str = "h264"
    pix_fmt: str = "yuv420p"
    audio_lufs_target: float = -14.0


class PlaylistItem(BaseModel):
    order: int = Field(ge=1)
    part_label: str
    filename: str
    sha256: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    duration_sec: float = Field(gt=0.0)
    file_size_bytes: int = Field(ge=0)
    measured_lufs: float | None = None
    measured_true_peak_dbtp: float | None = None
    suggested_caption_prefix: str
    opening_transcript_snippet: str = ""
    closing_transcript_snippet: str = ""


class PlaylistOrder(BaseModel):
    schema_version: str = "1.0"
    job_id: str
    source_title: str
    created_at: str = Field(default_factory=utc_now_iso)
    total_parts: int = Field(ge=1)
    total_duration_sec: float = Field(gt=0.0)
    zip_filename: str | None = None
    video_spec: VideoSpecSummary
    posting_sequence: list[PlaylistItem] = Field(min_length=1)
