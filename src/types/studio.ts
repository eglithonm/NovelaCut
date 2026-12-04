export type StudioTab = 'studio' | 'parts' | 'server';

export type CameraMode = 'auto_frenetic' | 'manual';

export interface SegmentationBounds {
  minSec: number;
  targetSec: number;
  maxSec: number;
}

export interface FreneticCameraSettings {
  freneticMotion: boolean;
  faceFillRatio: number; // 0.45..0.95 (padrão 0.80 = rosto ocupando 80% da largura 9:16)
  minZoom: number; // padrão 1.08
  maxZoom: number; // padrão 3.20
  beatSec: number; // padrão 1.35s
  panXAmp: number; // padrão 0.24
  panYAmp: number; // padrão 0.18
}

export interface SpeechWord {
  text: string;
  startSec: number;
  endSec: number;
}

export interface DialogueCue {
  id: string;
  startSec: number;
  endSec: number;
  speaker: 'A' | 'B';
  speakerName: string;
  speakerXRatio: number; // 0..1 horizontal position on 16:9 frame
  speakerYRatio: number; // 0..1 vertical face center on 16:9 frame
  faceWidthRatio: number; // face width relative to 16:9 stage width
  text: string;
  endPunctuation: string;
  isSceneCutAfter?: boolean;
  isCliffhanger?: boolean;
  words: SpeechWord[];
}

export interface NarrativePart {
  partIndex: number;
  totalParts: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  outputFilename: string;
  cutScore: number;
  cutReasonLabel: string;
  alignedWithScene: boolean;
  cliffhanger: boolean;
  manualOverride: boolean;
  openingSnippet: string;
  closingSnippet: string;
}

export interface SegmentationResult {
  totalDurationSec: number;
  parts: NarrativePart[];
  cutPointsSec: number[];
  warnings: string[];
  coverageVerified: boolean;
  wordSplitViolations: number;
}

export interface BackendHardwareInfo {
  accelerator: 'cuda' | 'mps' | 'cpu';
  device_name: string;
  cpu_count: number;
  ram_gb: number;
  vram_gb: number | null;
  asr_model: string;
  asr_compute_type: string;
  video_encoder: string;
}

export interface BackendHealthResponse {
  status: 'ok' | 'degraded';
  service: string;
  version: string;
  ffmpeg_available: boolean;
  ffprobe_available: boolean;
  disk_free_gb: number;
  hardware: BackendHardwareInfo;
}

export interface BackendStageStatus {
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled' | 'skipped';
  progress_pct: number;
  eta_sec: number | null;
  duration_sec: number | null;
  message: string;
}

export interface BackendRenderedPart {
  order: number;
  part_label: string;
  filename: string;
  sha256: string;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  file_size_bytes: number;
  measured_lufs: number | null;
  suggested_caption_prefix: string;
  opening_transcript_snippet: string;
  closing_transcript_snippet: string;
  download_url: string;
}

export interface BackendJobStatus {
  job_id: string;
  source_filename: string;
  status: 'queued' | 'running' | 'awaiting_review' | 'completed' | 'failed' | 'cancelled';
  current_stage: string;
  overall_progress_pct: number;
  overall_eta_sec: number | null;
  worker_alive: boolean;
  hardware: BackendHardwareInfo;
  stages: Record<string, BackendStageStatus>;
  error: { error_type?: string; message?: string; stage?: string } | null;
  logs: string[];
  parts: BackendRenderedPart[];
  zip_download_url: string | null;
  updated_at: string;
}
