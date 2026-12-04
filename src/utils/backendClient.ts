import type {
  BackendHealthResponse,
  BackendJobStatus,
  FreneticCameraSettings,
  SegmentationBounds,
} from '../types/studio';
import { SEQUENCE_BADGE_DURATION_SEC } from './freneticCamera';
import { validateServerUrl } from './segmentation';

function buildTunnelHeaders(normalizedUrl: string): Record<string, string> | undefined {
  if (normalizedUrl.toLowerCase().includes('ngrok')) {
    return { 'ngrok-skip-browser-warning': 'true' };
  }
  return undefined;
}

export async function checkBackendHealth(rawUrl: string): Promise<BackendHealthResponse> {
  const { valid, normalized, error } = validateServerUrl(rawUrl);
  if (!valid) {
    throw new Error(error || 'URL do servidor inválida.');
  }

  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 20000);
  try {
    const res = await fetch(`${normalized}/health`, {
      method: 'GET',
      mode: 'cors',
      cache: 'no-store',
      headers: buildTunnelHeaders(normalized),
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new Error(`Servidor respondeu com HTTP ${res.status}.`);
    }
    return (await res.json()) as BackendHealthResponse;
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error('Tempo limite ao contatar /health (20s). Tente clicar em Testar /health novamente.');
    }
    if (err instanceof TypeError) {
      throw new Error(
        'Não foi possível conectar ao túnel (Failed to fetch). Aguarde 10 segundos para o link do Colab propagar e clique novamente, ou abra o app publicado na Vercel.'
      );
    }
    throw err instanceof Error ? err : new Error('Não foi possível conectar ao servidor Python.');
  } finally {
    clearTimeout(timeout);
  }
}

export interface StartBackendJobParams {
  serverUrl: string;
  file: File;
  bounds: SegmentationBounds;
  cameraSettings: FreneticCameraSettings;
  manualCutPointsSec?: number[] | null;
  speedMode: 'fast' | 'quality';
  enableSplitScreen: boolean;
}

export async function startBackendJob(params: StartBackendJobParams): Promise<{ job_id: string }> {
  const { valid, normalized, error } = validateServerUrl(params.serverUrl);
  if (!valid) {
    throw new Error(error || 'URL do servidor inválida.');
  }

  const configPayload = {
    speed_mode: params.speedMode,
    language: 'pt',
    segmentation: {
      min_part_sec: params.bounds.minSec,
      target_part_sec: params.bounds.targetSec,
      max_part_sec: params.bounds.maxSec,
    },
    camera: {
      frenetic_motion: params.cameraSettings.freneticMotion,
      face_fill_ratio: params.cameraSettings.faceFillRatio,
      frenetic_min_zoom: params.cameraSettings.minZoom,
      frenetic_max_zoom: params.cameraSettings.maxZoom,
      frenetic_beat_sec: params.cameraSettings.beatSec,
      frenetic_pan_x_amp: params.cameraSettings.panXAmp,
      frenetic_pan_y_amp: params.cameraSettings.panYAmp,
      enable_split_screen: params.enableSplitScreen,
    },
    badge: {
      enabled: true,
      duration_sec: SEQUENCE_BADGE_DURATION_SEC,
    },
    manual_cut_points_sec:
      params.manualCutPointsSec && params.manualCutPointsSec.length > 0
        ? params.manualCutPointsSec
        : null,
  };

  const form = new FormData();
  form.append('file', params.file);
  form.append('config_json', JSON.stringify(configPayload));
  form.append('stop_before_render', 'false');

  const res = await fetch(`${normalized}/jobs`, {
    method: 'POST',
    mode: 'cors',
    headers: buildTunnelHeaders(normalized),
    body: form,
  });
  if (!res.ok) {
    let detail = `Erro HTTP ${res.status} ao criar job.`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return (await res.json()) as { job_id: string };
}

export async function fetchBackendJobStatus(
  serverUrl: string,
  jobId: string
): Promise<BackendJobStatus> {
  const { valid, normalized, error } = validateServerUrl(serverUrl);
  if (!valid) throw new Error(error || 'URL inválida.');

  const res = await fetch(`${normalized}/jobs/${encodeURIComponent(jobId)}/status`, {
    method: 'GET',
    mode: 'cors',
    cache: 'no-store',
    headers: buildTunnelHeaders(normalized),
  });
  if (!res.ok) {
    throw new Error(`Falha ao consultar status do job (${res.status}).`);
  }
  return (await res.json()) as BackendJobStatus;
}

export async function cancelBackendJob(serverUrl: string, jobId: string): Promise<void> {
  const { valid, normalized } = validateServerUrl(serverUrl);
  if (!valid) return;
  await fetch(`${normalized}/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
    mode: 'cors',
    headers: buildTunnelHeaders(normalized),
  });
}

export function resolveBackendAssetUrl(serverUrl: string, relativePath: string): string {
  const { valid, normalized } = validateServerUrl(serverUrl);
  if (!valid) return '#';
  const cleanRel = relativePath.startsWith('/') ? relativePath : `/${relativePath}`;
  return `${normalized}${cleanRel}`;
}
