import type { FreneticCameraSettings } from '../types/studio';

/**
 * Constantes compartilhadas do selo "PARTE k/N" (idênticas ao backend Python):
 * - Posição proporcionalmente mais alinhada ao meio horizontal (14.5%) e vertical (19.5%)
 * - Duração fixa sempre nos 5 primeiros segundos de cada parte
 */
export const SEQUENCE_BADGE_LEFT_PCT = 14.5;
export const SEQUENCE_BADGE_TOP_PCT = 19.5;
export const SEQUENCE_BADGE_DURATION_SEC = 5.0;
export const SEQUENCE_BADGE_FADE_IN_SEC = 0.18;
export const SEQUENCE_BADGE_FADE_OUT_SEC = 0.35;

export const DEFAULT_FRENETIC_CAMERA_SETTINGS: FreneticCameraSettings = {
  freneticMotion: true,
  faceFillRatio: 0.80,
  minZoom: 1.08,
  maxZoom: 3.20,
  beatSec: 1.35,
  panXAmp: 0.24,
  panYAmp: 0.18,
};

// Razão base da largura 9:16 dentro de um quadro 16:9: (9/16) / (16/9) = 81/256 ≈ 0.3164
export const BASE_CROP_WIDTH_RATIO_IN_16_9 = 81 / 256;

const BEAT_WEIGHTS = [0.85, 0.72, 1.05, 0.78, 0.92, 0.68, 1.10, 0.80] as const;

const BEAT_LABELS = [
  'Slam Rosto 80%',
  'Recuo Brusco + Dir → Esq',
  'Zoom Aproximando + Esq → Dir',
  'Duplo Punch Rosto 80%',
  'Zoom Afastando + Dir → Esq',
  'Slam Rosto + Baixo → Cima',
  'Zig-Zag Pan + Pump Zoom',
  'Close-Up Extremo → Recuo',
] as const;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function easeOutCubic(u: number): number {
  const c = clamp(u, 0, 1);
  const inv = 1 - c;
  return 1 - inv * inv * inv;
}

function easeInOutCubic(u: number): number {
  const c = clamp(u, 0, 1);
  return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
}

function snapCurve(u: number, snapFraction = 0.14): number {
  if (u <= 0) return 0;
  if (u >= snapFraction) return 1;
  return easeOutCubic(u / Math.max(1e-4, snapFraction));
}

export function resolveBeatPhase(tSec: number, beatSec: number): { beatIdx: number; u: number } {
  const safeT = Math.max(0, Number.isFinite(tSec) ? tSec : 0);
  const durations = BEAT_WEIGHTS.map((w) => Math.max(0.35, beatSec * w));
  const cycleLen = durations.reduce((a, b) => a + b, 0);
  const localT = safeT % cycleLen;
  let acc = 0;
  for (let idx = 0; idx < durations.length; idx++) {
    const dur = durations[idx];
    if (localT < acc + dur || idx === durations.length - 1) {
      const u = clamp((localT - acc) / Math.max(1e-4, dur), 0, 0.9999);
      return { beatIdx: idx, u };
    }
    acc += dur;
  }
  return { beatIdx: 0, u: 0 };
}

export interface FreneticMotionSample {
  zoom: number;
  panXNorm: number; // -1..1
  panYNorm: number; // -1..1
  beatIdx: number;
  beatLabel: string;
}

/**
 * Espelho exato de `evaluate_frenetic_motion` do motor Python:
 * movimento 100% contínuo com zoom agressivo no rosto (~80% da tela),
 * recuos bruscos, viradas direita<->esquerda e inclinações cima<->baixo.
 */
export function evaluateFreneticMotion(
  tSec: number,
  faceWidthRatioIn16_9: number | null,
  settings: FreneticCameraSettings = DEFAULT_FRENETIC_CAMERA_SETTINGS
): FreneticMotionSample {
  const minZ = Math.max(1.0, settings.minZoom);
  const maxZ = Math.max(minZ + 0.4, settings.maxZoom);

  let faceZoom: number;
  if (faceWidthRatioIn16_9 !== null && faceWidthRatioIn16_9 > 0.01) {
    // cropWidthRatio alvo = faceWidthRatio / faceFillRatio => zoom = baseCropW / targetCropW
    const targetCropWRatio = faceWidthRatioIn16_9 / clamp(settings.faceFillRatio, 0.35, 0.95);
    const rawFaceZoom = BASE_CROP_WIDTH_RATIO_IN_16_9 / Math.max(0.01, targetCropWRatio);
    faceZoom = clamp(rawFaceZoom, Math.min(maxZ, Math.max(minZ + 0.65, 1.85)), maxZ);
  } else {
    faceZoom = Math.min(maxZ, Math.max(minZ + 0.95, 2.25));
  }

  const midZoom = minZ + (faceZoom - minZ) * 0.45;
  const { beatIdx, u } = resolveBeatPhase(tSec, settings.beatSec);

  let baseZoom = minZ;
  let panX = 0;
  let panY = 0;

  if (beatIdx === 0) {
    const snap = snapCurve(u, 0.12);
    baseZoom = minZ + (faceZoom - minZ) * snap + 0.14 * u;
    panX = -0.75 + 1.5 * easeInOutCubic(u);
    panY = -0.55 + 1.1 * u;
  } else if (beatIdx === 1) {
    const snap = snapCurve(u, 0.14);
    baseZoom = faceZoom - (faceZoom - minZ) * snap - 0.04 * Math.sin(Math.PI * u);
    panX = 0.95 - 1.9 * easeOutCubic(u);
    panY = -0.85 + 1.7 * easeInOutCubic(u);
  } else if (beatIdx === 2) {
    const ramp = easeInOutCubic(u);
    baseZoom = minZ + (faceZoom - minZ) * ramp;
    panX = -0.9 + 1.8 * ramp;
    panY = 0.8 - 1.55 * ramp;
  } else if (beatIdx === 3) {
    if (u < 0.42) {
      const u1 = u / 0.42;
      const s = snapCurve(u1, 0.25);
      baseZoom = faceZoom - (faceZoom - midZoom) * s;
      panX = 0.6 - 1.1 * u1;
      panY = -0.45 + 0.9 * u1;
    } else {
      const u2 = (u - 0.42) / 0.58;
      const s = snapCurve(u2, 0.18);
      baseZoom = midZoom + (Math.min(maxZ, faceZoom * 1.06) - midZoom) * s;
      panX = -0.5 + 1.05 * u2;
      panY = 0.45 - 0.95 * u2;
    }
  } else if (beatIdx === 4) {
    const ramp = easeOutCubic(u);
    baseZoom = faceZoom - (faceZoom - minZ) * ramp;
    panX = 0.85 - 1.75 * ramp;
    panY = -0.75 + 1.55 * ramp;
  } else if (beatIdx === 5) {
    const snap = snapCurve(u, 0.12);
    baseZoom = minZ + (faceZoom - minZ) * snap + 0.1 * Math.sin(Math.PI * u);
    panX = -0.65 * Math.cos(Math.PI * u);
    panY = 0.9 - 1.8 * easeInOutCubic(u);
  } else if (beatIdx === 6) {
    const pulse = 0.5 - 0.5 * Math.cos(2 * Math.PI * u);
    baseZoom = minZ + (faceZoom - minZ) * (0.25 + 0.65 * pulse);
    panX = Math.sin(2 * Math.PI * u) * 0.95;
    panY = Math.cos(2 * Math.PI * u) * 0.8;
  } else {
    if (u < 0.72) {
      const u1 = u / 0.72;
      const s = snapCurve(u1, 0.16);
      baseZoom = midZoom + (Math.min(maxZ, faceZoom * 1.08) - midZoom) * s;
      panX = 0.7 - 1.35 * u1;
      panY = -0.65 + 1.25 * u1;
    } else {
      const u2 = (u - 0.72) / 0.28;
      const s = snapCurve(u2, 0.45);
      baseZoom = Math.min(maxZ, faceZoom * 1.08) - (faceZoom - minZ) * s;
      panX = -0.65 + 1.3 * u2;
      panY = 0.6 - 1.2 * u2;
    }
  }

  // Camada cinética contínua para zero frames estáticos
  const kineticZoom =
    0.055 * Math.sin(2 * Math.PI * tSec * 1.73) + 0.03 * Math.cos(2 * Math.PI * tSec * 3.11);
  const kineticX =
    0.12 * Math.sin(2 * Math.PI * tSec * 1.37) + 0.07 * Math.sin(2 * Math.PI * tSec * 2.83);
  const kineticY =
    0.12 * Math.cos(2 * Math.PI * tSec * 1.61) + 0.06 * Math.sin(2 * Math.PI * tSec * 2.47);

  return {
    zoom: clamp(baseZoom + kineticZoom, minZ, maxZ),
    panXNorm: clamp(panX + kineticX, -1, 1),
    panYNorm: clamp(panY + kineticY, -1, 1),
    beatIdx,
    beatLabel: BEAT_LABELS[beatIdx],
  };
}

export interface FreneticViewportFrame {
  zoom: number;
  cropWidthRatio: number; // fração da largura 16:9
  cropHeightRatio: number; // fração da altura 16:9
  centerXRatio: number; // 0..1 no quadro 16:9
  centerYRatio: number; // 0..1 no quadro 16:9
  leftRatio: number; // 0..1
  topRatio: number; // 0..1
  beatLabel: string;
}

export function computeFreneticViewportFrame(params: {
  tSec: number;
  anchorXRatio: number;
  anchorYRatio: number;
  faceWidthRatioIn16_9: number | null;
  settings?: FreneticCameraSettings;
}): FreneticViewportFrame {
  const settings = params.settings ?? DEFAULT_FRENETIC_CAMERA_SETTINGS;
  const sample = evaluateFreneticMotion(params.tSec, params.faceWidthRatioIn16_9, settings);

  const cropHeightRatio = clamp(1 / sample.zoom, 0.26, 1.0);
  const cropWidthRatio = clamp(BASE_CROP_WIDTH_RATIO_IN_16_9 * cropHeightRatio, 0.08, 1.0);

  let targetX = params.anchorXRatio;
  let targetY = params.anchorYRatio;

  if (params.faceWidthRatioIn16_9 !== null && params.faceWidthRatioIn16_9 > 0.01) {
    const faceOccupancy = Math.min(1, params.faceWidthRatioIn16_9 / Math.max(0.01, cropWidthRatio));
    const lateralGuard = Math.max(0.18, 1 - faceOccupancy * 0.82);
    targetX += sample.panXNorm * cropWidthRatio * settings.panXAmp * lateralGuard;
    // Em close-up forte mantém o rosto centralizado verticalmente enquanto oscila cima<->baixo
    const verticalBias = 0.06 * (1 - faceOccupancy);
    targetY += verticalBias + sample.panYNorm * cropHeightRatio * settings.panYAmp * Math.max(0.32, lateralGuard);
  } else {
    const availX = Math.max(cropWidthRatio * settings.panXAmp, (1 - cropWidthRatio) * 0.44);
    const availY = Math.max(cropHeightRatio * settings.panYAmp, (1 - cropHeightRatio) * 0.44);
    targetX += sample.panXNorm * availX;
    targetY += sample.panYNorm * availY;
  }

  const centerXRatio = clamp(targetX, cropWidthRatio / 2, 1 - cropWidthRatio / 2);
  const centerYRatio = clamp(targetY, cropHeightRatio / 2, 1 - cropHeightRatio / 2);

  return {
    zoom: sample.zoom,
    cropWidthRatio,
    cropHeightRatio,
    centerXRatio,
    centerYRatio,
    leftRatio: centerXRatio - cropWidthRatio / 2,
    topRatio: centerYRatio - cropHeightRatio / 2,
    beatLabel: sample.beatLabel,
  };
}

/**
 * Opacidade do selo "PARTE k/N" — SEMPRE nos 5 primeiros segundos de cada parte.
 */
export function computeSequenceBadgeOpacity(
  partRelSec: number,
  partDurationSec: number,
  maxOpacity = 0.95
): number {
  const effectiveDuration = Math.min(SEQUENCE_BADGE_DURATION_SEC, Math.max(0, partDurationSec));
  if (partRelSec < 0 || partRelSec >= effectiveDuration || effectiveDuration <= 0) {
    return 0;
  }
  let factor = 1;
  if (partRelSec < SEQUENCE_BADGE_FADE_IN_SEC) {
    factor = Math.min(factor, partRelSec / SEQUENCE_BADGE_FADE_IN_SEC);
  }
  const remaining = effectiveDuration - partRelSec;
  if (remaining < SEQUENCE_BADGE_FADE_OUT_SEC) {
    factor = Math.min(factor, remaining / SEQUENCE_BADGE_FADE_OUT_SEC);
  }
  return clamp(maxOpacity * factor, 0, maxOpacity);
}
