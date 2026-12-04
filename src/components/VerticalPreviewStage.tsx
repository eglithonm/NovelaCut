import React, { useEffect, useMemo, useRef } from 'react';
import { Pause, Play, RotateCcw, Shield, SlidersHorizontal, Volume2, VolumeX } from 'lucide-react';
import type {
  CameraMode,
  DialogueCue,
  FreneticCameraSettings,
  NarrativePart,
} from '../types/studio';
import { getActiveCueAtTime, getAutoSpeakerAnchorAtTime } from '../utils/demoEpisode';
import {
  BASE_CROP_WIDTH_RATIO_IN_16_9,
  SEQUENCE_BADGE_LEFT_PCT,
  SEQUENCE_BADGE_TOP_PCT,
  computeFreneticViewportFrame,
  computeSequenceBadgeOpacity,
} from '../utils/freneticCamera';
import { formatTimePrecise } from '../utils/segmentation';

interface VerticalPreviewStageProps {
  videoUrl: string | null;
  videoTitle: string;
  durationSec: number;
  currentTimeSec: number;
  isPlaying: boolean;
  isMuted: boolean;
  activePart: NarrativePart;
  cues: DialogueCue[];
  cameraMode: CameraMode;
  cameraSettings: FreneticCameraSettings;
  manualCropXRatio: number; // 0..1
  showSafeZones: boolean;
  onTogglePlay: () => void;
  onToggleMute: () => void;
  onSeek: (timeSec: number) => void;
  onCameraModeChange: (mode: CameraMode) => void;
  onManualCropChange: (ratio: number) => void;
  onToggleSafeZones: () => void;
  onDurationDetected: (durationSec: number, width: number, height: number) => void;
  onTimeUpdateFromVideo: (timeSec: number) => void;
}

export const VerticalPreviewStage: React.FC<VerticalPreviewStageProps> = ({
  videoUrl,
  videoTitle,
  durationSec,
  currentTimeSec,
  isPlaying,
  isMuted,
  activePart,
  cues,
  cameraMode,
  cameraSettings,
  manualCropXRatio,
  showSafeZones,
  onTogglePlay,
  onToggleMute,
  onSeek,
  onCameraModeChange,
  onManualCropChange,
  onToggleSafeZones,
  onDurationDetected,
  onTimeUpdateFromVideo,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const demoCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastExternalSeekRef = useRef<number>(-1);

  const viewportFrame = useMemo(() => {
    if (cameraMode === 'manual') {
      const cropW = BASE_CROP_WIDTH_RATIO_IN_16_9;
      const cropH = 1.0;
      const cx = Math.max(cropW / 2, Math.min(1 - cropW / 2, manualCropXRatio));
      return {
        zoom: 1.0,
        cropWidthRatio: cropW,
        cropHeightRatio: cropH,
        centerXRatio: cx,
        centerYRatio: 0.5,
        leftRatio: cx - cropW / 2,
        topRatio: 0,
        beatLabel: 'Enquadramento Manual',
      };
    }

    const anchor = getAutoSpeakerAnchorAtTime(cues, currentTimeSec);
    return computeFreneticViewportFrame({
      tSec: currentTimeSec,
      anchorXRatio: anchor.xRatio,
      anchorYRatio: anchor.yRatio,
      faceWidthRatioIn16_9: anchor.faceWidthRatio,
      settings: cameraSettings,
    });
  }, [cameraMode, manualCropXRatio, cues, currentTimeSec, cameraSettings]);

  // Percentual horizontal [0..100] para exibição e CSS object-position base
  const panXPct = useMemo(() => {
    const span = Math.max(1e-4, 1 - viewportFrame.cropWidthRatio);
    return Math.max(0, Math.min(100, ((viewportFrame.leftRatio) / span) * 100));
  }, [viewportFrame]);

  // Transformação CSS precisa para vídeos locais 16:9 dentro do container 9:16
  // object-cover renderiza o vídeo com altura = 100% do container e largura = 100% / BASE_CROP_WIDTH_RATIO
  const videoTransformStyle = useMemo(() => {
    const zoom = viewportFrame.zoom;
    // Deslocamento do centro desejado (centerXRatio, centerYRatio) em relação ao centro 0.5
    const videoRelW = 1 / BASE_CROP_WIDTH_RATIO_IN_16_9; // ~3.1605x largura do container 9:16
    const txPct = (0.5 - viewportFrame.centerXRatio) * videoRelW * 100;
    const tyPct = (0.5 - viewportFrame.centerYRatio) * 100;
    return {
      objectPosition: '50% 50%',
      transform: `scale(${zoom.toFixed(4)}) translate(${txPct.toFixed(3)}%, ${tyPct.toFixed(3)}%)`,
      transformOrigin: '50% 50%',
    };
  }, [viewportFrame]);

  // Sync HTMLVideoElement playback & seek when local file is loaded
  useEffect(() => {
    const vid = videoRef.current;
    if (!vid || !videoUrl) return;
    vid.muted = isMuted;
    if (isPlaying) {
      vid.play().catch(() => {
        // Browser autoplay policy may pause until user interacts
      });
    } else {
      vid.pause();
    }
  }, [isPlaying, isMuted, videoUrl]);

  useEffect(() => {
    const vid = videoRef.current;
    if (!vid || !videoUrl) return;
    if (
      Math.abs(vid.currentTime - currentTimeSec) > 0.35 &&
      lastExternalSeekRef.current !== currentTimeSec
    ) {
      lastExternalSeekRef.current = currentTimeSec;
      vid.currentTime = Math.max(0, Math.min(durationSec, currentTimeSec));
    }
  }, [currentTimeSec, durationSec, videoUrl]);

  // Canvas 16:9 -> 9:16 com câmera 100% em movimento frenético e zoom ~80% no rosto
  useEffect(() => {
    if (videoUrl) return;
    const canvas = demoCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;

    // Palco virtual 16:9 completo (altura h, largura stageW = h * 16/9)
    const stageW = h * (16 / 9);
    const stageH = h;

    const cropW = viewportFrame.cropWidthRatio * stageW;
    const cropH = viewportFrame.cropHeightRatio * stageH;
    const cropLeft = Math.max(0, Math.min(stageW - cropW, viewportFrame.leftRatio * stageW));
    const cropTop = Math.max(0, Math.min(stageH - cropH, viewportFrame.topRatio * stageH));

    const scaleX = w / Math.max(1, cropW);
    const scaleY = h / Math.max(1, cropH);

    // Fundo dramático
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, '#1B1622');
    grad.addColorStop(0.5, '#251C29');
    grad.addColorStop(1, '#0F131C');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    ctx.save();
    ctx.scale(scaleX, scaleY);
    ctx.translate(-cropLeft, -cropTop);

    // Arquitetura da mansão e janelas com luz quente
    for (let i = 0; i < 4; i++) {
      const wx = 120 + i * 300;
      const winGrad = ctx.createLinearGradient(wx, 50, wx + 130, 560);
      winGrad.addColorStop(0, 'rgba(245, 158, 11, 0.16)');
      winGrad.addColorStop(1, 'rgba(245, 158, 11, 0.0)');
      ctx.fillStyle = winGrad;
      ctx.fillRect(wx, 50, 140, 520);
      ctx.strokeStyle = 'rgba(255, 224, 178, 0.11)';
      ctx.lineWidth = 2;
      ctx.strokeRect(wx, 50, 140, 320);
    }

    // Piso / mesa em perspectiva
    ctx.fillStyle = 'rgba(11, 14, 20, 0.65)';
    ctx.fillRect(0, stageH * 0.72, stageW, stageH * 0.28);

    const activeCue = getActiveCueAtTime(cues, currentTimeSec);
    const breath = Math.sin(currentTimeSec * 2.1) * 3;

    const drawCharacter = (
      cxRatio: number,
      label: string,
      coatColor: string,
      skinColor: string,
      isSpeaking: boolean
    ) => {
      const cx = cxRatio * stageW;
      const cy = stageH * 0.34 + breath;

      if (isSpeaking) {
        const glow = ctx.createRadialGradient(cx, cy, 20, cx, cy, 170);
        glow.addColorStop(0, 'rgba(245, 158, 11, 0.30)');
        glow.addColorStop(1, 'rgba(245, 158, 11, 0)');
        ctx.fillStyle = glow;
        ctx.beginPath();
        ctx.arc(cx, cy, 170, 0, Math.PI * 2);
        ctx.fill();
      }

      // Ombros / tronco
      ctx.fillStyle = coatColor;
      ctx.beginPath();
      ctx.ellipse(cx, cy + 215, 118, 155, 0, Math.PI, 0, false);
      ctx.fill();

      // Pescoço e rosto (largura 104px -> ocupa ~80% da tela 9:16 durante zoom agressivo!)
      ctx.fillStyle = skinColor;
      ctx.fillRect(cx - 18, cy + 52, 36, 44);
      ctx.beginPath();
      ctx.ellipse(cx, cy, 52, 68, 0, 0, Math.PI * 2);
      ctx.fill();

      // Cabelo
      ctx.fillStyle = '#18141E';
      ctx.beginPath();
      ctx.ellipse(cx, cy - 32, 56, 38, 0, Math.PI, 0, false);
      ctx.fill();

      // Olhos e boca animada
      ctx.fillStyle = '#141720';
      ctx.beginPath();
      ctx.arc(cx - 18, cy - 8, 4.5, 0, Math.PI * 2);
      ctx.arc(cx + 18, cy - 8, 4.5, 0, Math.PI * 2);
      ctx.fill();

      const mouthOpen = isSpeaking ? 5 + Math.abs(Math.sin(currentTimeSec * 13)) * 9 : 2.5;
      ctx.fillStyle = '#5B232A';
      ctx.beginPath();
      ctx.ellipse(cx, cy + 28, 15, mouthOpen, 0, 0, Math.PI * 2);
      ctx.fill();

      // Retículo discreto ASD no rosto ativo
      if (isSpeaking) {
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.78)';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(cx - 56, cy - 72, 112, 144);
        ctx.setLineDash([]);
        ctx.fillStyle = 'rgba(11, 14, 20, 0.80)';
        ctx.fillRect(cx - 56, cy - 94, 112, 20);
        ctx.fillStyle = '#F59E0B';
        ctx.font = '600 10px "JetBrains Mono", monospace';
        ctx.fillText(`ASD · ${label.toUpperCase()}`, cx - 49, cy - 80);
      }
    };

    drawCharacter(0.30, 'Helena', '#3A2338', '#D8A48F', activeCue?.speaker === 'A');
    drawCharacter(0.72, 'Eduardo', '#1E2C3E', '#CFA08B', activeCue?.speaker === 'B');

    ctx.restore();
  }, [videoUrl, viewportFrame, currentTimeSec, cues]);

  const partRelSec = Math.max(0, currentTimeSec - activePart.startSec);
  const badgeOpacity = computeSequenceBadgeOpacity(partRelSec, activePart.durationSec);
  const showSequenceBadge = badgeOpacity > 0.005;

  return (
    <div className="flex flex-col gap-4">
      {/* Main 9:16 Vertical Monitor Frame */}
      <div className="flex flex-col items-center rounded-lg border border-[#263042] bg-[#121722] p-4 sm:p-5">
        <div className="mb-3 flex w-full items-center justify-between gap-2 text-xs text-[#94A3B8]">
          <span className="truncate font-medium text-[#F1F5F9]" title={videoTitle}>
            {videoTitle}
          </span>
          <span className="shrink-0 font-mono tabular-nums text-[#94A3B8]">
            9:16 · 1080×1920
          </span>
        </div>

        {/* 9:16 Phone/TikTok Viewport */}
        <div
          data-testid="vertical-preview-frame"
          className="relative aspect-[9/16] w-full max-w-[260px] overflow-hidden rounded-xl border border-[#334155] bg-[#07090E] shadow-2xl sm:max-w-[268px]"
        >
          {videoUrl ? (
            <video
              ref={videoRef}
              src={videoUrl}
              playsInline
              muted={isMuted}
              onLoadedMetadata={(e) => {
                const el = e.currentTarget;
                if (Number.isFinite(el.duration) && el.duration > 0) {
                  onDurationDetected(el.duration, el.videoWidth || 1920, el.videoHeight || 1080);
                }
              }}
              onTimeUpdate={(e) => {
                onTimeUpdateFromVideo(e.currentTarget.currentTime);
              }}
              className="h-full w-full object-cover will-change-transform"
              style={videoTransformStyle}
            />
          ) : (
            <canvas
              ref={demoCanvasRef}
              width={360}
              height={640}
              className="h-full w-full object-cover"
            />
          )}

          {/* TikTok Safe Zone Overlay (Exact scaled percentages of 1080x1920) */}
          {showSafeZones && (
            <div
              data-testid="tiktok-safezone-overlay"
              className="pointer-events-none absolute inset-0 z-20"
            >
              {/* Top forbidden zone: y <= 220/1920 = 11.46% */}
              <div className="absolute inset-x-0 top-0 h-[11.46%] border-b border-dashed border-[#EF4444]/80 bg-[#EF4444]/15 px-2 pt-1.5">
                <span className="font-mono text-[9px] uppercase tracking-wider text-[#FCA5A5]">
                  Topo UI TikTok (220px)
                </span>
              </div>

              {/* Right interaction bar: x >= 900/1080 (width 16.67%), y >= 680/1920 (top 35.42%) */}
              <div className="absolute right-0 top-[35.42%] bottom-[25%] flex w-[16.67%] items-center justify-center border-l border-t border-dashed border-[#EF4444]/80 bg-[#EF4444]/15">
                <span className="-rotate-90 whitespace-nowrap font-mono text-[9px] uppercase tracking-wider text-[#FCA5A5]">
                  Botões (180px)
                </span>
              </div>

              {/* Bottom caption/description zone: y >= 1440/1920 (height 25%) */}
              <div className="absolute inset-x-0 bottom-0 h-[25%] border-t border-dashed border-[#EF4444]/80 bg-[#EF4444]/15 px-2.5 pt-2">
                <span className="font-mono text-[9px] uppercase tracking-wider text-[#FCA5A5]">
                  Rodapé UI TikTok (480px)
                </span>
              </div>

              {/* Safe green inner frame guide */}
              <div className="absolute left-[5.5%] right-[16.67%] top-[11.46%] bottom-[25%] border border-[#10B981]/50" />
            </div>
          )}

          {/* Sequence Badge — EXACT design replicated in Python renderer, proportionally centered, ALWAYS first 5s */}
          {showSequenceBadge && (
            <div
              data-testid="sequence-badge-overlay"
              style={{
                left: `${SEQUENCE_BADGE_LEFT_PCT}%`,
                top: `${SEQUENCE_BADGE_TOP_PCT}%`,
                opacity: badgeOpacity,
              }}
              className="pointer-events-none absolute z-10 rounded bg-[#0B0E14]/80 px-2 py-0.5 font-display text-[11px] font-bold tracking-wide text-white ring-1 ring-white/15"
            >
              PARTE {activePart.partIndex}/{activePart.totalParts}
            </div>
          )}
        </div>

        {/* Playback Transport Controls */}
        <div className="mt-4 w-full space-y-2.5">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={onTogglePlay}
              aria-label={isPlaying ? 'Pausar prévia' : 'Reproduzir prévia'}
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md bg-[#F59E0B] text-[#0B0E14] transition-colors hover:bg-[#D97706]"
            >
              {isPlaying ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />}
            </button>

            <button
              type="button"
              onClick={() => onSeek(activePart.startSec)}
              aria-label="Voltar ao início da parte"
              className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-[#263042] bg-[#181F2E] text-[#CBD5E1] transition-colors hover:text-white"
            >
              <RotateCcw className="h-4 w-4" />
            </button>

            <input
              type="range"
              aria-label="Linha do tempo do vídeo"
              min={0}
              max={Math.max(1, durationSec)}
              step={0.1}
              value={Math.min(durationSec, currentTimeSec)}
              onChange={(e) => onSeek(Number(e.target.value))}
              className="studio-slider flex-1"
            />

            {videoUrl && (
              <button
                type="button"
                onClick={onToggleMute}
                aria-label={isMuted ? 'Ativar som' : 'Silenciar'}
                className="flex h-9 w-9 shrink-0 items-center justify-center rounded-md border border-[#263042] bg-[#181F2E] text-[#CBD5E1] transition-colors hover:text-white"
              >
                {isMuted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
              </button>
            )}
          </div>

          <div className="flex items-center justify-between font-mono text-xs tabular-nums text-[#94A3B8]">
            <span>
              {formatTimePrecise(currentTimeSec)} / {formatTimePrecise(durationSec)}
            </span>
            <span>
              Parte {activePart.partIndex}/{activePart.totalParts} ({formatTimePrecise(partRelSec)}s)
            </span>
          </div>
        </div>
      </div>

      {/* Virtual Camera 16:9 -> 9:16 Frenetic Framing Bar & Safe Zone Toggle */}
      <div className="space-y-3 rounded-lg border border-[#263042] bg-[#121722] p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#94A3B8]">
            <SlidersHorizontal className="h-3.5 w-3.5 text-[#F59E0B]" />
            <span>Câmera Frenética 16:9 → 9:16</span>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onToggleSafeZones}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                showSafeZones
                  ? 'border-[#10B981]/50 bg-[#10B981]/15 text-[#34D399]'
                  : 'border-[#263042] bg-[#181F2E] text-[#94A3B8] hover:text-[#F1F5F9]'
              }`}
            >
              <Shield className="h-3.5 w-3.5" />
              <span>Safe Zone TikTok</span>
            </button>
          </div>
        </div>

        {/* 16:9 Source Minimap showing live 2D moving & zooming 9:16 crop window */}
        <div
          data-testid="camera-minimap"
          className="relative h-16 w-full overflow-hidden rounded border border-[#263042] bg-[#0B0E14]"
        >
          <div className="absolute inset-0 flex items-center justify-between px-4 font-mono text-[10px] text-[#64748B]">
            <span>ESQUERDA (16:9)</span>
            <span>{viewportFrame.beatLabel}</span>
            <span>DIREITA (16:9)</span>
          </div>
          <div
            data-testid="camera-minimap-crop"
            className="absolute border-2 border-[#F59E0B] bg-[#F59E0B]/20"
            style={{
              left: `${viewportFrame.leftRatio * 100}%`,
              top: `${viewportFrame.topRatio * 100}%`,
              width: `${viewportFrame.cropWidthRatio * 100}%`,
              height: `${viewportFrame.cropHeightRatio * 100}%`,
            }}
          />
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] tabular-nums text-[#94A3B8]">
          <span>
            Zoom ativo: <strong className="text-[#F59E0B]">{viewportFrame.zoom.toFixed(2)}×</strong>
          </span>
          <span>
            Centro X/Y:{' '}
            <strong className="text-[#CBD5E1]">
              {Math.round(viewportFrame.centerXRatio * 100)}% / {Math.round(viewportFrame.centerYRatio * 100)}%
            </strong>
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex rounded-md border border-[#263042] bg-[#0B0E14] p-0.5 text-xs">
            <button
              type="button"
              onClick={() => onCameraModeChange('auto_frenetic')}
              className={`rounded px-2.5 py-1 font-medium transition-colors ${
                cameraMode === 'auto_frenetic'
                  ? 'bg-[#181F2E] text-[#F59E0B]'
                  : 'text-[#94A3B8] hover:text-white'
              }`}
            >
              Frenética 100%
            </button>
            <button
              type="button"
              onClick={() => onCameraModeChange('manual')}
              className={`rounded px-2.5 py-1 font-medium transition-colors ${
                cameraMode === 'manual'
                  ? 'bg-[#181F2E] text-[#F59E0B]'
                  : 'text-[#94A3B8] hover:text-white'
              }`}
            >
              Manual
            </button>
          </div>

          <div className="flex min-w-[160px] flex-1 items-center gap-2">
            <label htmlFor="crop-pan-slider" className="whitespace-nowrap text-xs text-[#94A3B8]">
              Pan X
            </label>
            <input
              id="crop-pan-slider"
              type="range"
              min={0.16}
              max={0.84}
              step={0.01}
              value={Number(viewportFrame.centerXRatio.toFixed(2))}
              onChange={(e) => {
                onCameraModeChange('manual');
                onManualCropChange(Number(e.target.value));
              }}
              className="studio-slider flex-1"
            />
            <span className="w-10 text-right font-mono text-xs tabular-nums text-[#CBD5E1]">
              {Math.round(panXPct)}%
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};
