import React from 'react';
import { Download, RotateCcw, Scissors, Zap } from 'lucide-react';
import type {
  FreneticCameraSettings,
  NarrativePart,
  SegmentationBounds,
  SegmentationResult,
} from '../types/studio';
import {
  SEQUENCE_BADGE_DURATION_SEC,
  SEQUENCE_BADGE_LEFT_PCT,
  SEQUENCE_BADGE_TOP_PCT,
} from '../utils/freneticCamera';
import { buildPlaylistManifestJson, formatTime } from '../utils/segmentation';

interface TimelineAndPartsProps {
  videoTitle: string;
  segmentation: SegmentationResult;
  activePartIndex: number;
  currentTimeSec: number;
  bounds: SegmentationBounds;
  manualCuts: number[] | null;
  cameraSettings: FreneticCameraSettings;
  compact?: boolean;
  onSelectPart: (part: NarrativePart) => void;
  onBoundsChange: (next: SegmentationBounds) => void;
  onUpdateCutPoint: (cutIdx: number, newTimeSec: number) => void;
  onResetManualCuts: () => void;
  onCameraSettingsChange: (next: FreneticCameraSettings) => void;
}

const PART_SEGMENT_COLORS = [
  'bg-[#F59E0B]/25 border-[#F59E0B]/60',
  'bg-[#38BDF8]/20 border-[#38BDF8]/50',
  'bg-[#10B981]/20 border-[#10B981]/50',
  'bg-[#A78BFA]/20 border-[#A78BFA]/50',
  'bg-[#FB7185]/20 border-[#FB7185]/50',
];

export const TimelineAndParts: React.FC<TimelineAndPartsProps> = ({
  videoTitle,
  segmentation,
  activePartIndex,
  currentTimeSec,
  bounds,
  manualCuts,
  cameraSettings,
  compact = false,
  onSelectPart,
  onBoundsChange,
  onUpdateCutPoint,
  onResetManualCuts,
  onCameraSettingsChange,
}) => {
  const totalDur = Math.max(1, segmentation.totalDurationSec);
  const playheadPct = Math.max(0, Math.min(100, (currentTimeSec / totalDur) * 100));

  const handleDownloadManifest = () => {
    const jsonText = buildPlaylistManifestJson(videoTitle, segmentation);
    const blob = new Blob([jsonText], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'playlist_ordem.json';
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      {/* Proportional Narrative Timeline */}
      <section className="rounded-lg border border-[#263042] bg-[#121722] p-4 sm:p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-display text-base font-semibold text-[#F1F5F9]">
              Timeline Sequencial ({segmentation.parts.length} partes)
            </h2>
            <p className="text-xs text-[#94A3B8]">
              Cobertura 100% contínua · {formatTime(totalDur)} totais ·{' '}
              {segmentation.wordSplitViolations === 0
                ? 'Zero falas cortadas'
                : `${segmentation.wordSplitViolations} ajuste(s) de fala`}
            </p>
          </div>

          <div className="flex items-center gap-2">
            {manualCuts && manualCuts.length > 0 && (
              <button
                type="button"
                onClick={onResetManualCuts}
                className="inline-flex items-center gap-1.5 rounded-md border border-[#263042] bg-[#181F2E] px-2.5 py-1.5 text-xs font-medium text-[#CBD5E1] transition-colors hover:text-white"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span>Restaurar DP Auto</span>
              </button>
            )}
            <button
              type="button"
              onClick={handleDownloadManifest}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#263042] bg-[#181F2E] px-2.5 py-1.5 text-xs font-medium text-[#CBD5E1] transition-colors hover:border-[#F59E0B]/50 hover:text-[#F59E0B]"
            >
              <Download className="h-3.5 w-3.5" />
              <span>playlist_ordem.json</span>
            </button>
          </div>
        </div>

        {/* Visual Track */}
        <div className="relative flex h-14 w-full overflow-hidden rounded-md border border-[#263042] bg-[#0B0E14]">
          {segmentation.parts.map((part, idx) => {
            const widthPct = (part.durationSec / totalDur) * 100;
            const isSelected = part.partIndex === activePartIndex;
            const colorCls = PART_SEGMENT_COLORS[idx % PART_SEGMENT_COLORS.length];
            return (
              <button
                key={part.outputFilename}
                type="button"
                onClick={() => onSelectPart(part)}
                style={{ width: `${widthPct}%` }}
                className={`group relative flex h-full flex-col items-start justify-center border-r px-2.5 text-left transition-colors last:border-r-0 ${colorCls} ${
                  isSelected
                    ? 'ring-2 ring-inset ring-[#F59E0B]'
                    : 'opacity-80 hover:opacity-100'
                }`}
              >
                <span className="truncate font-display text-xs font-semibold text-[#F1F5F9]">
                  Parte {part.partIndex}
                </span>
                <span className="font-mono text-[11px] tabular-nums text-[#CBD5E1]">
                  {Math.round(part.durationSec)}s
                </span>
              </button>
            );
          })}

          {/* Playhead */}
          <div
            className="pointer-events-none absolute inset-y-0 z-10 w-0.5 bg-[#F59E0B] shadow-[0_0_8px_#F59E0B]"
            style={{ left: `${playheadPct}%` }}
          />
        </div>

        {/* Interactive Cut-Point Sliders */}
        {segmentation.cutPointsSec.length > 0 && (
          <div className="mt-4 space-y-2.5 border-t border-[#263042] pt-3.5">
            <div className="flex items-center gap-1.5 text-xs font-medium text-[#94A3B8]">
              <Scissors className="h-3.5 w-3.5 text-[#F59E0B]" />
              <span>Ajuste fino dos pontos de corte</span>
            </div>
            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
              {segmentation.cutPointsSec.map((cutSec, idx) => {
                const prevBound = idx === 0 ? 15 : segmentation.cutPointsSec[idx - 1] + 15;
                const nextBound =
                  idx === segmentation.cutPointsSec.length - 1
                    ? totalDur - 15
                    : segmentation.cutPointsSec[idx + 1] - 15;
                const minVal = Math.min(cutSec, Math.max(10, prevBound));
                const maxVal = Math.max(cutSec, Math.min(totalDur - 10, nextBound));
                return (
                  <div
                    key={`cut-${idx}`}
                    className="flex items-center gap-3 rounded-md border border-[#263042] bg-[#0B0E14] px-3 py-2"
                  >
                    <label
                      htmlFor={`cut-slider-${idx}`}
                      className="shrink-0 text-xs font-medium text-[#CBD5E1]"
                    >
                      Corte {idx + 1}→{idx + 2}
                    </label>
                    <input
                      id={`cut-slider-${idx}`}
                      type="range"
                      min={Math.round(minVal)}
                      max={Math.round(maxVal)}
                      step={0.5}
                      value={Number(cutSec.toFixed(1))}
                      onChange={(e) => onUpdateCutPoint(idx, Number(e.target.value))}
                      className="studio-slider flex-1"
                    />
                    <span className="w-12 text-right font-mono text-xs tabular-nums text-[#F59E0B]">
                      {formatTime(cutSec)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </section>

      {/* Ordered Parts Table */}
      <section className="overflow-hidden rounded-lg border border-[#263042] bg-[#121722]">
        <div className="flex items-center justify-between border-b border-[#263042] px-4 py-3 sm:px-5">
          <h3 className="font-display text-sm font-semibold text-[#F1F5F9]">
            Ordem de Postagem (100% Sequencial)
          </h3>
          <span className="font-mono text-xs text-[#94A3B8]">
            Janela {bounds.minSec}s–{bounds.maxSec}s
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs sm:text-sm">
            <thead>
              <tr className="border-b border-[#263042] bg-[#0F141F] text-[11px] uppercase tracking-wider text-[#94A3B8]">
                <th className="px-4 py-2.5 font-medium">Parte</th>
                <th className="px-4 py-2.5 font-medium">Arquivo de Saída</th>
                <th className="px-4 py-2.5 font-medium">Intervalo</th>
                <th className="px-4 py-2.5 font-medium">Duração</th>
                {!compact && <th className="px-4 py-2.5 font-medium">Critério do Corte</th>}
              </tr>
            </thead>
            <tbody className="divide-y divide-[#263042]">
              {segmentation.parts.map((part) => {
                const isSelected = part.partIndex === activePartIndex;
                return (
                  <tr
                    key={part.outputFilename}
                    onClick={() => onSelectPart(part)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-[#181F2E]' : 'hover:bg-[#161C29]'
                    }`}
                  >
                    <td className="whitespace-nowrap px-4 py-3 font-display font-semibold text-[#F1F5F9]">
                      <span className={isSelected ? 'text-[#F59E0B]' : ''}>
                        Parte {part.partIndex}/{part.totalParts}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs text-[#CBD5E1]">
                      {part.outputFilename}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs tabular-nums text-[#94A3B8]">
                      {formatTime(part.startSec)} – {formatTime(part.endSec)}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3 font-mono text-xs tabular-nums text-[#F1F5F9]">
                      {Math.round(part.durationSec)}s
                    </td>
                    {!compact && (
                      <td className="px-4 py-3 text-xs text-[#94A3B8]">
                        {part.cutReasonLabel}
                      </td>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Segmentation & Frenetic Camera + Fixed 5s Badge Controls */}
      <section className="grid grid-cols-1 gap-4 rounded-lg border border-[#263042] bg-[#121722] p-4 sm:grid-cols-2 sm:p-5">
        <div className="space-y-3">
          <h3 className="font-display text-sm font-semibold text-[#F1F5F9]">
            Duração das Partes (DP Anti-Órfã)
          </h3>
          <div className="grid grid-cols-3 gap-2.5">
            <div>
              <label htmlFor="min-part-sec" className="mb-1 block text-xs text-[#94A3B8]">
                Mín (s)
              </label>
              <input
                id="min-part-sec"
                type="number"
                min={30}
                max={bounds.targetSec}
                value={bounds.minSec}
                onChange={(e) => {
                  const v = Math.max(30, Math.min(bounds.targetSec, Number(e.target.value) || 60));
                  onBoundsChange({ ...bounds, minSec: v });
                }}
                className="w-full rounded-md border border-[#263042] bg-[#0B0E14] px-2.5 py-1.5 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#F59E0B] focus:outline-none"
              />
            </div>
            <div>
              <label htmlFor="target-part-sec" className="mb-1 block text-xs text-[#94A3B8]">
                Ideal (s)
              </label>
              <input
                id="target-part-sec"
                type="number"
                min={bounds.minSec}
                max={bounds.maxSec}
                value={bounds.targetSec}
                onChange={(e) => {
                  const v = Math.max(
                    bounds.minSec,
                    Math.min(bounds.maxSec, Number(e.target.value) || 90)
                  );
                  onBoundsChange({ ...bounds, targetSec: v });
                }}
                className="w-full rounded-md border border-[#263042] bg-[#0B0E14] px-2.5 py-1.5 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#F59E0B] focus:outline-none"
              />
            </div>
            <div>
              <label htmlFor="max-part-sec" className="mb-1 block text-xs text-[#94A3B8]">
                Máx (s)
              </label>
              <input
                id="max-part-sec"
                type="number"
                min={bounds.targetSec}
                max={300}
                value={bounds.maxSec}
                onChange={(e) => {
                  const v = Math.max(bounds.targetSec, Math.min(300, Number(e.target.value) || 120));
                  onBoundsChange({ ...bounds, maxSec: v });
                }}
                className="w-full rounded-md border border-[#263042] bg-[#0B0E14] px-2.5 py-1.5 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#F59E0B] focus:outline-none"
              />
            </div>
          </div>

          <div className="rounded-md border border-[#263042] bg-[#0B0E14] px-3 py-2 text-xs text-[#94A3B8]">
            <span className="font-semibold text-[#F1F5F9]">Selo de Sequência:</span>{' '}
            <span className="font-display font-bold text-white">PARTE k/N</span> (estilo exato do
            preview · Plus Jakarta Sans Bold · posição {SEQUENCE_BADGE_LEFT_PCT}%×{SEQUENCE_BADGE_TOP_PCT}% · sempre{' '}
            {SEQUENCE_BADGE_DURATION_SEC}s iniciais).
          </div>
        </div>

        <div className="space-y-3">
          <h3 className="flex items-center gap-1.5 font-display text-sm font-semibold text-[#F1F5F9]">
            <Zap className="h-4 w-4 text-[#F59E0B]" />
            <span>Dinâmica Frenética (100% em Movimento)</span>
          </h3>

          <div className="grid grid-cols-3 gap-2.5">
            <div>
              <label htmlFor="face-fill-pct" className="mb-1 block text-xs text-[#94A3B8]">
                Rosto (%)
              </label>
              <input
                id="face-fill-pct"
                type="number"
                min={60}
                max={90}
                step={5}
                value={Math.round(cameraSettings.faceFillRatio * 100)}
                onChange={(e) => {
                  const pct = Math.max(60, Math.min(90, Number(e.target.value) || 80));
                  onCameraSettingsChange({ ...cameraSettings, faceFillRatio: pct / 100 });
                }}
                className="w-full rounded-md border border-[#263042] bg-[#0B0E14] px-2.5 py-1.5 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#F59E0B] focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="max-zoom-val" className="mb-1 block text-xs text-[#94A3B8]">
                Zoom Máx
              </label>
              <input
                id="max-zoom-val"
                type="number"
                min={1.8}
                max={4.0}
                step={0.1}
                value={Number(cameraSettings.maxZoom.toFixed(1))}
                onChange={(e) => {
                  const z = Math.max(1.8, Math.min(4.0, Number(e.target.value) || 3.2));
                  onCameraSettingsChange({ ...cameraSettings, maxZoom: z });
                }}
                className="w-full rounded-md border border-[#263042] bg-[#0B0E14] px-2.5 py-1.5 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#F59E0B] focus:outline-none"
              />
            </div>

            <div>
              <label htmlFor="beat-sec-val" className="mb-1 block text-xs text-[#94A3B8]">
                Ritmo (s)
              </label>
              <input
                id="beat-sec-val"
                type="number"
                min={0.6}
                max={2.5}
                step={0.05}
                value={Number(cameraSettings.beatSec.toFixed(2))}
                onChange={(e) => {
                  const b = Math.max(0.6, Math.min(2.5, Number(e.target.value) || 1.35));
                  onCameraSettingsChange({ ...cameraSettings, beatSec: b });
                }}
                className="w-full rounded-md border border-[#263042] bg-[#0B0E14] px-2.5 py-1.5 font-mono text-xs tabular-nums text-[#F1F5F9] focus:border-[#F59E0B] focus:outline-none"
              />
            </div>
          </div>

          <p className="text-xs leading-relaxed text-[#94A3B8]">
            Alterna bruscamente entre close-up de{' '}
            <strong className="text-[#F1F5F9]">{Math.round(cameraSettings.faceFillRatio * 100)}%</strong> no rosto,
            recuo afastado e varreduras contínuas esquerda↔direita e cima↔baixo. Sem legendas e sem gancho final.
          </p>
        </div>
      </section>
    </div>
  );
};
