import React, { useState } from 'react';
import {
  Archive,
  CheckCircle2,
  Cpu,
  Download,
  ExternalLink,
  Loader2,
  Play,
  RefreshCw,
  Server,
  Square,
  Terminal,
  XCircle,
} from 'lucide-react';
import type {
  BackendHealthResponse,
  BackendJobStatus,
} from '../types/studio';
import { formatFileSize, formatTime } from '../utils/segmentation';
import { resolveBackendAssetUrl } from '../utils/backendClient';

interface BackendPanelProps {
  serverUrl: string;
  onServerUrlChange: (url: string) => void;
  health: BackendHealthResponse | null;
  healthError: string | null;
  checkingHealth: boolean;
  onCheckHealth: () => void;
  uploadedFile: File | null;
  onTriggerUpload: () => void;
  speedMode: 'fast' | 'quality';
  onSpeedModeChange: (mode: 'fast' | 'quality') => void;
  enableSplitScreen: boolean;
  onEnableSplitScreenChange: (enabled: boolean) => void;
  activeJob: BackendJobStatus | null;
  jobError: string | null;
  submittingJob: boolean;
  onStartRealRender: () => void;
  onCancelRealRender: () => void;
}

const STAGE_LABELS: Record<string, string> = {
  s0_ingest: 'S0 · Ingestão & Saneamento CFR',
  s1a_scenes: 'S1a · Detecção de Cenas',
  s1b_asr: 'S1b · Análise de Fala (Cortes Limpos)',
  s2_face_asd: 'S2 · Detecção Facial & ASD',
  s3a_camera_fsm: 'S3a · Câmera Frenética 9:16 (Zoom Rosto 80%)',
  s3b_segmenter: 'S3b · Segmentação Narrativa DP',
  s4_render: 'S4 · Renderização 9:16, Selo 5s & Loudnorm',
};

export const BackendPanel: React.FC<BackendPanelProps> = ({
  serverUrl,
  onServerUrlChange,
  health,
  healthError,
  checkingHealth,
  onCheckHealth,
  uploadedFile,
  onTriggerUpload,
  speedMode,
  onSpeedModeChange,
  enableSplitScreen,
  onEnableSplitScreenChange,
  activeJob,
  jobError,
  submittingJob,
  onStartRealRender,
  onCancelRealRender,
}) => {
  const [showColabGuide, setShowColabGuide] = useState(false);
  const isOnline = Boolean(health && health.status === 'ok');
  const isRunning = Boolean(
    activeJob && (activeJob.status === 'queued' || activeJob.status === 'running')
  );

  return (
    <div className="space-y-6">
      {/* Server Connection Bar */}
      <section className="rounded-lg border border-[#263042] bg-[#121722] p-5">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <h2 className="flex items-center gap-2 font-display text-lg font-semibold text-[#F1F5F9]">
              <Server className="h-5 w-5 text-[#F59E0B]" />
              <span>Modo Produção · Motor Python</span>
            </h2>
            <p className="text-sm text-[#94A3B8]">
              Conecte o servidor FastAPI local ou o túnel gratuito do Google Colab (GPU T4) para renderizar os MP4 finais em 1080×1920.
            </p>
          </div>

          <div
            data-testid="backend-health-status"
            className={`inline-flex items-center gap-2 rounded-md border px-3 py-1.5 text-xs font-semibold ${
              isOnline
                ? 'border-[#10B981]/40 bg-[#10B981]/10 text-[#34D399]'
                : 'border-[#EF4444]/40 bg-[#EF4444]/10 text-[#FCA5A5]'
            }`}
          >
            {isOnline ? (
              <CheckCircle2 className="h-4 w-4" aria-hidden="true" />
            ) : (
              <XCircle className="h-4 w-4" aria-hidden="true" />
            )}
            <span>{isOnline ? 'Servidor online' : 'Servidor offline'}</span>
          </div>
        </div>

        <div className="mt-4 flex flex-col gap-3 sm:flex-row">
          <div className="flex-1">
            <label htmlFor="backend-server-url" className="mb-1.5 block text-xs font-medium text-[#CBD5E1]">
              URL do Servidor de Processamento
            </label>
            <input
              id="backend-server-url"
              type="url"
              value={serverUrl}
              onChange={(e) => onServerUrlChange(e.target.value)}
              placeholder="http://localhost:8000 ou https://xxxx.lhr.life / trycloudflare.com"
              className="w-full rounded-md border border-[#263042] bg-[#0B0E14] px-3 py-2 font-mono text-xs text-[#F1F5F9] placeholder-[#64748B] focus:border-[#F59E0B] focus:outline-none sm:text-sm"
            />
          </div>
          <div className="flex items-end">
            <button
              type="button"
              onClick={onCheckHealth}
              disabled={checkingHealth}
              className="inline-flex h-[38px] w-full items-center justify-center gap-2 rounded-md border border-[#263042] bg-[#181F2E] px-4 text-xs font-semibold text-[#F1F5F9] transition-colors hover:border-[#F59E0B]/50 hover:text-[#F59E0B] disabled:opacity-60 sm:w-auto sm:text-sm"
            >
              <RefreshCw className={`h-4 w-4 ${checkingHealth ? 'animate-spin' : ''}`} />
              <span>Testar /health</span>
            </button>
          </div>
        </div>

        {healthError && (
          <p className="mt-2.5 text-xs text-[#FCA5A5]" role="alert">
            {healthError}
          </p>
        )}

        {health && (
          <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-2 border-t border-[#263042] pt-3.5 text-xs text-[#CBD5E1]">
            <span className="inline-flex items-center gap-1.5">
              <Cpu className="h-3.5 w-3.5 text-[#F59E0B]" />
              <strong>{health.hardware.accelerator.toUpperCase()}</strong> · {health.hardware.device_name}
            </span>
            <span className="font-mono">Encoder: {health.hardware.video_encoder}</span>
            <span className="font-mono">ASR: {health.hardware.asr_model}</span>
            <span className="font-mono">Disco livre: {health.disk_free_gb} GB</span>
          </div>
        )}
      </section>

      {/* Launch Real Render Card */}
      <section className="rounded-lg border border-[#263042] bg-[#121722] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="font-display text-base font-semibold text-[#F1F5F9]">
              Renderização Real em 9:16 (FFmpeg + ASD + Faster-Whisper)
            </h3>
            <p className="text-xs text-[#94A3B8]">
              {uploadedFile
                ? `Arquivo pronto para envio: ${uploadedFile.name} (${formatFileSize(uploadedFile.size)})`
                : 'Carregue um vídeo horizontal 16:9 do seu computador para enviar ao motor Python.'}
            </p>
          </div>

          {!uploadedFile && (
            <button
              type="button"
              onClick={onTriggerUpload}
              className="rounded-md border border-[#263042] bg-[#181F2E] px-3 py-1.5 text-xs font-semibold text-[#F1F5F9] hover:border-[#F59E0B]/50 hover:text-[#F59E0B]"
            >
              Selecionar vídeo 16:9
            </button>
          )}
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label htmlFor="speed-mode-select" className="mb-1 block text-xs text-[#94A3B8]">
              Perfil de Qualidade / Velocidade
            </label>
            <select
              id="speed-mode-select"
              value={speedMode}
              onChange={(e) => onSpeedModeChange(e.target.value as 'fast' | 'quality')}
              className="w-full rounded-md border border-[#263042] bg-[#0B0E14] px-3 py-2 text-xs text-[#F1F5F9] focus:border-[#F59E0B] focus:outline-none sm:text-sm"
            >
              <option value="quality">Qualidade Máxima (ASR completo + 100% frames)</option>
              <option value="fast">Modo Rápido (ASR compacto + stride adaptativo)</option>
            </select>
          </div>

          <div className="flex items-end pb-1">
            <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-[#CBD5E1] sm:text-sm">
              <input
                type="checkbox"
                checked={enableSplitScreen}
                onChange={(e) => onEnableSplitScreenChange(e.target.checked)}
                className="h-4 w-4 accent-[#F59E0B]"
              />
              <span>Permitir split-screen 2 falantes simultâneos</span>
            </label>
          </div>
        </div>

        {jobError && (
          <div className="rounded-md border border-[#EF4444]/40 bg-[#EF4444]/10 px-3.5 py-2.5 text-xs text-[#FCA5A5]" role="alert">
            {jobError}
          </div>
        )}

        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            disabled={!isOnline || !uploadedFile || submittingJob || isRunning}
            onClick={onStartRealRender}
            className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-5 py-2.5 text-sm font-semibold text-[#0B0E14] transition-colors hover:bg-[#D97706] disabled:cursor-not-allowed disabled:opacity-45"
          >
            {submittingJob || isRunning ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Play className="h-4 w-4" />
            )}
            <span>Gerar Cortes Reais (9:16 com Câmera Inteligente)</span>
          </button>

          {isRunning && (
            <button
              type="button"
              onClick={onCancelRealRender}
              className="inline-flex items-center gap-1.5 rounded-md border border-[#EF4444]/50 bg-[#EF4444]/15 px-3.5 py-2.5 text-xs font-semibold text-[#FCA5A5] hover:bg-[#EF4444]/25"
            >
              <Square className="h-3.5 w-3.5" />
              <span>Cancelar Job</span>
            </button>
          )}
        </div>
      </section>

      {/* Active Job Progress & Stage Breakdown */}
      {activeJob && (
        <section className="rounded-lg border border-[#263042] bg-[#121722] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="font-display text-base font-semibold text-[#F1F5F9]">
                Job #{activeJob.job_id} · {activeJob.source_filename}
              </h3>
              <p className="text-xs text-[#94A3B8]">
                Estágio atual: {STAGE_LABELS[activeJob.current_stage] || activeJob.current_stage}
              </p>
            </div>
            <span className="font-mono text-sm font-semibold tabular-nums text-[#F59E0B]">
              {Math.round(activeJob.overall_progress_pct)}%
            </span>
          </div>

          <div className="h-2 w-full overflow-hidden rounded-full bg-[#0B0E14]">
            <div
              className="h-full bg-[#F59E0B] transition-all duration-300"
              style={{ width: `${Math.min(100, Math.max(0, activeJob.overall_progress_pct))}%` }}
            />
          </div>

          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {Object.entries(STAGE_LABELS).map(([key, label]) => {
              const rec = activeJob.stages[key];
              const st = rec?.status || 'pending';
              return (
                <div
                  key={key}
                  className="flex items-center justify-between rounded border border-[#263042] bg-[#0B0E14] px-3 py-2 text-xs"
                >
                  <span className="truncate text-[#CBD5E1]">{label}</span>
                  <span
                    className={`ml-2 shrink-0 font-mono tabular-nums ${
                      st === 'completed'
                        ? 'text-[#34D399]'
                        : st === 'running'
                        ? 'text-[#F59E0B]'
                        : st === 'failed'
                        ? 'text-[#FCA5A5]'
                        : 'text-[#64748B]'
                    }`}
                  >
                    {st === 'completed'
                      ? '100%'
                      : st === 'running'
                      ? `${Math.round(rec?.progress_pct || 0)}%`
                      : st}
                  </span>
                </div>
              );
            })}
          </div>

          {activeJob.logs.length > 0 && (
            <details className="rounded border border-[#263042] bg-[#0B0E14]">
              <summary className="flex cursor-pointer items-center gap-2 px-3 py-2 text-xs font-medium text-[#94A3B8]">
                <Terminal className="h-3.5 w-3.5" />
                <span>Logs recentes do motor ({activeJob.logs.length} linhas)</span>
              </summary>
              <pre className="max-h-48 overflow-auto border-t border-[#263042] p-3 font-mono text-[11px] leading-relaxed text-[#94A3B8]">
                {activeJob.logs.join('\n')}
              </pre>
            </details>
          )}
        </section>
      )}

      {/* Sequential Delivered MP4 Parts Gallery */}
      {activeJob && activeJob.parts.length > 0 && (
        <section className="rounded-lg border border-[#263042] bg-[#121722] p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="font-display text-base font-semibold text-[#F1F5F9]">
                Partes Prontas para Postagem ({activeJob.parts.length} vídeos 9:16)
              </h3>
              <p className="text-xs text-[#94A3B8]">
                Ordenados rigorosamente de 01 até {String(activeJob.parts.length).padStart(2, '0')} · H.264 1080×1920 · Áudio -14 LUFS
              </p>
            </div>
            {activeJob.zip_download_url && (
              <a
                href={resolveBackendAssetUrl(serverUrl, activeJob.zip_download_url)}
                download
                className="inline-flex items-center gap-2 rounded-md bg-[#F59E0B] px-4 py-2 text-xs font-semibold text-[#0B0E14] hover:bg-[#D97706]"
              >
                <Archive className="h-4 w-4" />
                <span>Baixar Pacote .ZIP Completo</span>
              </a>
            )}
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {activeJob.parts.map((part) => {
              const videoHref = resolveBackendAssetUrl(serverUrl, part.download_url);
              return (
                <div
                  key={part.filename}
                  className="flex flex-col overflow-hidden rounded-lg border border-[#263042] bg-[#0B0E14]"
                >
                  <video
                    src={videoHref}
                    controls
                    playsInline
                    className="aspect-[9/16] w-full bg-black object-contain"
                  />
                  <div className="space-y-2 p-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-display text-sm font-semibold text-[#F1F5F9]">
                        {part.part_label}
                      </span>
                      <span className="font-mono text-xs tabular-nums text-[#94A3B8]">
                        {formatTime(part.duration_sec)} · {formatFileSize(part.file_size_bytes)}
                      </span>
                    </div>
                    <p className="truncate font-mono text-[11px] text-[#64748B]">{part.filename}</p>
                    <a
                      href={videoHref}
                      download={part.filename}
                      className="inline-flex w-full items-center justify-center gap-1.5 rounded-md border border-[#263042] bg-[#181F2E] px-3 py-1.5 text-xs font-semibold text-[#F1F5F9] hover:border-[#F59E0B]/50 hover:text-[#F59E0B]"
                    >
                      <Download className="h-3.5 w-3.5" />
                      <span>Baixar MP4</span>
                    </a>
                  </div>
                </div>
              );
            })}
          </div>
        </section>
      )}

      {/* Quick Colab / Local Setup Reference */}
      <section className="rounded-lg border border-[#263042] bg-[#121722] p-5">
        <button
          type="button"
          onClick={() => setShowColabGuide((v) => !v)}
          className="flex w-full items-center justify-between text-left"
        >
          <span className="inline-flex items-center gap-2 font-display text-sm font-semibold text-[#F1F5F9]">
            <ExternalLink className="h-4 w-4 text-[#F59E0B]" />
            <span>Como conectar o servidor no Google Colab (GPU T4 grátis) ou Localmente</span>
          </span>
          <span className="text-xs text-[#94A3B8]">{showColabGuide ? 'Ocultar' : 'Ver comandos'}</span>
        </button>

        {showColabGuide && (
          <div className="mt-4 grid grid-cols-1 gap-4 border-t border-[#263042] pt-4 text-xs sm:grid-cols-2">
            <div className="space-y-2">
              <p className="font-semibold text-[#F1F5F9]">Opção 1 · Google Colab (GPU T4 gratuita)</p>
              <pre className="overflow-x-auto rounded border border-[#263042] bg-[#0B0E14] p-3 font-mono text-[11px] text-[#CBD5E1]">
{`!rm -rf novelacut && git clone https://github.com/SEU_USUARIO/SEU_REPO.git novelacut
%cd novelacut/backend
!python rodar_no_colab.py`}
              </pre>
              <p className="text-[#94A3B8]">
                Copie a URL pública exibida no Colab (<span className="font-mono text-[#CBD5E1]">trycloudflare.com</span>, <span className="font-mono text-[#CBD5E1]">lhr.life</span> ou <span className="font-mono text-[#CBD5E1]">pinggy.link</span>) e cole no campo acima.
              </p>
            </div>

            <div className="space-y-2">
              <p className="font-semibold text-[#F1F5F9]">Opção 2 · Máquina Local (Linux / macOS / Windows)</p>
              <pre className="overflow-x-auto rounded border border-[#263042] bg-[#0B0E14] p-3 font-mono text-[11px] text-[#CBD5E1]">
{`cd backend
pip install -r requirements.txt
uvicorn api_server:app --host 0.0.0.0 --port 8000`}
              </pre>
              <p className="text-[#94A3B8]">
                Depois mantenha <span className="font-mono text-[#CBD5E1]">http://localhost:8000</span> e clique em Testar /health.
              </p>
            </div>
          </div>
        )}
      </section>
    </div>
  );
};
