import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { CheckCircle2, Film, Server, XCircle } from 'lucide-react';
import { BackendPanel } from './components/BackendPanel';
import { TimelineAndParts } from './components/TimelineAndParts';
import { TopBar } from './components/TopBar';
import { VerticalPreviewStage } from './components/VerticalPreviewStage';
import type {
  BackendHealthResponse,
  BackendJobStatus,
  CameraMode,
  FreneticCameraSettings,
  NarrativePart,
  SegmentationBounds,
  StudioTab,
} from './types/studio';
import {
  cancelBackendJob,
  checkBackendHealth,
  fetchBackendJobStatus,
  startBackendJob,
} from './utils/backendClient';
import {
  DEMO_DIALOGUE_CUES,
  DEMO_EPISODE_DURATION_SEC,
  DEMO_EPISODE_TITLE,
} from './utils/demoEpisode';
import { DEFAULT_FRENETIC_CAMERA_SETTINGS } from './utils/freneticCamera';
import { computeNarrativeSegmentation, formatTime } from './utils/segmentation';

const STORAGE_URL_KEY = 'novelacut_backend_url';

export default function App() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [activeTab, setActiveTab] = useState<StudioTab>('studio');
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [videoTitle, setVideoTitle] = useState<string>(DEMO_EPISODE_TITLE);
  const [sourceResolution, setSourceResolution] = useState<string>('1920×1080');
  const [durationSec, setDurationSec] = useState<number>(DEMO_EPISODE_DURATION_SEC);

  const [currentTimeSec, setCurrentTimeSec] = useState<number>(0.85);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isMuted, setIsMuted] = useState<boolean>(false);
  const [cameraMode, setCameraMode] = useState<CameraMode>('auto_frenetic');
  const [cameraSettings, setCameraSettings] = useState<FreneticCameraSettings>(
    DEFAULT_FRENETIC_CAMERA_SETTINGS
  );
  const [manualCropXRatio, setManualCropXRatio] = useState<number>(0.5);
  const [showSafeZones, setShowSafeZones] = useState<boolean>(false);

  const [bounds, setBounds] = useState<SegmentationBounds>({
    minSec: 60,
    targetSec: 90,
    maxSec: 120,
  });
  const [manualCuts, setManualCuts] = useState<number[] | null>(null);

  // Production Backend State
  const [serverUrl, setServerUrl] = useState<string>(() => {
    try {
      return localStorage.getItem(STORAGE_URL_KEY) || 'http://localhost:8000';
    } catch {
      return 'http://localhost:8000';
    }
  });
  const [health, setHealth] = useState<BackendHealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [checkingHealth, setCheckingHealth] = useState<boolean>(false);
  const [speedMode, setSpeedMode] = useState<'fast' | 'quality'>('quality');
  const [enableSplitScreen, setEnableSplitScreen] = useState<boolean>(false);
  const [activeJob, setActiveJob] = useState<BackendJobStatus | null>(null);
  const [jobError, setJobError] = useState<string | null>(null);
  const [submittingJob, setSubmittingJob] = useState<boolean>(false);

  const activeCues = useMemo(
    () => (videoUrl ? [] : DEMO_DIALOGUE_CUES),
    [videoUrl]
  );

  const segmentation = useMemo(
    () => computeNarrativeSegmentation(durationSec, bounds, activeCues, manualCuts),
    [durationSec, bounds, activeCues, manualCuts]
  );

  const activePart: NarrativePart = useMemo(() => {
    const found = segmentation.parts.find(
      (p) => currentTimeSec >= p.startSec && currentTimeSec < p.endSec
    );
    return found || segmentation.parts[segmentation.parts.length - 1];
  }, [segmentation.parts, currentTimeSec]);

  // Revoke object URL on replacement/unmount
  useEffect(() => {
    return () => {
      if (videoUrl) URL.revokeObjectURL(videoUrl);
    };
  }, [videoUrl]);

  // Demo timer loop when playing the built-in interactive preview
  useEffect(() => {
    if (!isPlaying || videoUrl) return;
    let lastTs = performance.now();
    let rafId = 0;

    const tick = (now: number) => {
      const dt = Math.min(0.25, (now - lastTs) / 1000);
      lastTs = now;
      setCurrentTimeSec((prev) => {
        const next = prev + dt;
        return next >= durationSec ? 0 : next;
      });
      rafId = requestAnimationFrame(tick);
    };
    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
  }, [isPlaying, videoUrl, durationSec]);

  // Persist server URL
  const handleServerUrlChange = (nextUrl: string) => {
    setServerUrl(nextUrl);
    setHealth(null);
    setHealthError(null);
    try {
      localStorage.setItem(STORAGE_URL_KEY, nextUrl);
    } catch {
      // ignore storage errors
    }
  };

  const handleCheckHealth = useCallback(async () => {
    setCheckingHealth(true);
    setHealthError(null);
    try {
      const data = await checkBackendHealth(serverUrl);
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setHealthError(err instanceof Error ? err.message : 'Servidor indisponível.');
    } finally {
      setCheckingHealth(false);
    }
  }, [serverUrl]);

  // Poll running backend job status
  useEffect(() => {
    if (!activeJob) return;
    if (activeJob.status !== 'queued' && activeJob.status !== 'running') return;

    const interval = setInterval(async () => {
      try {
        const updated = await fetchBackendJobStatus(serverUrl, activeJob.job_id);
        setActiveJob(updated);
      } catch (err) {
        setJobError(err instanceof Error ? err.message : 'Erro ao atualizar status do job.');
      }
    }, 2000);

    return () => clearInterval(interval);
  }, [activeJob, serverUrl]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    const nextUrl = URL.createObjectURL(file);
    setUploadedFile(file);
    setVideoUrl(nextUrl);
    setVideoTitle(file.name);
    setCurrentTimeSec(0.5);
    setIsPlaying(false);
    setManualCuts(null);
    setActiveJob(null);
    setJobError(null);
    e.target.value = '';
  };

  const handleResetDemoVideo = () => {
    if (videoUrl) URL.revokeObjectURL(videoUrl);
    setUploadedFile(null);
    setVideoUrl(null);
    setVideoTitle(DEMO_EPISODE_TITLE);
    setSourceResolution('1920×1080');
    setDurationSec(DEMO_EPISODE_DURATION_SEC);
    setCurrentTimeSec(0.85);
    setIsPlaying(false);
    setManualCuts(null);
  };

  const handleSelectPart = (part: NarrativePart) => {
    setCurrentTimeSec(Number((part.startSec + 0.6).toFixed(2)));
  };

  const handleUpdateCutPoint = (cutIdx: number, newTimeSec: number) => {
    const base = manualCuts ? [...manualCuts] : [...segmentation.cutPointsSec];
    base[cutIdx] = Number(newTimeSec.toFixed(1));
    setManualCuts(base.sort((a, b) => a - b));
  };

  const handleStartRealRender = async () => {
    if (!uploadedFile) {
      setJobError('Carregue um vídeo horizontal 16:9 antes de iniciar o processamento real.');
      return;
    }
    setSubmittingJob(true);
    setJobError(null);
    try {
      const { job_id } = await startBackendJob({
        serverUrl,
        file: uploadedFile,
        bounds,
        cameraSettings,
        manualCutPointsSec: manualCuts,
        speedMode,
        enableSplitScreen,
      });
      const initialStatus = await fetchBackendJobStatus(serverUrl, job_id);
      setActiveJob(initialStatus);
    } catch (err) {
      setJobError(err instanceof Error ? err.message : 'Falha ao iniciar processamento.');
    } finally {
      setSubmittingJob(false);
    }
  };

  const handleCancelRealRender = async () => {
    if (!activeJob) return;
    try {
      await cancelBackendJob(serverUrl, activeJob.job_id);
      const updated = await fetchBackendJobStatus(serverUrl, activeJob.job_id);
      setActiveJob(updated);
    } catch {
      // ignore cancel fetch errors
    }
  };

  const isBackendOnline = Boolean(health && health.status === 'ok');

  return (
    <div className="min-h-screen bg-[#0B0E14] text-[#F1F5F9]">
      <input
        ref={fileInputRef}
        type="file"
        accept="video/mp4,video/x-matroska,video/webm,video/quicktime,.mp4,.mkv,.webm,.mov"
        onChange={handleFileChange}
        className="hidden"
        aria-label="Selecionar arquivo de vídeo horizontal 16:9"
      />

      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onTriggerUpload={() => fileInputRef.current?.click()}
      />

      {/* Discreet Studio Context Strip */}
      <div className="border-b border-[#263042] bg-[#0F141F]">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-x-6 gap-y-2 px-4 py-2.5 text-xs text-[#94A3B8] sm:px-6">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span className="inline-flex items-center gap-1.5 font-medium text-[#CBD5E1]">
              <Film className="h-3.5 w-3.5 text-[#F59E0B]" />
              {videoUrl ? 'Vídeo local carregado' : 'Episódio interativo de prévia'}
            </span>
            <span>·</span>
            <span className="font-mono tabular-nums">{sourceResolution}</span>
            <span>·</span>
            <span className="font-mono tabular-nums">{formatTime(durationSec)}</span>
            <span>·</span>
            <span className="font-mono tabular-nums text-[#F1F5F9]">
              {segmentation.parts.length} partes (1080×1920)
            </span>
            {videoUrl && (
              <>
                <span>·</span>
                <button
                  type="button"
                  onClick={handleResetDemoVideo}
                  className="text-[#94A3B8] underline decoration-[#263042] underline-offset-2 hover:text-[#F59E0B]"
                >
                  Voltar à prévia de novela
                </button>
              </>
            )}
          </div>

          <button
            type="button"
            onClick={() => setActiveTab('server')}
            className="inline-flex items-center gap-1.5 font-medium transition-colors hover:text-[#F1F5F9]"
          >
            <Server className="h-3.5 w-3.5 text-[#94A3B8]" />
            {isBackendOnline ? (
              <span className="inline-flex items-center gap-1 text-[#34D399]">
                <CheckCircle2 className="h-3.5 w-3.5" />
                Motor Python online
              </span>
            ) : (
              <span className="inline-flex items-center gap-1 text-[#94A3B8]">
                <XCircle className="h-3.5 w-3.5 text-[#64748B]" />
                Modo Preview · Conectar servidor
              </span>
            )}
          </button>
        </div>
      </div>

      <main className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6">
        {activeTab === 'studio' && (
          <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
            {/* Left 5 cols: Live 9:16 Vertical Preview */}
            <div className="lg:col-span-5">
              <VerticalPreviewStage
                videoUrl={videoUrl}
                videoTitle={videoTitle}
                durationSec={durationSec}
                currentTimeSec={currentTimeSec}
                isPlaying={isPlaying}
                isMuted={isMuted}
                activePart={activePart}
                cues={activeCues}
                cameraMode={cameraMode}
                cameraSettings={cameraSettings}
                manualCropXRatio={manualCropXRatio}
                showSafeZones={showSafeZones}
                onTogglePlay={() => setIsPlaying((p) => !p)}
                onToggleMute={() => setIsMuted((m) => !m)}
                onSeek={(t) => setCurrentTimeSec(t)}
                onCameraModeChange={setCameraMode}
                onManualCropChange={setManualCropXRatio}
                onToggleSafeZones={() => setShowSafeZones((prev) => !prev)}
                onDurationDetected={(dur, w, h) => {
                  setDurationSec(dur);
                  setSourceResolution(`${w}×${h}`);
                }}
                onTimeUpdateFromVideo={(t) => setCurrentTimeSec(t)}
              />
            </div>

            {/* Right 7 cols: Interactive Timeline, Sequential Parts & Production Trigger */}
            <div className="space-y-5 lg:col-span-7">
              <TimelineAndParts
                videoTitle={videoTitle}
                segmentation={segmentation}
                activePartIndex={activePart.partIndex}
                currentTimeSec={currentTimeSec}
                bounds={bounds}
                manualCuts={manualCuts}
                cameraSettings={cameraSettings}
                compact
                onSelectPart={handleSelectPart}
                onBoundsChange={(next) => {
                  setBounds(next);
                  setManualCuts(null);
                }}
                onUpdateCutPoint={handleUpdateCutPoint}
                onResetManualCuts={() => setManualCuts(null)}
                onCameraSettingsChange={setCameraSettings}
              />

              {/* Quick Production Bridge Bar */}
              <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#263042] bg-[#121722] px-4 py-3.5 sm:px-5">
                <div className="text-xs text-[#94A3B8]">
                  <strong className="text-[#F1F5F9]">Pronto para exportar os MP4 finais?</strong>{' '}
                  {isBackendOnline
                    ? 'Motor Python conectado e pronto para renderização frenética 9:16 com selo 5s.'
                    : 'Conecte o backend local ou Google Colab T4 na aba Servidor Python.'}
                </div>
                <button
                  type="button"
                  onClick={() => {
                    if (isBackendOnline && uploadedFile) {
                      setActiveTab('server');
                      handleStartRealRender();
                    } else {
                      setActiveTab('server');
                    }
                  }}
                  className="shrink-0 rounded-md bg-[#F59E0B] px-4 py-2 text-xs font-semibold text-[#0B0E14] transition-colors hover:bg-[#D97706]"
                >
                  {isBackendOnline && uploadedFile
                    ? 'Gerar Cortes Reais (9:16)'
                    : 'Configurar Servidor Python'}
                </button>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'parts' && (
          <TimelineAndParts
            videoTitle={videoTitle}
            segmentation={segmentation}
            activePartIndex={activePart.partIndex}
            currentTimeSec={currentTimeSec}
            bounds={bounds}
            manualCuts={manualCuts}
            cameraSettings={cameraSettings}
            onSelectPart={(part) => {
              handleSelectPart(part);
              setActiveTab('studio');
            }}
            onBoundsChange={(next) => {
              setBounds(next);
              setManualCuts(null);
            }}
            onUpdateCutPoint={handleUpdateCutPoint}
            onResetManualCuts={() => setManualCuts(null)}
            onCameraSettingsChange={setCameraSettings}
          />
        )}

        {activeTab === 'server' && (
          <BackendPanel
            serverUrl={serverUrl}
            onServerUrlChange={handleServerUrlChange}
            health={health}
            healthError={healthError}
            checkingHealth={checkingHealth}
            onCheckHealth={handleCheckHealth}
            uploadedFile={uploadedFile}
            onTriggerUpload={() => fileInputRef.current?.click()}
            speedMode={speedMode}
            onSpeedModeChange={setSpeedMode}
            enableSplitScreen={enableSplitScreen}
            onEnableSplitScreenChange={setEnableSplitScreen}
            activeJob={activeJob}
            jobError={jobError}
            submittingJob={submittingJob}
            onStartRealRender={handleStartRealRender}
            onCancelRealRender={handleCancelRealRender}
          />
        )}
      </main>
    </div>
  );
}
