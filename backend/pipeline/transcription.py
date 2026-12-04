"""Estágio S1b: Pré-processamento dramático, Silero VAD, Faster-Whisper e alinhamento palavra-a-palavra."""

from __future__ import annotations

import gc
import logging
import wave
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.signal import butter, sosfiltfilt

from core.config import AcceleratorType, HardwareProfile, JobConfig
from core.exceptions import TranscriptionError
from core.models import MediaMetadata, TranscriptData, Utterance, VadInterval, WordTimestamp
from core.process_manager import CancellationToken
from core.storage import JobWorkspace
from pipeline.audio_align import (
    detect_low_confidence_blocks,
    estimate_vocal_snr_db,
    refine_word_timestamps_with_wav2vec2,
)

ProgressCallback = Callable[[float, str], None]


def _load_wav_mono_float32(wav_path: Path) -> tuple[np.ndarray, int]:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if n_channels > 1:
            arr = arr.reshape(-1, n_channels).mean(axis=1)
        return arr, sr
    except (OSError, wave.Error) as exc:
        raise TranscriptionError(f"Falha ao ler WAV de análise {wav_path}: {exc}", stage="s1b_asr") from exc


def _bandpass_speech_filter(samples: np.ndarray, sr: int) -> np.ndarray:
    if len(samples) < 32:
        return samples
    nyq = 0.5 * sr
    low = max(0.001, min(0.95, 80.0 / nyq))
    high = max(low + 0.01, min(0.99, 7600.0 / nyq))
    sos = butter(4, [low, high], btype="bandpass", output="sos")
    return sosfiltfilt(sos, samples).astype(np.float32)


def _compute_energy_vad(samples: np.ndarray, sr: int) -> list[VadInterval]:
    """Fallback determinístico de VAD baseado em envelope RMS adaptativo."""
    hop = max(1, int(0.02 * sr))
    win = max(hop, int(0.04 * sr))
    if len(samples) < win:
        return []

    energies: list[float] = []
    for i in range(0, len(samples) - win + 1, hop):
        seg = samples[i : i + win]
        energies.append(float(np.sqrt(np.mean(seg * seg)) + 1e-9))

    e_arr = np.asarray(energies, dtype=np.float32)
    noise_floor = float(np.percentile(e_arr, 20))
    thresh = max(0.006, noise_floor * 2.6)

    intervals: list[VadInterval] = []
    active = False
    start_i = 0
    for idx, val in enumerate(e_arr):
        if val >= thresh and not active:
            active = True
            start_i = idx
        elif val < thresh and active:
            active = False
            s_sec = round((start_i * hop) / sr, 3)
            e_sec = round(((idx * hop) + win) / sr, 3)
            if e_sec - s_sec >= 0.18:
                intervals.append(VadInterval(start_sec=s_sec, end_sec=e_sec, mean_prob=0.85))
    if active:
        s_sec = round((start_i * hop) / sr, 3)
        e_sec = round(len(samples) / sr, 3)
        if e_sec - s_sec >= 0.18:
            intervals.append(VadInterval(start_sec=s_sec, end_sec=e_sec, mean_prob=0.85))

    # Mescla gaps < 0.25s
    merged: list[VadInterval] = []
    for iv in intervals:
        if merged and iv.start_sec - merged[-1].end_sec < 0.25:
            merged[-1] = VadInterval(
                start_sec=merged[-1].start_sec,
                end_sec=iv.end_sec,
                mean_prob=round((merged[-1].mean_prob + iv.mean_prob) / 2.0, 3),
            )
        else:
            merged.append(iv)
    return merged


def _detect_silero_vad(samples: np.ndarray, sr: int, logger: logging.Logger) -> list[VadInterval]:
    try:
        import torch  # type: ignore
        from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore

        model = load_silero_vad()
        tensor = torch.from_numpy(samples)
        raw_ts = get_speech_timestamps(
            tensor,
            model,
            sampling_rate=sr,
            threshold=0.45,
            min_speech_duration_ms=200,
            min_silence_duration_ms=250,
            speech_pad_ms=120,
        )
        return [
            VadInterval(
                start_sec=round(item["start"] / sr, 3),
                end_sec=round(max(item["end"], item["start"] + 1) / sr, 3),
                mean_prob=0.92,
            )
            for item in raw_ts
        ]
    except Exception as exc:
        logger.info("Silero VAD indisponível (%s); usando VAD RMS adaptativo.", exc)
        return _compute_energy_vad(samples, sr)


def _utterance_rms_db(samples: np.ndarray, sr: int, start_sec: float, end_sec: float) -> float:
    lo = max(0, int(start_sec * sr))
    hi = min(len(samples), int(end_sec * sr))
    if hi <= lo:
        return -45.0
    seg = samples[lo:hi]
    rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)) + 1e-9)
    return round(float(20.0 * np.log10(rms)), 2)


def _detect_pitch_rise_end(samples: np.ndarray, sr: int, start_sec: float, end_sec: float) -> bool:
    """Heurística de entonação ascendente (interrogativa/suspense) via taxa de cruzamento zero / autocorrelação."""
    dur = end_sec - start_sec
    if dur < 0.45:
        return False
    lo = max(0, int(start_sec * sr))
    hi = min(len(samples), int(end_sec * sr))
    seg = samples[lo:hi]
    if len(seg) < int(0.4 * sr):
        return False
    split = int(len(seg) * 0.7)
    body = seg[:split]
    tail = seg[split:]
    if len(body) < 64 or len(tail) < 64:
        return False
    zcr_body = float(np.mean(np.abs(np.diff(np.signbit(body)))))
    zcr_tail = float(np.mean(np.abs(np.diff(np.signbit(tail)))))
    return zcr_tail > zcr_body * 1.18


def _extract_end_punctuation(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return ""
    if stripped.endswith("..."):
        return "..."
    if stripped[-1] in {".", "!", "?", ";", ","}:
        return stripped[-1]
    return ""


def run_transcription(
    *,
    metadata: MediaMetadata,
    workspace: JobWorkspace,
    config: JobConfig,
    hardware: HardwareProfile,
    models_dir: Path,
    logger: logging.Logger,
    cancel_token: CancellationToken,
    progress_cb: ProgressCallback | None = None,
) -> TranscriptData:
    """Executa filtragem vocal, VAD, Faster-Whisper com timestamps por palavra e liberação de VRAM."""
    cancel_token.raise_if_cancelled(stage="s1b_asr")
    wav_path = Path(metadata.sanitization.audio_analysis_wav)

    if not metadata.source.audio_stream.has_audio:
        logger.warning("Vídeo sem faixa de áudio; gerando transcrição vazia.")
        return TranscriptData(language=config.language, language_probability=1.0, vad_intervals=[], utterances=[])

    if progress_cb:
        progress_cb(5.0, "Carregando áudio 16 kHz e aplicando filtro passa-banda vocal (80–7600 Hz)...")

    raw_samples, sr = _load_wav_mono_float32(wav_path)
    filtered = _bandpass_speech_filter(raw_samples, sr)

    if progress_cb:
        progress_cb(15.0, "Executando detecção de atividade vocal (Silero VAD)...")

    vad_intervals = _detect_silero_vad(filtered, sr, logger)
    snr_db = estimate_vocal_snr_db(filtered, sr, [(iv.start_sec, iv.end_sec) for iv in vad_intervals])

    if progress_cb:
        progress_cb(25.0, f"Carregando Faster-Whisper ({hardware.asr_model} / {hardware.asr_compute_type})...")

    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise TranscriptionError(
            "Pacote 'faster-whisper' não instalado no ambiente Python.",
            stage="s1b_asr",
        ) from exc

    def _preload_cuda12_libs() -> None:
        import ctypes
        import site

        search_roots: list[Path] = []
        for sp in site.getsitepackages():
            nv = Path(sp) / "nvidia"
            if nv.is_dir():
                for sub in ("cublas/lib", "cudnn/lib", "cuda_runtime/lib"):
                    d = nv / sub
                    if d.is_dir():
                        search_roots.append(d)
        for sys_dir in (Path("/usr/local/cuda/lib64"), Path("/usr/local/cuda-12/lib64")):
            if sys_dir.is_dir():
                search_roots.append(sys_dir)

        for root_dir in search_roots:
            for pattern in ("libcublasLt.so.12*", "libcublas.so.12*", "libcudnn*.so*"):
                for lib_path in sorted(root_dir.glob(pattern)):
                    try:
                        ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass

    device = "cuda" if hardware.accelerator == AcceleratorType.CUDA else "cpu"
    if device == "cuda":
        _preload_cuda12_libs()

    utterances: list[Utterance] = []
    word_counter = 0
    detected_lang = config.language
    lang_prob = 1.0
    total_dur = metadata.sanitization.work_video.duration_sec

    def _run_whisper_pass(run_model_name: str, run_device: str, run_compute: str, run_beam: int) -> None:
        nonlocal utterances, word_counter, detected_lang, lang_prob
        utterances = []
        word_counter = 0
        model = WhisperModel(
            run_model_name,
            device=run_device,
            compute_type=run_compute,
            download_root=str(models_dir),
        )
        try:
            segments_gen, info = model.transcribe(
                filtered,
                language=config.language or None,
                beam_size=run_beam,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 250, "speech_pad_ms": 120},
                condition_on_previous_text=True,
            )
            detected_lang = str(getattr(info, "language", config.language) or config.language)
            lang_prob = round(float(getattr(info, "language_probability", 1.0) or 1.0), 4)

            for seg in segments_gen:
                cancel_token.raise_if_cancelled(stage="s1b_asr")
                text = (seg.text or "").strip()
                if not text:
                    continue

                seg_start = max(0.0, float(seg.start))
                seg_end = max(seg_start + 0.05, min(total_dur, float(seg.end)))

                words_out: list[WordTimestamp] = []
                raw_words = list(seg.words or [])
                if raw_words:
                    prev_end_ms = int(round(seg_start * 1000.0))
                    for w in raw_words:
                        w_txt = (w.word or "").strip()
                        if not w_txt:
                            continue
                        s_ms = max(prev_end_ms, int(round(float(w.start) * 1000.0)))
                        e_ms = max(s_ms + 20, int(round(float(w.end) * 1000.0)))
                        words_out.append(
                            WordTimestamp(
                                word_id=word_counter,
                                text=w_txt,
                                start_ms=s_ms,
                                end_ms=e_ms,
                                prob=round(max(0.0, min(1.0, float(getattr(w, "probability", 0.9) or 0.9))), 4),
                                aligned=True,
                            )
                        )
                        word_counter += 1
                        prev_end_ms = e_ms
                else:
                    tokens = text.split()
                    step_ms = max(40.0, ((seg_end - seg_start) * 1000.0) / max(1, len(tokens)))
                    for idx, tok in enumerate(tokens):
                        s_ms = int(round(seg_start * 1000.0 + idx * step_ms))
                        e_ms = int(round(seg_start * 1000.0 + (idx + 1) * step_ms))
                        words_out.append(
                            WordTimestamp(
                                word_id=word_counter,
                                text=tok,
                                start_ms=s_ms,
                                end_ms=max(s_ms + 20, e_ms),
                                prob=0.85,
                                aligned=False,
                            )
                        )
                        word_counter += 1

                utterances.append(
                    Utterance(
                        utterance_id=len(utterances),
                        start_sec=round(seg_start, 3),
                        end_sec=round(seg_end, 3),
                        text=text,
                        end_punctuation=_extract_end_punctuation(text),
                        avg_logprob=round(float(getattr(seg, "avg_logprob", -0.3) or -0.3), 4),
                        rms_energy_db=_utterance_rms_db(filtered, sr, seg_start, seg_end),
                        pitch_rise_end=_detect_pitch_rise_end(filtered, sr, seg_start, seg_end),
                        words=words_out,
                    )
                )

                if progress_cb and total_dur > 0:
                    pct = 30.0 + min(55.0, (seg_end / total_dur) * 55.0)
                    progress_cb(pct, f"Transcrevendo fala ({seg_end:.1f}s / {total_dur:.1f}s)...")
        finally:
            del model
            gc.collect()
            try:
                import torch  # type: ignore

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    try:
        _run_whisper_pass(hardware.asr_model, device, hardware.asr_compute_type, hardware.asr_beam_size)
    except Exception as exc:
        err_msg = str(exc).lower()
        is_cuda_lib_err = device == "cuda" and any(
            tok in err_msg for tok in ("cublas", "cudnn", "cuda", "libcu", "nvrtc")
        )
        if is_cuda_lib_err:
            logger.warning(
                "Biblioteca CUDA indisponível para Faster-Whisper (%s); alternando automaticamente para CPU int8 (small).",
                exc,
            )
            device = "cpu"
            if progress_cb:
                progress_cb(28.0, "Fallback automático Faster-Whisper em CPU (int8)...")
            try:
                _run_whisper_pass("small", "cpu", "int8", 2)
            except Exception as cpu_exc:
                raise TranscriptionError(
                    f"Falha durante transcrição Faster-Whisper (fallback CPU): {cpu_exc}",
                    stage="s1b_asr",
                ) from cpu_exc
        elif isinstance(exc, TranscriptionError):
            raise
        else:
            raise TranscriptionError(f"Falha durante transcrição Faster-Whisper: {exc}", stage="s1b_asr") from exc

    if progress_cb:
        progress_cb(88.0, "Refinando timestamps por palavra e auditando blocos acústicos...")

    low_conf_blocks = detect_low_confidence_blocks(utterances, total_dur)
    if low_conf_blocks and config.enable_vocal_separation:
        logger.info("Detectados %d bloco(s) com música intensa sob fala.", len(low_conf_blocks))

    utterances = refine_word_timestamps_with_wav2vec2(
        filtered,
        sr,
        utterances,
        language=detected_lang,
        device=device,
        logger=logger,
    )

    if not vad_intervals and utterances:
        vad_intervals = [VadInterval(start_sec=u.start_sec, end_sec=u.end_sec, mean_prob=0.9) for u in utterances]

    result = TranscriptData(
        language=detected_lang,
        language_probability=lang_prob,
        vocal_separation_used=bool(config.enable_vocal_separation and low_conf_blocks),
        estimated_vocal_snr_db=snr_db,
        vad_intervals=vad_intervals,
        utterances=utterances,
    )
    logger.info(
        "Transcrição concluída: %d falas, %d palavras, SNR=%.1f dB, idioma=%s (%.2f).",
        len(utterances),
        len(result.all_words()),
        snr_db,
        detected_lang,
        lang_prob,
    )
    if progress_cb:
        progress_cb(100.0, f"Transcrição finalizada ({len(utterances)} falas).")
    return result
