"""Alinhamento forçado palavra-a-palavra (wav2vec2 CTC opcional) e diagnóstico de blocos musicais."""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

from core.models import Utterance, WordTimestamp

_TOKEN_CLEAN_RE = re.compile(r"[^\wáàâãéêíóôõúçÁÀÂÃÉÊÍÓÔÕÚÇ]", re.UNICODE)


def detect_low_confidence_blocks(
    utterances: list[Utterance],
    total_duration_sec: float,
    *,
    block_sec: float = 60.0,
    logprob_threshold: float = -0.85,
) -> list[tuple[float, float]]:
    """Identifica janelas de 60s com baixa confiança acústica (trilha dramática encobrindo fala)."""
    if total_duration_sec <= 0 or not utterances:
        return []
    blocks: list[tuple[float, float]] = []
    t = 0.0
    while t < total_duration_sec:
        end_t = min(total_duration_sec, t + block_sec)
        in_block = [u for u in utterances if u.end_sec > t and u.start_sec < end_t]
        if in_block:
            mean_lp = sum(u.avg_logprob for u in in_block) / len(in_block)
            if mean_lp < logprob_threshold:
                blocks.append((round(t, 3), round(end_t, 3)))
        t = end_t
    return blocks


def refine_word_timestamps_with_wav2vec2(
    audio_samples: np.ndarray,
    sample_rate: int,
    utterances: list[Utterance],
    *,
    language: str,
    device: str,
    logger: logging.Logger,
) -> list[Utterance]:
    """Refina timestamps de palavras via wav2vec2 CTC se disponível; preserva Whisper se ausente."""
    if not utterances:
        return utterances
    try:
        import torch  # type: ignore
        import torchaudio  # type: ignore
    except Exception:
        logger.debug("torchaudio indisponível; mantendo timestamps nativos do Faster-Whisper.")
        return utterances

    bundle_name = "WAV2VEC2_ASR_BASE_960H" if language.startswith("en") else "VOXPOPULI_ASR_BASE_10K_ES"
    bundle = getattr(torchaudio.pipelines, bundle_name, None)
    if bundle is None:
        return utterances

    try:
        torch_device = torch.device("cuda" if device == "cuda" and torch.cuda.is_available() else "cpu")
        model = bundle.get_model().to(torch_device)
        model.eval()
        labels = bundle.get_labels()
        label_to_id = {ch.lower(): idx for idx, ch in enumerate(labels)}
        blank_id = 0
    except Exception as exc:
        logger.debug("Fallback para timestamps nativos do Whisper (wav2vec2 indisponível: %s).", exc)
        return utterances

    refined: list[Utterance] = []
    try:
        with torch.inference_mode():
            for utt in utterances:
                if not utt.words:
                    refined.append(utt)
                    continue
                s_idx = max(0, int(utt.start_sec * sample_rate))
                e_idx = min(len(audio_samples), int(utt.end_sec * sample_rate))
                if e_idx - s_idx < int(0.15 * sample_rate):
                    refined.append(utt)
                    continue

                wave = torch.from_numpy(audio_samples[s_idx:e_idx].astype(np.float32)).unsqueeze(0).to(torch_device)
                emissions, _ = model(wave)
                log_probs = torch.log_softmax(emissions[0], dim=-1).cpu().numpy()
                n_frames = log_probs.shape[0]
                if n_frames < len(utt.words):
                    refined.append(utt)
                    continue

                # Energia de emissão não-blank para snap fino de bordas de palavra sem perder monotonicidade
                speech_act = 1.0 - np.exp(log_probs[:, blank_id])
                utt_dur_ms = max(1.0, (utt.end_sec - utt.start_sec) * 1000.0)
                new_words: list[WordTimestamp] = []
                prev_end_ms = int(round(utt.start_sec * 1000.0))

                for w in utt.words:
                    clean = _TOKEN_CLEAN_RE.sub("", w.text).lower()
                    if not clean or all(ch not in label_to_id for ch in clean):
                        s_ms = max(prev_end_ms, w.start_ms)
                        e_ms = max(s_ms + 20, w.end_ms)
                        new_words.append(w.model_copy(update={"start_ms": s_ms, "end_ms": e_ms, "aligned": True}))
                        prev_end_ms = e_ms
                        continue

                    rel_s = max(0.0, (w.start_ms - utt.start_sec * 1000.0) / utt_dur_ms)
                    rel_e = min(1.0, (w.end_ms - utt.start_sec * 1000.0) / utt_dur_ms)
                    f_s = max(0, min(n_frames - 1, int(rel_s * n_frames)))
                    f_e = max(f_s + 1, min(n_frames, int(rel_e * n_frames)))

                    # Ajusta início/fim dentro de ±60ms procurando borda ativa CTC
                    pad = max(1, int(0.06 * n_frames / max(0.1, utt.end_sec - utt.start_sec)))
                    win_s = speech_act[max(0, f_s - pad) : min(n_frames, f_s + pad + 1)]
                    win_e = speech_act[max(0, f_e - pad) : min(n_frames, f_e + pad + 1)]
                    adj_s = f_s + (int(np.argmax(win_s)) - min(pad, f_s)) if len(win_s) > 0 else f_s
                    adj_e = f_e + (int(np.argmax(win_e)) - min(pad, f_e)) if len(win_e) > 0 else f_e

                    s_ms = int(round(utt.start_sec * 1000.0 + (adj_s / n_frames) * utt_dur_ms))
                    e_ms = int(round(utt.start_sec * 1000.0 + (max(adj_s + 1, adj_e) / n_frames) * utt_dur_ms))
                    s_ms = max(prev_end_ms, min(w.start_ms + 60, max(w.start_ms - 60, s_ms)))
                    e_ms = max(s_ms + 25, min(w.end_ms + 60, max(w.end_ms - 60, e_ms)))
                    new_words.append(w.model_copy(update={"start_ms": s_ms, "end_ms": e_ms, "aligned": True}))
                    prev_end_ms = e_ms

                refined.append(utt.model_copy(update={"words": new_words}))
    finally:
        del model
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return refined


def estimate_vocal_snr_db(samples: np.ndarray, sample_rate: int, vad_intervals: list[tuple[float, float]]) -> float:
    """Estima SNR vocal em dB comparando energia RMS nos trechos com fala vs. fundo."""
    if len(samples) == 0:
        return 10.0
    speech_mask = np.zeros(len(samples), dtype=bool)
    for s, e in vad_intervals:
        lo = max(0, int(s * sample_rate))
        hi = min(len(samples), int(e * sample_rate))
        if hi > lo:
            speech_mask[lo:hi] = True
    speech = samples[speech_mask]
    noise = samples[~speech_mask]
    if len(speech) < sample_rate // 4 or len(noise) < sample_rate // 4:
        return 12.0
    rms_s = float(np.sqrt(np.mean(speech.astype(np.float64) ** 2)) + 1e-9)
    rms_n = float(np.sqrt(np.mean(noise.astype(np.float64) ** 2)) + 1e-9)
    return round(float(20.0 * np.log10(rms_s / rms_n)), 2)


def run_selective_demucs_on_block(
    input_wav: Path,
    start_sec: float,
    end_sec: float,
    out_dir: Path,
    logger: logging.Logger,
) -> Path | None:
    """Executa Demucs seletivamente em um bloco de 60s caso instalado no ambiente."""
    try:
        import subprocess
        import shutil

        demucs_bin = shutil.which("demucs")
        if not demucs_bin:
            return None
        clip_wav = out_dir / f"block_{int(start_sec)}_{int(end_sec)}.wav"
        ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start_sec:.3f}",
                "-to",
                f"{end_sec:.3f}",
                "-i",
                str(input_wav),
                str(clip_wav),
            ],
            check=True,
            capture_output=True,
            timeout=60,
        )
        subprocess.run(
            [demucs_bin, "--two-stems=vocals", "-o", str(out_dir), str(clip_wav)],
            check=True,
            capture_output=True,
            timeout=180,
        )
        vocals = list(out_dir.rglob("vocals.wav"))
        return vocals[0] if vocals else None
    except Exception as exc:
        logger.debug("Separação Demucs seletiva ignorada: %s", exc)
        return None
