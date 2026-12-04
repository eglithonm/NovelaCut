"""Estágio S1a: Detecção híbrida de cenas (Hard Cut adaptativo, Fade-to-Black e Cross-Dissolve HSV)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from core.exceptions import SceneDetectionError
from core.models import BoundaryType, MediaMetadata, SceneRecord, ScenesData
from core.process_manager import CancellationToken

ProgressCallback = Callable[[float, str], None]


@dataclass(slots=True)
class _CutCandidate:
    frame_idx: int
    boundary_type: BoundaryType
    confidence: float


def _detect_with_pyscenedetect(video_path: Path, min_scene_frames: int) -> list[_CutCandidate]:
    candidates: list[_CutCandidate] = []
    try:
        from scenedetect import AdaptiveDetector, SceneManager, ThresholdDetector, open_video  # type: ignore

        video = open_video(str(video_path))
        sm = SceneManager()
        sm.auto_downscale = True
        sm.add_detector(AdaptiveDetector(adaptive_threshold=3.0, min_scene_len=min_scene_frames))
        sm.add_detector(ThresholdDetector(threshold=12.0, min_scene_len=min_scene_frames))
        sm.detect_scenes(video=video, show_progress=False, frame_skip=1)
        for idx, (start_tc, _) in enumerate(sm.get_scene_list()):
            if idx == 0:
                continue
            candidates.append(_CutCandidate(int(start_tc.get_frames()), BoundaryType.HARD_CUT, 0.92))
    except Exception:
        return []
    return candidates


def _scan_opencv_features(
    video_path: Path,
    total_frames: int,
    fps_float: float,
    *,
    cancel_token: CancellationToken,
    progress_cb: ProgressCallback | None = None,
) -> tuple[list[float], list[_CutCandidate]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SceneDetectionError(f"Não foi possível abrir {video_path} com OpenCV.", stage="s1a_scenes")

    luma_series: list[float] = []
    hist_diffs: list[float] = []
    prev_hist: np.ndarray | None = None
    dissolve_candidates: list[_CutCandidate] = []
    fallback_hard_cuts: list[_CutCandidate] = []
    in_black = False
    black_start = -1

    window_frames = max(6, int(round(fps_float * 0.6)))
    hist_ring: list[np.ndarray] = []

    try:
        frame_idx = 0
        while True:
            if frame_idx % 60 == 0:
                cancel_token.raise_if_cancelled(stage="s1a_scenes")
                if progress_cb and total_frames > 0:
                    pct = 30.0 + min(55.0, (frame_idx / total_frames) * 55.0)
                    progress_cb(pct, f"Analisando transições HSV ({frame_idx}/{total_frames})...")
            ok, frame = cap.read()
            if not ok:
                break

            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            mean_v = float(np.mean(hsv[:, :, 2]))
            luma_series.append(mean_v)

            hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
            cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)

            if prev_hist is not None:
                bhatt = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                hist_diffs.append(bhatt)
            else:
                hist_diffs.append(0.0)
            prev_hist = hist

            hist_ring.append(hist)
            if len(hist_ring) > window_frames:
                older = hist_ring.pop(0)
                long_bhatt = float(cv2.compareHist(older, hist, cv2.HISTCMP_BHATTACHARYYA))
                recent_max = max(hist_diffs[-window_frames:]) if len(hist_diffs) >= window_frames else 0.0
                if long_bhatt >= 0.42 and recent_max < 0.28 and mean_v >= 18.0:
                    dissolve_candidates.append(
                        _CutCandidate(
                            frame_idx=max(1, frame_idx - window_frames // 2),
                            boundary_type=BoundaryType.CROSS_DISSOLVE,
                            confidence=min(0.85, round(long_bhatt, 3)),
                        )
                    )

            if mean_v < 14.0:
                if not in_black:
                    in_black = True
                    black_start = frame_idx
            else:
                if in_black:
                    if frame_idx - black_start >= max(2, int(round(fps_float * 0.12))):
                        dissolve_candidates.append(
                            _CutCandidate(frame_idx, BoundaryType.FADE_FROM_BLACK, 0.90)
                        )
                    in_black = False

            frame_idx += 1
    finally:
        cap.release()

    if len(hist_diffs) > 10:
        arr = np.asarray(hist_diffs, dtype=np.float32)
        win = max(9, int(round(fps_float * 0.8)))
        for idx in range(1, len(arr)):
            lo = max(0, idx - win)
            hi = min(len(arr), idx + win + 1)
            local_med = float(np.median(arr[lo:hi]))
            if arr[idx] >= max(0.32, local_med * 3.2):
                fallback_hard_cuts.append(
                    _CutCandidate(idx, BoundaryType.HARD_CUT, min(0.95, round(float(arr[idx]), 3)))
                )

    return luma_series, dissolve_candidates + fallback_hard_cuts


def _merge_cut_candidates(
    candidates: list[_CutCandidate],
    total_frames: int,
    min_scene_frames: int,
) -> list[_CutCandidate]:
    priority = {
        BoundaryType.FADE_TO_BLACK: 3,
        BoundaryType.FADE_FROM_BLACK: 3,
        BoundaryType.HARD_CUT: 2,
        BoundaryType.CROSS_DISSOLVE: 1,
    }
    valid = [c for c in candidates if min_scene_frames <= c.frame_idx <= total_frames - min_scene_frames]
    valid.sort(key=lambda c: c.frame_idx)

    merged: list[_CutCandidate] = []
    for cand in valid:
        if not merged:
            merged.append(cand)
            continue
        prev = merged[-1]
        if cand.frame_idx - prev.frame_idx < min_scene_frames:
            cand_rank = (priority.get(cand.boundary_type, 0), cand.confidence)
            prev_rank = (priority.get(prev.boundary_type, 0), prev.confidence)
            if cand_rank > prev_rank:
                merged[-1] = cand
        else:
            merged.append(cand)
    return merged


def run_scene_detection(
    *,
    metadata: MediaMetadata,
    logger: logging.Logger,
    cancel_token: CancellationToken,
    progress_cb: ProgressCallback | None = None,
    min_scene_duration_sec: float = 0.40,
) -> ScenesData:
    """Detecta todos os cortes de câmera garantindo cobertura contígua 0..total_frames-1."""
    work = metadata.sanitization.work_video
    video_path = Path(work.path)
    fps = work.fps_float
    total_frames = work.total_frames
    min_scene_frames = max(2, int(round(min_scene_duration_sec * fps)))

    if progress_cb:
        progress_cb(8.0, "Executando detectores Adaptive + Threshold (PySceneDetect)...")

    cancel_token.raise_if_cancelled(stage="s1a_scenes")
    psd_candidates = _detect_with_pyscenedetect(video_path, min_scene_frames)

    luma_series, ocv_candidates = _scan_opencv_features(
        video_path,
        total_frames,
        fps,
        cancel_token=cancel_token,
        progress_cb=progress_cb,
    )

    if psd_candidates:
        dissolves_and_fades = [c for c in ocv_candidates if c.boundary_type != BoundaryType.HARD_CUT]
        all_candidates = psd_candidates + dissolves_and_fades
    else:
        all_candidates = ocv_candidates

    merged = _merge_cut_candidates(all_candidates, total_frames, min_scene_frames)

    boundaries = [0] + [c.frame_idx for c in merged] + [total_frames]
    cut_map = {c.frame_idx: c for c in merged}

    scenes: list[SceneRecord] = []
    for scene_idx in range(len(boundaries) - 1):
        start_f = boundaries[scene_idx]
        end_f = boundaries[scene_idx + 1] - 1
        if end_f < start_f:
            continue

        start_sec = round(start_f / fps, 6)
        end_sec = round((end_f + 1) / fps, 6)
        dur_sec = round(max(1.0 / fps, end_sec - start_sec), 6)

        in_cand = cut_map.get(start_f)
        out_cand = cut_map.get(end_f + 1)

        b_in = BoundaryType.VIDEO_START if start_f == 0 else (in_cand.boundary_type if in_cand else BoundaryType.HARD_CUT)
        b_out = (
            BoundaryType.VIDEO_END
            if end_f == total_frames - 1
            else (out_cand.boundary_type if out_cand else BoundaryType.HARD_CUT)
        )
        conf = out_cand.confidence if out_cand else (in_cand.confidence if in_cand else 1.0)

        luma_slice = luma_series[start_f : min(len(luma_series), end_f + 1)]
        mean_luma = round(float(np.mean(luma_slice)), 2) if luma_slice else 64.0
        is_black = mean_luma < 14.0

        scenes.append(
            SceneRecord(
                scene_id=len(scenes),
                start_frame=start_f,
                end_frame=end_f,
                start_sec=start_sec,
                end_sec=end_sec,
                duration_sec=dur_sec,
                boundary_in_type=b_in,
                boundary_out_type=b_out,
                transition_confidence=conf,
                mean_luma=mean_luma,
                is_black_segment=is_black,
            )
        )

    result = ScenesData(
        fps_float=fps,
        total_frames=total_frames,
        min_scene_duration_sec=min_scene_duration_sec,
        scenes=scenes,
    )
    logger.info("Detecção de cenas concluída: %d cenas detectadas em %d frames.", len(scenes), total_frames)
    if progress_cb:
        progress_cb(100.0, f"{len(scenes)} cenas detectadas.")
    return result
