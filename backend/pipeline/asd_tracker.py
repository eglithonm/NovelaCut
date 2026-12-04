"""Estágio S2: Detecção facial (SCRFD/MediaPipe), CLAHE noturno, ByteTrack, MAR/Yaw e ASD."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from core.config import AcceleratorType, HardwareProfile, JobConfig
from core.exceptions import TrackingError
from core.models import (
    FaceObservation,
    FaceTrack,
    FrameActiveSpeaker,
    MediaMetadata,
    ScenesData,
    SceneTrackingData,
    SpeakerTracksData,
    TranscriptData,
)
from core.process_manager import CancellationToken

ProgressCallback = Callable[[float, str], None]


@dataclass(slots=True)
class _RawDetection:
    bbox: tuple[int, int, int, int]
    conf: float
    eye_center: tuple[float, float]
    interocular_px: float
    yaw_deg: float
    mar_norm: float


@dataclass(slots=True)
class _ActiveTrack:
    track_id: str
    bbox: tuple[int, int, int, int]
    velocity: tuple[float, float] = (0.0, 0.0)
    last_frame: int = 0
    lost_frames: int = 0
    mar_history: deque[float] = field(default_factory=lambda: deque(maxlen=24))
    observations: list[FaceObservation] = field(default_factory=list)


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1.0, float(union))


def _apply_night_clahe(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray)) >= 55.0:
        return bgr
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    ycrcb[:, :, 0] = clahe.apply(ycrcb[:, :, 0])
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def _compute_saliency_center_x(bgr: np.ndarray) -> float:
    small = cv2.resize(bgr, (160, 90), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    col_energy = mag.sum(axis=0)
    total = float(col_energy.sum())
    if total <= 1e-6:
        return bgr.shape[1] * 0.5
    xs = np.arange(len(col_energy), dtype=np.float32)
    cx_small = float((xs * col_energy).sum() / total)
    return round((cx_small / 160.0) * bgr.shape[1], 2)


def _estimate_gmc_dx(prev_gray: np.ndarray | None, cur_gray: np.ndarray) -> float:
    if prev_gray is None:
        return 0.0
    pts = cv2.goodFeaturesToTrack(prev_gray, maxCorners=60, qualityLevel=0.05, minDistance=12)
    if pts is None or len(pts) < 8:
        return 0.0
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, pts, None)
    if nxt is None or status is None:
        return 0.0
    valid = status.reshape(-1) == 1
    if int(np.sum(valid)) < 6:
        return 0.0
    dx = nxt[valid, 0, 0] - pts[valid, 0, 0]
    return round(float(np.median(dx)), 3)


class _HybridFaceDetector:
    """Detector facial com SCRFD (InsightFace ONNX) primário, MediaPipe secundário e Haar fallback."""

    def __init__(self, hardware: HardwareProfile, models_dir: Path, logger: logging.Logger) -> None:
        self._logger = logger
        self._backend = "haar"
        self._insight = None
        self._mp_face_det = None
        self._mp_face_mesh = None
        self._haar = None

        try:
            from insightface.app import FaceAnalysis  # type: ignore

            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if hardware.accelerator == AcceleratorType.CUDA
                else ["CPUExecutionProvider"]
            )
            app = FaceAnalysis(name="buffalo_sc", root=str(models_dir), providers=providers)
            app.prepare(ctx_id=0 if hardware.accelerator == AcceleratorType.CUDA else -1, det_size=(640, 640))
            self._insight = app
            self._backend = "scrfd"
            logger.info("Detector facial ativo: SCRFD (InsightFace ONNX, %s).", providers[0])
        except Exception:
            self._insight = None

        try:
            import mediapipe as mp  # type: ignore

            if hasattr(mp, "solutions"):
                if self._insight is None:
                    self._mp_face_det = mp.solutions.face_detection.FaceDetection(
                        model_selection=1, min_detection_confidence=0.45
                    )
                    self._backend = "mediapipe"
                    logger.info("Detector facial ativo: MediaPipe FaceDetection.")
                self._mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=False,
                    min_detection_confidence=0.45,
                )
        except Exception:
            self._mp_face_det = None
            self._mp_face_mesh = None

        if self._insight is None and self._mp_face_det is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(cascade_path)
            self._backend = "haar"
            logger.info("Detector facial fallback ativo: OpenCV HaarCascade.")

    def _measure_roi_mar(self, bgr: np.ndarray, bbox: tuple[int, int, int, int]) -> tuple[float, float, tuple[float, float], float]:
        x, y, w, h = bbox
        fh, fw = bgr.shape[:2]
        pad_x, pad_y = int(w * 0.15), int(h * 0.15)
        rx1, ry1 = max(0, x - pad_x), max(0, y - pad_y)
        rx2, ry2 = min(fw, x + w + pad_x), min(fh, y + h + pad_y)
        roi = bgr[ry1:ry2, rx1:rx2]

        default_eye = (x + w * 0.5, y + h * 0.38)
        default_inter = max(8.0, w * 0.36)

        if roi.size > 0 and self._mp_face_mesh is not None:
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            res = self._mp_face_mesh.process(rgb)
            if res.multi_face_landmarks:
                lm = res.multi_face_landmarks[0].landmark
                rh, rw = roi.shape[:2]

                def _pt(idx: int) -> tuple[float, float]:
                    return (rx1 + lm[idx].x * rw, ry1 + lm[idx].y * rh)

                le, re_pt = _pt(33), _pt(263)
                eye_cx = (le[0] + re_pt[0]) * 0.5
                eye_cy = (le[1] + re_pt[1]) * 0.5
                interocular = max(6.0, float(np.hypot(re_pt[0] - le[0], re_pt[1] - le[1])))

                nose = _pt(1)
                yaw_norm = ((nose[0] - eye_cx) / max(interocular, 1.0)) * 55.0
                yaw_deg = max(-65.0, min(65.0, yaw_norm))

                upper_lip, lower_lip = _pt(13), _pt(14)
                mouth_l, mouth_r = _pt(61), _pt(291)
                mouth_h = float(np.hypot(lower_lip[0] - upper_lip[0], lower_lip[1] - upper_lip[1]))
                mouth_w = max(6.0, float(np.hypot(mouth_r[0] - mouth_l[0], mouth_r[1] - mouth_l[1])))
                cos_yaw = max(0.45, float(np.cos(np.deg2rad(yaw_deg))))
                mar = (mouth_h / mouth_w) / cos_yaw
                return round(float(mar), 4), round(float(yaw_deg), 2), (round(eye_cx, 2), round(eye_cy, 2)), round(interocular, 2)

        # Fallback por energia de gradiente na região inferior do rosto (boca)
        mouth_y1 = max(0, min(fh - 1, y + int(h * 0.62)))
        mouth_y2 = max(mouth_y1 + 1, min(fh, y + int(h * 0.90)))
        mouth_x1 = max(0, min(fw - 1, x + int(w * 0.25)))
        mouth_x2 = max(mouth_x1 + 1, min(fw, x + int(w * 0.75)))
        patch = bgr[mouth_y1:mouth_y2, mouth_x1:mouth_x2]
        if patch.size == 0:
            return 0.05, 0.0, default_eye, default_inter
        g = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        mar_proxy = float(np.std(g)) * 1.4
        return round(mar_proxy, 4), 0.0, default_eye, default_inter

    def detect(self, bgr: np.ndarray) -> list[_RawDetection]:
        fh, fw = bgr.shape[:2]
        out: list[_RawDetection] = []

        # Reduz resolução apenas na etapa de detecção (máx 640px) para acelerar 4-6x sem perder precisão
        scale = 1.0
        det_img = bgr
        if fw > 640:
            scale = 640.0 / float(fw)
            det_img = cv2.resize(bgr, (640, max(2, int(round(fh * scale)))), interpolation=cv2.INTER_AREA)
        inv_scale = 1.0 / scale

        if self._insight is not None:
            faces = self._insight.get(det_img)
            for f in faces:
                x1, y1, x2, y2 = [int(round(v * inv_scale)) for v in f.bbox[:4]]
                x1, y1 = max(0, x1), max(0, y1)
                w, h = max(8, min(fw - x1, x2 - x1)), max(8, min(fh - y1, y2 - y1))
                conf = float(getattr(f, "det_score", 0.85))
                mar, yaw, eye_c, inter = self._measure_roi_mar(bgr, (x1, y1, w, h))
                out.append(_RawDetection((x1, y1, w, h), min(1.0, max(0.0, conf)), eye_c, inter, yaw, mar))
            return out

        if self._mp_face_det is not None:
            rgb = cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB)
            res = self._mp_face_det.process(rgb)
            for det in res.detections or []:
                rb = det.location_data.relative_bounding_box
                x1 = max(0, int(rb.xmin * fw))
                y1 = max(0, int(rb.ymin * fh))
                w = max(8, min(fw - x1, int(rb.width * fw)))
                h = max(8, min(fh - y1, int(rb.height * fh)))
                conf = float(det.score[0]) if det.score else 0.75
                mar, yaw, eye_c, inter = self._measure_roi_mar(bgr, (x1, y1, w, h))
                out.append(_RawDetection((x1, y1, w, h), min(1.0, max(0.0, conf)), eye_c, inter, yaw, mar))
            return out

        if self._haar is not None:
            gray = cv2.cvtColor(det_img, cv2.COLOR_BGR2GRAY)
            rects = self._haar.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(24, 24))
            for (sx1, sy1, sw, sh) in rects:
                x1 = max(0, int(round(sx1 * inv_scale)))
                y1 = max(0, int(round(sy1 * inv_scale)))
                w = max(8, min(fw - x1, int(round(sw * inv_scale))))
                h = max(8, min(fh - y1, int(round(sh * inv_scale))))
                bbox = (x1, y1, w, h)
                mar, yaw, eye_c, inter = self._measure_roi_mar(bgr, bbox)
                out.append(_RawDetection(bbox, 0.78, eye_c, inter, yaw, mar))
        return out

    def close(self) -> None:
        for obj in (self._mp_face_det, self._mp_face_mesh):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass


def _build_vad_frame_mask(transcript: TranscriptData, total_frames: int, fps: float) -> np.ndarray:
    mask = np.zeros(total_frames, dtype=bool)
    for iv in transcript.vad_intervals:
        lo = max(0, int(round(iv.start_sec * fps)))
        hi = min(total_frames, int(round(iv.end_sec * fps)) + 1)
        if hi > lo:
            mask[lo:hi] = True
    return mask


def run_asd_tracking(
    *,
    metadata: MediaMetadata,
    scenes: ScenesData,
    transcript: TranscriptData,
    config: JobConfig,
    hardware: HardwareProfile,
    models_dir: Path,
    logger: logging.Logger,
    cancel_token: CancellationToken,
    progress_cb: ProgressCallback | None = None,
) -> SpeakerTracksData:
    """Rastreia rostos por cena via ByteTrack e estima Active Speaker Score combinando MAR + VAD."""
    work = metadata.sanitization.work_video
    video_path = Path(work.path)
    fps = work.fps_float
    total_frames = work.total_frames
    work_w, work_h = work.width, work.height
    frame_area = float(work_w * work_h)
    fps_target_stride = max(1, int(round(fps / 8.0)))
    stride = max(1, hardware.face_sample_stride, fps_target_stride)
    vad_mask = _build_vad_frame_mask(transcript, total_frames, fps)

    detector = _HybridFaceDetector(hardware, models_dir, logger)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        detector.close()
        raise TrackingError(f"Não foi possível abrir {video_path} para rastreamento facial.", stage="s2_face_asd")

    scene_lookup = np.zeros(total_frames, dtype=np.int32)
    for sc in scenes.scenes:
        scene_lookup[sc.start_frame : sc.end_frame + 1] = sc.scene_id

    scenes_tracking_map: dict[int, list[FrameActiveSpeaker]] = {sc.scene_id: [] for sc in scenes.scenes}
    scene_tracks_map: dict[int, list[_ActiveTrack]] = {sc.scene_id: [] for sc in scenes.scenes}
    scene_gmc_list: dict[int, list[float]] = {sc.scene_id: [] for sc in scenes.scenes}

    active_tracks: list[_ActiveTrack] = []
    next_track_num = 1
    current_scene_id = -1
    prev_small_gray: np.ndarray | None = None

    try:
        frame_idx = 0
        while frame_idx < total_frames:
            if frame_idx % 45 == 0:
                cancel_token.raise_if_cancelled(stage="s2_face_asd")
                if progress_cb and total_frames > 0:
                    pct = min(96.0, (frame_idx / total_frames) * 96.0)
                    progress_cb(pct, f"Rastreando rostos e falante ativo ({frame_idx}/{total_frames})...")

            if not cap.grab():
                break

            sc_id = int(scene_lookup[frame_idx])
            if sc_id != current_scene_id:
                if current_scene_id >= 0:
                    scene_tracks_map[current_scene_id].extend(active_tracks)
                active_tracks = []
                prev_small_gray = None
                current_scene_id = sc_id

            if frame_idx % stride != 0 and frame_idx != scenes.scenes[sc_id].start_frame:
                frame_idx += 1
                continue

            ok, frame = cap.retrieve()
            if not ok:
                break

            small_gray = cv2.cvtColor(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            gmc_dx_small = _estimate_gmc_dx(prev_small_gray, small_gray)
            gmc_dx = round(gmc_dx_small * (work_w / 320.0), 2)
            prev_small_gray = small_gray
            scene_gmc_list[sc_id].append(gmc_dx)

            enhanced = _apply_night_clahe(frame)
            detections = detector.detect(enhanced)

            # ByteTrack em 2 estágios (confiança alta >= 0.55, depois baixa >= 0.30)
            high_dets = [d for d in detections if d.conf >= 0.55]
            low_dets = [d for d in detections if 0.30 <= d.conf < 0.55]

            matched_tracks: set[int] = set()
            matched_high: set[int] = set()
            assignments: list[tuple[_ActiveTrack, _RawDetection]] = []

            for ti, tr in enumerate(active_tracks):
                best_iou = 0.25
                best_di = -1
                pred_bbox = (
                    int(tr.bbox[0] + tr.velocity[0]),
                    int(tr.bbox[1] + tr.velocity[1]),
                    tr.bbox[2],
                    tr.bbox[3],
                )
                for di, det in enumerate(high_dets):
                    if di in matched_high:
                        continue
                    iou = _bbox_iou(pred_bbox, det.bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_di = di
                if best_di >= 0:
                    matched_tracks.add(ti)
                    matched_high.add(best_di)
                    assignments.append((tr, high_dets[best_di]))

            matched_low: set[int] = set()
            for ti, tr in enumerate(active_tracks):
                if ti in matched_tracks:
                    continue
                best_iou = 0.20
                best_di = -1
                for di, det in enumerate(low_dets):
                    if di in matched_low:
                        continue
                    iou = _bbox_iou(tr.bbox, det.bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_di = di
                if best_di >= 0:
                    matched_tracks.add(ti)
                    matched_low.add(best_di)
                    assignments.append((tr, low_dets[best_di]))

            for ti, tr in enumerate(active_tracks):
                if ti not in matched_tracks:
                    tr.lost_frames += stride

            # Novas trilhas para detecções de alta confiança não pareadas
            for di, det in enumerate(high_dets):
                if di in matched_high:
                    continue
                new_tr = _ActiveTrack(
                    track_id=f"s{sc_id}_t{next_track_num}",
                    bbox=det.bbox,
                    last_frame=frame_idx,
                )
                next_track_num += 1
                active_tracks.append(new_tr)
                assignments.append((new_tr, det))

            vad_now = bool(vad_mask[frame_idx])
            frame_scores: list[tuple[str, float]] = []

            max_area_in_frame = max(((d.bbox[2] * d.bbox[3]) for _, d in assignments), default=1)
            for tr, det in assignments:
                vx = (det.bbox[0] - tr.bbox[0]) * 0.5
                vy = (det.bbox[1] - tr.bbox[1]) * 0.5
                tr.velocity = (vx, vy)
                tr.bbox = det.bbox
                tr.last_frame = frame_idx
                tr.lost_frames = 0
                tr.mar_history.append(det.mar_norm)

                mar_var = float(np.var(list(tr.mar_history))) if len(tr.mar_history) >= 3 else 0.0
                area_ratio = (det.bbox[2] * det.bbox[3]) / max(1.0, frame_area)
                rel_area = (det.bbox[2] * det.bbox[3]) / max(1.0, float(max_area_in_frame))
                is_extra = area_ratio < config.camera.min_face_area_ratio or rel_area < config.camera.min_face_relative_ratio

                lip_act = min(1.0, mar_var * 120.0 + det.mar_norm * 0.45)
                size_bonus = min(1.0, area_ratio / 0.035)
                frontal_bonus = max(0.25, 1.0 - abs(det.yaw_deg) / 75.0)

                if is_extra:
                    asd_score = 0.05
                elif vad_now:
                    asd_score = min(1.0, 0.55 * lip_act + 0.25 * size_bonus + 0.20 * frontal_bonus)
                else:
                    asd_score = min(0.45, 0.20 * lip_act + 0.15 * size_bonus + 0.10 * frontal_bonus)

                obs = FaceObservation(
                    frame_idx=frame_idx,
                    bbox=det.bbox,
                    det_conf=round(det.conf, 3),
                    eye_center_px=det.eye_center,
                    interocular_px=det.interocular_px,
                    yaw_deg_est=det.yaw_deg,
                    mar_norm=det.mar_norm,
                    mar_var_400ms=round(mar_var, 5),
                    vad_active=vad_now,
                    asd_score=round(asd_score, 4),
                )
                tr.observations.append(obs)
                if not is_extra:
                    frame_scores.append((tr.track_id, obs.asd_score))

            # Remove trilhas expiradas (> 1.5s perdidas) mantendo-as no histórico da cena
            kept_tracks: list[_ActiveTrack] = []
            max_lost = int(round(fps * 1.5))
            for tr in active_tracks:
                if tr.lost_frames > max_lost:
                    scene_tracks_map[sc_id].append(tr)
                else:
                    kept_tracks.append(tr)
            active_tracks = kept_tracks

            frame_scores.sort(key=lambda item: item[1], reverse=True)
            top_id, top_sc = (frame_scores[0] if frame_scores else (None, 0.0))
            run_id, run_sc = (frame_scores[1] if len(frame_scores) > 1 else (None, 0.0))
            sal_x = _compute_saliency_center_x(frame) if top_id is None else None

            scenes_tracking_map[sc_id].append(
                FrameActiveSpeaker(
                    frame_idx=frame_idx,
                    active_track_id=top_id,
                    top_score=round(top_sc, 4),
                    runner_up_track_id=run_id,
                    runner_up_score=round(run_sc, 4),
                    vad_active=vad_now,
                    gmc_dx=gmc_dx,
                    saliency_center_x=sal_x,
                )
            )
            frame_idx += 1

        if current_scene_id >= 0:
            scene_tracks_map[current_scene_id].extend(active_tracks)
    finally:
        cap.release()
        detector.close()

    scenes_out: list[SceneTrackingData] = []
    total_tracks = 0
    for sc in scenes.scenes:
        raw_tracks = scene_tracks_map.get(sc.scene_id, [])
        tracks_models: list[FaceTrack] = []
        for tr in raw_tracks:
            if not tr.observations:
                continue
            areas = [(o.bbox[2] * o.bbox[3]) / max(1.0, frame_area) for o in tr.observations]
            mean_area = float(np.mean(areas))
            tracks_models.append(
                FaceTrack(
                    track_id=tr.track_id,
                    first_frame=tr.observations[0].frame_idx,
                    last_frame=tr.observations[-1].frame_idx,
                    mean_face_area_ratio=round(min(1.0, mean_area), 5),
                    is_background_extra=mean_area < config.camera.min_face_area_ratio,
                    observations=tr.observations,
                )
            )
        total_tracks += len(tracks_models)
        gmc_vals = scene_gmc_list.get(sc.scene_id, [])
        med_gmc = round(float(np.median(gmc_vals)), 3) if gmc_vals else 0.0
        scenes_out.append(
            SceneTrackingData(
                scene_id=sc.scene_id,
                global_motion_median_dx_px=med_gmc,
                tracks=tracks_models,
                frame_active_speaker=scenes_tracking_map.get(sc.scene_id, []),
            )
        )

    result = SpeakerTracksData(
        sample_stride=stride,
        work_width=work_w,
        work_height=work_h,
        scenes_tracking=scenes_out,
    )
    logger.info("Rastreamento facial e ASD concluído: %d trilhas em %d cenas.", total_tracks, len(scenes_out))
    if progress_cb:
        progress_cb(100.0, f"Rastreamento concluído ({total_tracks} trilhas faciais).")
    return result
