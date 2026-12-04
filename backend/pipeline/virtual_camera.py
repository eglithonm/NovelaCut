"""Estágio S3a: Câmera Virtual Frenética 9:16 (100% em movimento + zoom agressivo 80% no rosto)."""

from __future__ import annotations

import logging
import math

import numpy as np

from core.config import FallbackNoFaceMode, VirtualCameraConfig
from core.models import (
    CameraFrame,
    CameraFSMState,
    CameraPathData,
    FaceObservation,
    MediaMetadata,
    RenderMode,
    ScenesData,
    SpeakerTracksData,
)

# Multiplicadores de duração dos 8 beats para cadência frenética orgânica e imprevisível
_BEAT_WEIGHTS = (0.85, 0.72, 1.05, 0.78, 0.92, 0.68, 1.10, 0.80)


def _floor_even(v: int) -> int:
    return max(2, v - (v % 2))


def _clamp_crop_x(center_x: float, crop_w: int, work_w: int) -> int:
    x = int(round(center_x - crop_w * 0.5))
    return max(0, min(work_w - crop_w, x))


def _clamp_crop_y(center_y: float, crop_h: int, work_h: int) -> int:
    y = int(round(center_y - crop_h * 0.5))
    return max(0, min(work_h - crop_h, y))


def _ease_out_cubic(u: float) -> float:
    c = max(0.0, min(1.0, u))
    inv = 1.0 - c
    return 1.0 - inv * inv * inv


def _ease_in_out_cubic(u: float) -> float:
    c = max(0.0, min(1.0, u))
    return 4.0 * c * c * c if c < 0.5 else 1.0 - ((-2.0 * c + 2.0) ** 3) / 2.0


def _snap_curve(u: float, snap_fraction: float = 0.14) -> float:
    """Transição brusca/agressiva que atinge o alvo em ~14% do beat."""
    if u <= 0.0:
        return 0.0
    if u >= snap_fraction:
        return 1.0
    return _ease_out_cubic(u / max(1e-4, snap_fraction))


def _compute_crop_dims_for_zoom(
    zoom: float,
    base_crop_w: int,
    base_crop_h: int,
    work_w: int,
    work_h: int,
) -> tuple[int, int]:
    """Calcula (crop_w, crop_h) pares em proporção 9:16 exata para o fator de zoom solicitado."""
    safe_zoom = max(1.0, float(zoom))
    aspect = base_crop_w / max(1.0, float(base_crop_h))
    min_h = min(work_h, max(160, _floor_even(int(round(base_crop_h * 0.26)))))
    raw_h = int(round(base_crop_h / safe_zoom))
    crop_h = _floor_even(max(min_h, min(work_h, raw_h)))
    raw_w = int(round(crop_h * aspect))
    crop_w = _floor_even(max(90, min(work_w, raw_w)))
    # Reajusta crop_h se crop_w foi limitado por work_w
    if crop_w == _floor_even(work_w) and crop_h > work_h:
        crop_h = _floor_even(work_h)
    return crop_w, crop_h


def _resolve_beat_phase(t_sec: float, beat_sec: float) -> tuple[int, float]:
    """Mapeia tempo contínuo t_sec para (beat_idx 0..7, progresso local u em [0, 1))."""
    durations = [max(0.35, beat_sec * w) for w in _BEAT_WEIGHTS]
    cycle_len = sum(durations)
    local_t = t_sec % cycle_len
    acc = 0.0
    for idx, dur in enumerate(durations):
        if local_t < acc + dur or idx == len(durations) - 1:
            u = max(0.0, min(0.9999, (local_t - acc) / max(1e-4, dur)))
            return idx, u
        acc += dur
    return 0, 0.0


def evaluate_frenetic_motion(
    *,
    t_sec: float,
    face_width_px: float | None,
    base_crop_w: int,
    cfg: VirtualCameraConfig,
) -> tuple[float, float, float]:
    """Retorna (zoom_factor, pan_x_norm, pan_y_norm) para movimento frenético 100% contínuo.

    - Quando há rosto detectado, calcula zoom para que o rosto ocupe ~cfg.face_fill_ratio (80%)
      da largura da tela 9:16 durante os punch-ins agressivos.
    - Alterna bruscamente entre close-up 80% no rosto, zoom afastado súbito, rampas rápidas de
      aproximação/afastamento, chicotadas esquerda<->direita e inclinações cima<->baixo.
    """
    min_z = max(1.0, cfg.frenetic_min_zoom)
    max_z = max(min_z + 0.4, cfg.frenetic_max_zoom)

    if face_width_px is not None and face_width_px > 12.0:
        # crop_w desejado = face_w / 0.80 => zoom = base_crop_w / crop_w
        target_crop_w = face_width_px / max(0.35, min(0.95, cfg.face_fill_ratio))
        raw_face_zoom = base_crop_w / max(1.0, target_crop_w)
        face_zoom = max(min(max_z, max(min_z + 0.65, 1.85)), min(max_z, raw_face_zoom))
    else:
        face_zoom = min(max_z, max(min_z + 0.95, 2.25))

    mid_zoom = min_z + (face_zoom - min_z) * 0.45
    beat_idx, u = _resolve_beat_phase(t_sec, cfg.frenetic_beat_sec)

    # Coreografia de 8 beats: zoom brusco no rosto <-> zoom afastado <-> pans R/L & U/D
    if beat_idx == 0:
        # Slam abrupto no rosto (80% da tela) + push-in contínuo + varredura L->R
        snap = _snap_curve(u, 0.12)
        base_zoom = min_z + (face_zoom - min_z) * snap + 0.14 * u
        pan_x = -0.75 + 1.50 * _ease_in_out_cubic(u)
        pan_y = -0.55 + 1.10 * u
    elif beat_idx == 1:
        # Zoom afastado súbito + virada agressiva Direita -> Esquerda + Cima -> Baixo
        snap = _snap_curve(u, 0.14)
        base_zoom = face_zoom - (face_zoom - min_z) * snap - 0.04 * math.sin(math.pi * u)
        pan_x = 0.95 - 1.90 * _ease_out_cubic(u)
        pan_y = -0.85 + 1.70 * _ease_in_out_cubic(u)
    elif beat_idx == 2:
        # Rampa agressiva de zoom aproximando no rosto + virada Esquerda -> Direita + Baixo -> Cima
        ramp = _ease_in_out_cubic(u)
        base_zoom = min_z + (face_zoom - min_z) * ramp
        pan_x = -0.90 + 1.80 * ramp
        pan_y = 0.80 - 1.55 * ramp
    elif beat_idx == 3:
        # Duplo punch: afasta bruscamente para plano médio e bate de volta >80% no rosto
        if u < 0.42:
            s = _snap_curve(u / 0.42, 0.25)
            base_zoom = face_zoom - (face_zoom - mid_zoom) * s
            pan_x = 0.60 - 1.10 * (u / 0.42)
            pan_y = -0.45 + 0.90 * (u / 0.42)
        else:
            u2 = (u - 0.42) / 0.58
            s = _snap_curve(u2, 0.18)
            base_zoom = mid_zoom + (min(max_z, face_zoom * 1.06) - mid_zoom) * s
            pan_x = -0.50 + 1.05 * u2
            pan_y = 0.45 - 0.95 * u2
    elif beat_idx == 4:
        # Rampa agressiva de zoom diminuindo (afastando) + varredura Direita -> Esquerda + mergulho vertical
        ramp = _ease_out_cubic(u)
        base_zoom = face_zoom - (face_zoom - min_z) * ramp
        pan_x = 0.85 - 1.75 * ramp
        pan_y = -0.75 + 1.55 * ramp
    elif beat_idx == 5:
        # Slam instantâneo no rosto (80%) + tilt vertical Baixo -> Cima + balanço horizontal
        snap = _snap_curve(u, 0.12)
        base_zoom = min_z + (face_zoom - min_z) * snap + 0.10 * math.sin(math.pi * u)
        pan_x = -0.65 * math.cos(math.pi * u)
        pan_y = 0.90 - 1.80 * _ease_in_out_cubic(u)
    elif beat_idx == 6:
        # Zig-zag frenético Esquerda -> Direita -> Esquerda + bombeamento agressivo de zoom
        pulse = 0.5 - 0.5 * math.cos(2.0 * math.pi * u)
        base_zoom = min_z + (face_zoom - min_z) * (0.25 + 0.65 * pulse)
        pan_x = math.sin(2.0 * math.pi * u) * 0.95
        pan_y = math.cos(2.0 * math.pi * u) * 0.80
    else:
        # Beat 7: Zoom máximo extremo nos olhos -> recuo brusco no final do ciclo
        if u < 0.72:
            u1 = u / 0.72
            s = _snap_curve(u1, 0.16)
            base_zoom = mid_zoom + (min(max_z, face_zoom * 1.08) - mid_zoom) * s
            pan_x = 0.70 - 1.35 * u1
            pan_y = -0.65 + 1.25 * u1
        else:
            u2 = (u - 0.72) / 0.28
            s = _snap_curve(u2, 0.45)
            base_zoom = min(max_z, face_zoom * 1.08) - (face_zoom - min_z) * s
            pan_x = -0.65 + 1.30 * u2
            pan_y = 0.60 - 1.20 * u2

    # Camada cinética contínua (impede qualquer frame parado/estático entre batidas)
    kinetic_zoom = 0.055 * math.sin(2.0 * math.pi * t_sec * 1.73) + 0.03 * math.cos(2.0 * math.pi * t_sec * 3.11)
    kinetic_x = 0.12 * math.sin(2.0 * math.pi * t_sec * 1.37) + 0.07 * math.sin(2.0 * math.pi * t_sec * 2.83)
    kinetic_y = 0.12 * math.cos(2.0 * math.pi * t_sec * 1.61) + 0.06 * math.sin(2.0 * math.pi * t_sec * 2.47)

    final_zoom = max(min_z, min(max_z, base_zoom + kinetic_zoom))
    final_pan_x = max(-1.0, min(1.0, pan_x + kinetic_x))
    final_pan_y = max(-1.0, min(1.0, pan_y + kinetic_y))
    return final_zoom, final_pan_x, final_pan_y


def rts_zero_phase_smooth(
    measurements: np.ndarray,
    dt: float,
    q_var: float,
    r_var: float,
) -> np.ndarray:
    """Rauch-Tung-Striebel (Kalman Smoother) bidirecional zero-phase para posição 1D."""
    n = len(measurements)
    if n <= 2:
        return measurements.copy()

    F = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
    H = np.array([[1.0, 0.0]], dtype=np.float64)
    Q = q_var * np.array([[0.25 * dt**4, 0.5 * dt**3], [0.5 * dt**3, dt**2]], dtype=np.float64)
    R = np.array([[max(1e-6, r_var)]], dtype=np.float64)

    x_filt = np.zeros((n, 2), dtype=np.float64)
    P_filt = np.zeros((n, 2, 2), dtype=np.float64)
    x_pred = np.zeros((n, 2), dtype=np.float64)
    P_pred = np.zeros((n, 2, 2), dtype=np.float64)

    x = np.array([float(measurements[0]), 0.0], dtype=np.float64)
    P = np.diag([r_var, r_var])

    for k in range(n):
        if k > 0:
            x = F @ x
            P = F @ P @ F.T + Q
        x_pred[k] = x
        P_pred[k] = P

        z = float(measurements[k])
        y = z - (H @ x)[0]
        S = float((H @ P @ H.T + R)[0, 0])
        K = (P @ H.T)[:, 0] / max(S, 1e-9)
        x = x + K * y
        P = (np.eye(2) - np.outer(K, H[0])) @ P
        x_filt[k] = x
        P_filt[k] = P

    x_smooth = x_filt.copy()
    for k in range(n - 2, -1, -1):
        P_next_pred = P_pred[k + 1]
        try:
            G = P_filt[k] @ F.T @ np.linalg.inv(P_next_pred)
        except np.linalg.LinAlgError:
            G = np.zeros((2, 2), dtype=np.float64)
        x_smooth[k] = x_filt[k] + G @ (x_smooth[k + 1] - x_pred[k + 1])

    lo = float(np.min(measurements))
    hi = float(np.max(measurements))
    return np.clip(x_smooth[:, 0], lo, hi)


def _interpolate_track_observations(
    obs_list: list[FaceObservation],
    start_f: int,
    end_f: int,
) -> dict[int, tuple[float, float, float, float, float, float]]:
    """Retorna {frame_idx: (cx, cy, eye_y, bw, bh, yaw_deg)} interpolado para todos os frames da cena."""
    if not obs_list:
        return {}
    obs_sorted = sorted(obs_list, key=lambda o: o.frame_idx)
    f_arr = np.array([o.frame_idx for o in obs_sorted], dtype=np.float64)
    cx_arr = np.array([o.bbox[0] + o.bbox[2] * 0.5 for o in obs_sorted], dtype=np.float64)
    cy_arr = np.array([o.bbox[1] + o.bbox[3] * 0.5 for o in obs_sorted], dtype=np.float64)
    ey_arr = np.array([o.eye_center_px[1] for o in obs_sorted], dtype=np.float64)
    bw_arr = np.array([max(16.0, float(o.bbox[2])) for o in obs_sorted], dtype=np.float64)
    bh_arr = np.array([max(16.0, float(o.bbox[3])) for o in obs_sorted], dtype=np.float64)
    yaw_arr = np.array([o.yaw_deg_est for o in obs_sorted], dtype=np.float64)

    query = np.arange(start_f, end_f + 1, dtype=np.float64)
    icx = np.interp(query, f_arr, cx_arr)
    icy = np.interp(query, f_arr, cy_arr)
    iey = np.interp(query, f_arr, ey_arr)
    ibw = np.interp(query, f_arr, bw_arr)
    ibh = np.interp(query, f_arr, bh_arr)
    iyaw = np.interp(query, f_arr, yaw_arr)

    return {
        int(query[i]): (
            float(icx[i]),
            float(icy[i]),
            float(iey[i]),
            float(ibw[i]),
            float(ibh[i]),
            float(iyaw[i]),
        )
        for i in range(len(query))
    }


def _compute_split_secondary(
    obs_b: tuple[float, float, float, float, float, float],
    crop_w: int,
    crop_h: int,
    work_w: int,
    work_h: int,
) -> tuple[int, int, int, int]:
    sub_h = _floor_even(max(64, min(work_h, crop_h // 2)))
    sub_w = _floor_even(min(work_w, crop_w))
    sx = _clamp_crop_x(obs_b[0], sub_w, work_w)
    sy = _clamp_crop_y(obs_b[2] + sub_h * 0.10, sub_h, work_h)
    return (sx, sy, sub_w, sub_h)


def _apply_frenetic_frame_crop(
    *,
    anchor_x: float,
    anchor_y: float,
    eye_y: float | None,
    face_w: float | None,
    t_sec: float,
    base_crop_w: int,
    base_crop_h: int,
    work_w: int,
    work_h: int,
    cfg: VirtualCameraConfig,
) -> tuple[int, int, int, int]:
    """Aplica zoom agressivo no rosto (~80%) + pans L<->R e U<->D frenéticos em um frame."""
    if not cfg.frenetic_motion:
        fx = _clamp_crop_x(anchor_x, base_crop_w, work_w)
        fy = _clamp_crop_y(anchor_y, base_crop_h, work_h)
        return fx, fy, base_crop_w, base_crop_h

    zoom, pan_x_norm, pan_y_norm = evaluate_frenetic_motion(
        t_sec=t_sec,
        face_width_px=face_w,
        base_crop_w=base_crop_w,
        cfg=cfg,
    )
    crop_w, crop_h = _compute_crop_dims_for_zoom(
        zoom=zoom,
        base_crop_w=base_crop_w,
        base_crop_h=base_crop_h,
        work_w=work_w,
        work_h=work_h,
    )

    # Em close-up forte no rosto (~80% da largura), mantém o rosto bem enquadrado
    # enquanto ainda aplica balanço cinético vivo; em planos afastados, amplia o pan L<->R e U<->D.
    if face_w is not None and face_w > 12.0:
        face_ratio_in_crop = min(1.0, face_w / max(1.0, float(crop_w)))
        # Quanto maior a ocupação do rosto, menor a folga lateral para não cortar o rosto fora da tela
        lateral_guard = max(0.18, 1.0 - face_ratio_in_crop * 0.82)
        pan_dx = pan_x_norm * (crop_w * cfg.frenetic_pan_x_amp * lateral_guard)
        # Centraliza verticalmente perto do rosto/olhos quando o rosto domina a tela
        if eye_y is not None:
            vertical_base_y = eye_y + crop_h * (0.5 - cfg.eye_line_target_ratio) * (1.0 - 0.45 * face_ratio_in_crop)
        else:
            vertical_base_y = anchor_y
        pan_dy = pan_y_norm * (crop_h * cfg.frenetic_pan_y_amp * max(0.32, lateral_guard))
        target_x = anchor_x + pan_dx
        target_y = vertical_base_y + pan_dy
    else:
        # Sem rosto detectado: varredura frenética ampla no quadro 16:9 inteiro (L<->R e U<->D)
        avail_x = max(crop_w * cfg.frenetic_pan_x_amp, (work_w - crop_w) * 0.44)
        avail_y = max(crop_h * cfg.frenetic_pan_y_amp, (work_h - crop_h) * 0.44)
        target_x = anchor_x + pan_x_norm * avail_x
        target_y = anchor_y + pan_y_norm * avail_y

    fx = _clamp_crop_x(target_x, crop_w, work_w)
    fy = _clamp_crop_y(target_y, crop_h, work_h)
    return fx, fy, crop_w, crop_h


def run_virtual_camera(
    *,
    metadata: MediaMetadata,
    scenes: ScenesData,
    speaker_tracks: SpeakerTracksData,
    cfg: VirtualCameraConfig,
    logger: logging.Logger | None = None,
) -> CameraPathData:
    """Calcula trajetória frenética 9:16 por cena: 100% em movimento + zoom agressivo 80% no rosto."""
    work = metadata.sanitization.work_video
    geom = metadata.sanitization.vertical_crop_geometry
    work_w, work_h = work.width, work.height
    base_crop_w, base_crop_h = geom.crop_w, geom.crop_h
    fps = work.fps_float
    total_frames = work.total_frames
    dt = 1.0 / max(1.0, fps)

    tracking_by_scene = {st.scene_id: st for st in speaker_tracks.scenes_tracking}
    all_frames: list[CameraFrame] = []
    virtual_cuts_frames: list[int] = []

    min_hold_frames = max(1, int(round(cfg.min_hold_sec * fps)))
    confirm_frames = max(1, int(round(cfg.confirm_window_sec * fps)))

    # Mesmo vídeos já verticais recebem movimento frenético contínuo (zoom in/out + pans)
    if geom.is_already_vertical and not cfg.frenetic_motion:
        frames = [
            CameraFrame(
                frame_idx=fi,
                scene_id=0,
                fsm_state=CameraFSMState.PASSTHROUGH_VERTICAL,
                active_track_id=None,
                render_mode=RenderMode.PASSTHROUGH_VERTICAL,
                crop_x=0,
                crop_y=0,
                crop_w=base_crop_w,
                crop_h=base_crop_h,
            )
            for fi in range(total_frames)
        ]
        return CameraPathData(
            work_width=work_w,
            work_height=work_h,
            base_crop_w=base_crop_w,
            base_crop_h=base_crop_h,
            fps_float=fps,
            total_frames=total_frames,
            virtual_cuts_frames=[],
            frames=frames,
        )

    for sc in scenes.scenes:
        sc_len = sc.end_frame - sc.start_frame + 1
        st = tracking_by_scene.get(sc.scene_id)
        center_default_x = work_w * 0.5
        center_default_y = work_h * 0.5

        track_interp: dict[str, dict[int, tuple[float, float, float, float, float, float]]] = {}
        fas_by_frame: dict[int, tuple[str | None, float, str | None, float, float | None, float]] = {}

        if st is not None:
            for tr in st.tracks:
                if not tr.is_background_extra and tr.observations:
                    track_interp[tr.track_id] = _interpolate_track_observations(
                        tr.observations, sc.start_frame, sc.end_frame
                    )
            for fas in st.frame_active_speaker:
                fas_by_frame[fas.frame_idx] = (
                    fas.active_track_id,
                    fas.top_score,
                    fas.runner_up_track_id,
                    fas.runner_up_score,
                    fas.saliency_center_x,
                    fas.gmc_dx,
                )

        # Preenche cada frame da cena com último FrameActiveSpeaker amostrado
        expanded_fas: list[tuple[str | None, float, str | None, float, float | None, float]] = []
        last_fas = (None, 0.0, None, 0.0, center_default_x, 0.0)
        for fi in range(sc.start_frame, sc.end_frame + 1):
            if fi in fas_by_frame:
                last_fas = fas_by_frame[fi]
            expanded_fas.append(last_fas)

        # Execução da Máquina de Estados (FSM) dentro da cena (sem congelar cenas curtas!)
        raw_cx = np.zeros(sc_len, dtype=np.float64)
        raw_cy = np.zeros(sc_len, dtype=np.float64)
        face_widths: list[float | None] = [None] * sc_len
        eye_ys: list[float | None] = [None] * sc_len
        states: list[CameraFSMState] = []
        active_ids: list[str | None] = []
        render_modes: list[RenderMode] = []
        split_boxes: list[tuple[int, int, int, int] | None] = []
        segment_breaks: list[int] = [0]

        locked_id: str | None = next((item[0] for item in expanded_fas if item[0] in track_interp), None)
        locked_since = 0
        challenger_id: str | None = None
        challenger_streak = 0
        pan_active = False
        pan_start_x = center_default_x
        pan_target_x = center_default_x
        pan_start_i = 0
        pan_dur_frames = 1

        cur_x = center_default_x
        cur_y = center_default_y
        if locked_id is not None and sc.start_frame in track_interp[locked_id]:
            p0 = track_interp[locked_id][sc.start_frame]
            cur_x = p0[0] + math.copysign(base_crop_w * cfg.lead_room_ratio, p0[5]) if abs(p0[5]) > 12 else p0[0]
            cur_y = p0[1]

        for local_i in range(sc_len):
            fi = sc.start_frame + local_i
            top_id, top_sc, run_id, run_sc, sal_x, gmc_dx = expanded_fas[local_i]
            deadzone_px = base_crop_w * (
                cfg.gmc_deadzone_ratio if abs(gmc_dx) >= cfg.gmc_pan_threshold_px_per_frame else cfg.deadzone_ratio
            )

            mode = RenderMode.SINGLE_CROP
            split_box: tuple[int, int, int, int] | None = None

            # Split-screen opcional quando 2 falantes competem intensamente
            if (
                cfg.enable_split_screen
                and top_id in track_interp
                and run_id in track_interp
                and run_id != top_id
                and top_sc >= 0.45
                and run_sc >= 0.40
                and abs(top_sc - run_sc) < 0.12
            ):
                p_a = track_interp[top_id][fi]
                p_b = track_interp[run_id][fi]
                if abs(p_a[0] - p_b[0]) > base_crop_w * 0.65:
                    mode = RenderMode.SPLIT_SCREEN_VERTICAL
                    split_box = _compute_split_secondary(p_b, base_crop_w, base_crop_h, work_w, work_h)
                    cur_x = p_a[0]
                    cur_y = p_a[1]
                    raw_cx[local_i], raw_cy[local_i] = cur_x, cur_y
                    face_widths[local_i] = p_a[3]
                    eye_ys[local_i] = p_a[2]
                    states.append(CameraFSMState.FALLBACK_MULTI)
                    active_ids.append(top_id)
                    render_modes.append(mode)
                    split_boxes.append(split_box)
                    continue

            # Nenhum rosto disponível no frame
            if locked_id is None and (top_id is None or top_id not in track_interp):
                if cfg.fallback_no_face == FallbackNoFaceMode.SALIENCY_CENTER and sal_x is not None:
                    cur_x = sal_x
                elif cfg.fallback_no_face == FallbackNoFaceMode.STATIC_CENTER:
                    cur_x = center_default_x
                raw_cx[local_i], raw_cy[local_i] = cur_x, center_default_y
                states.append(CameraFSMState.FALLBACK_NO_FACE)
                active_ids.append(None)
                render_modes.append(mode)
                split_boxes.append(None)
                continue

            if locked_id is None and top_id in track_interp:
                locked_id = top_id
                locked_since = local_i

            # Avaliação rápida de troca de falante com histerese curta
            state = CameraFSMState.LOCKED_SPEAKER if local_i > 0 else CameraFSMState.SCENE_INIT
            if top_id is not None and top_id in track_interp and top_id != locked_id:
                held_enough = (local_i - locked_since) >= min_hold_frames
                locked_score = run_sc if run_id == locked_id else 0.0
                margin_ok = (top_sc - locked_score) >= cfg.score_margin and top_sc >= max(
                    0.22, locked_score * cfg.score_ratio_min
                )

                if held_enough and margin_ok:
                    if challenger_id == top_id:
                        challenger_streak += 1
                    else:
                        challenger_id = top_id
                        challenger_streak = 1
                    state = CameraFSMState.HOLD_HYSTERESIS

                    if challenger_streak >= confirm_frames:
                        target_pt = track_interp[top_id][fi]
                        target_x = target_pt[0]
                        dist = abs(target_x - cur_x)
                        locked_id = top_id
                        locked_since = local_i
                        challenger_id = None
                        challenger_streak = 0

                        if dist <= base_crop_w * cfg.pan_distance_threshold_ratio:
                            pan_active = True
                            pan_start_x = cur_x
                            pan_target_x = target_x
                            pan_start_i = local_i
                            speed_px_s = max(80.0, base_crop_w * cfg.pan_max_speed_ratio)
                            dur_s = max(cfg.pan_min_sec, min(cfg.pan_max_sec, dist / speed_px_s))
                            pan_dur_frames = max(2, int(round(dur_s * fps)))
                            state = CameraFSMState.SMOOTH_PAN
                        else:
                            pan_active = False
                            cur_x = target_x
                            cur_y = target_pt[1]
                            state = CameraFSMState.VIRTUAL_HARD_CUT
                            segment_breaks.append(local_i)
                            virtual_cuts_frames.append(fi)
                else:
                    challenger_id = None
                    challenger_streak = 0
            else:
                challenger_id = None
                challenger_streak = 0

            # Atualiza âncora facial durante whip pan ou rastreamento direto
            if pan_active:
                u = min(1.0, (local_i - pan_start_i) / max(1, pan_dur_frames))
                ease = _ease_in_out_cubic(u)
                if locked_id in track_interp and fi in track_interp[locked_id]:
                    pt = track_interp[locked_id][fi]
                    pan_target_x = pt[0]
                    cur_y = pt[1]
                    face_widths[local_i] = pt[3]
                    eye_ys[local_i] = pt[2]
                cur_x = pan_start_x + (pan_target_x - pan_start_x) * ease
                state = CameraFSMState.SMOOTH_PAN
                if u >= 1.0:
                    pan_active = False
            elif locked_id in track_interp and fi in track_interp[locked_id]:
                px, py, ey, bw, _bh, yaw = track_interp[locked_id][fi]
                lead = (base_crop_w * cfg.lead_room_ratio) if abs(yaw) > 12 else 0.0
                target_x = px + (lead if yaw > 0 else (-lead if yaw < 0 else 0.0))
                if abs(target_x - cur_x) > deadzone_px:
                    sign = 1.0 if target_x > cur_x else -1.0
                    cur_x = target_x - sign * deadzone_px * 0.45
                cur_y = py
                face_widths[local_i] = bw
                eye_ys[local_i] = ey
            else:
                state = CameraFSMState.FALLBACK_OFFSCREEN

            raw_cx[local_i] = cur_x
            raw_cy[local_i] = cur_y
            states.append(state)
            active_ids.append(locked_id)
            render_modes.append(mode)
            split_boxes.append(split_box)

        # Suavização RTS responsiva apenas na âncora base do falante (antes da camada frenética)
        segment_breaks.append(sc_len)
        smooth_cx = raw_cx.copy()
        smooth_cy = raw_cy.copy()
        q_var = (base_crop_w * cfg.kalman_q_ratio) ** 2
        r_var = (base_crop_w * cfg.kalman_r_ratio) ** 2
        for bi in range(len(segment_breaks) - 1):
            a = segment_breaks[bi]
            b = segment_breaks[bi + 1]
            if b - a >= 3:
                smooth_cx[a:b] = rts_zero_phase_smooth(raw_cx[a:b], dt, q_var, r_var)
                smooth_cy[a:b] = rts_zero_phase_smooth(raw_cy[a:b], dt, q_var * 0.8, r_var * 1.2)

        for local_i in range(sc_len):
            fi = sc.start_frame + local_i
            t_sec = fi * dt
            if render_modes[local_i] == RenderMode.SPLIT_SCREEN_VERTICAL:
                fx = _clamp_crop_x(float(smooth_cx[local_i]), base_crop_w, work_w)
                fy = _clamp_crop_y(float(smooth_cy[local_i]), base_crop_h, work_h)
                cw, ch = base_crop_w, base_crop_h
            else:
                fx, fy, cw, ch = _apply_frenetic_frame_crop(
                    anchor_x=float(smooth_cx[local_i]),
                    anchor_y=float(smooth_cy[local_i]),
                    eye_y=eye_ys[local_i],
                    face_w=face_widths[local_i],
                    t_sec=t_sec,
                    base_crop_w=base_crop_w,
                    base_crop_h=base_crop_h,
                    work_w=work_w,
                    work_h=work_h,
                    cfg=cfg,
                )

            all_frames.append(
                CameraFrame(
                    frame_idx=fi,
                    scene_id=sc.scene_id,
                    fsm_state=states[local_i],
                    active_track_id=active_ids[local_i],
                    render_mode=render_modes[local_i],
                    crop_x=fx,
                    crop_y=fy,
                    crop_w=cw,
                    crop_h=ch,
                    split_secondary_crop=split_boxes[local_i],
                )
            )

    result = CameraPathData(
        work_width=work_w,
        work_height=work_h,
        base_crop_w=base_crop_w,
        base_crop_h=base_crop_h,
        fps_float=fps,
        total_frames=total_frames,
        virtual_cuts_frames=virtual_cuts_frames,
        frames=all_frames,
    )
    if logger:
        logger.info(
            "Câmera virtual frenética 9:16 calculada: %d frames, %d cortes virtuais (face_fill=%.0f%%).",
            len(all_frames),
            len(virtual_cuts_frames),
            cfg.face_fill_ratio * 100.0,
        )
    return result
