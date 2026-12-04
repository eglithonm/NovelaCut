"""Testes unitários da Câmera Virtual Frenética 9:16 (movimento contínuo + zoom 80% no rosto)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import VirtualCameraConfig
from core.models import (
    ActiveCropBox,
    AudioStreamInfo,
    BoundaryType,
    CameraFSMState,
    FaceObservation,
    FaceTrack,
    FrameActiveSpeaker,
    MediaMetadata,
    SanitizationInfo,
    SceneRecord,
    ScenesData,
    SceneTrackingData,
    SourceMediaInfo,
    SpeakerTracksData,
    VerticalCropGeometry,
    VideoStreamInfo,
    WorkVideoInfo,
)
from pipeline.virtual_camera import evaluate_frenetic_motion, rts_zero_phase_smooth, run_virtual_camera


def test_rts_smoother_no_overshoot() -> None:
    signal = np.array([400.0] * 30 + [850.0] * 30, dtype=np.float64)
    smoothed = rts_zero_phase_smooth(signal, dt=1.0 / 30.0, q_var=4000.0, r_var=800.0)
    assert float(np.min(smoothed)) >= 400.0 - 1e-6
    assert float(np.max(smoothed)) <= 850.0 + 1e-6


def test_frenetic_motion_zooms_to_80pct_face_and_never_freezes() -> None:
    cfg = VirtualCameraConfig()
    zooms = []
    pans_x = []
    pans_y = []
    for i in range(180):
        z, px, py = evaluate_frenetic_motion(
            t_sec=i / 30.0,
            face_width_px=200.0,
            base_crop_w=608,
            cfg=cfg,
        )
        zooms.append(z)
        pans_x.append(px)
        pans_y.append(py)

    # 200px / 0.80 = 250px -> 608 / 250 = 2.43x zoom no rosto
    assert max(zooms) >= 2.35
    assert min(zooms) <= 1.25
    assert max(pans_x) - min(pans_x) > 1.2
    assert max(pans_y) - min(pans_y) > 1.2


def test_virtual_camera_switches_speaker_with_frenetic_zoom_and_pan() -> None:
    fps = 30.0
    total_frames = 180  # 6 segundos
    meta = MediaMetadata(
        source=SourceMediaInfo(
            container="mp4",
            duration_sec=6.0,
            file_size_bytes=1_000_000,
            video_stream=VideoStreamInfo(
                codec="h264", width=1920, height=1080, r_frame_rate="30/1", avg_frame_rate="30/1", is_vfr=False, vfr_jitter_ratio=0.0
            ),
            audio_stream=AudioStreamInfo(has_audio=True, codec="aac"),
        ),
        sanitization=SanitizationInfo(
            letterbox_detected=False,
            active_crop_box=ActiveCropBox(x=0, y=0, w=1920, h=1080),
            cfr_normalized=True,
            work_video=WorkVideoInfo(
                path="w.mkv", width=1920, height=1080, fps_num=30, fps_den=1, fps_float=fps, total_frames=total_frames, duration_sec=6.0
            ),
            vertical_crop_geometry=VerticalCropGeometry(crop_w=608, crop_h=1080, upscale_factor=1.778),
            audio_analysis_wav="a.wav",
            audio_master_flac="a.flac",
        ),
    )
    scenes = ScenesData(
        fps_float=fps,
        total_frames=total_frames,
        scenes=[
            SceneRecord(
                scene_id=0,
                start_frame=0,
                end_frame=total_frames - 1,
                start_sec=0.0,
                end_sec=6.0,
                duration_sec=6.0,
                boundary_in_type=BoundaryType.VIDEO_START,
                boundary_out_type=BoundaryType.VIDEO_END,
            )
        ],
    )
    obs_a = [
        FaceObservation(
            frame_idx=fi, bbox=(320, 220, 180, 200), det_conf=0.95, eye_center_px=(410.0, 290.0),
            interocular_px=55.0, mar_norm=0.25 if fi < 90 else 0.04, mar_var_400ms=0.01 if fi < 90 else 0.0,
            vad_active=True, asd_score=0.85 if fi < 90 else 0.15,
        )
        for fi in range(total_frames)
    ]
    obs_b = [
        FaceObservation(
            frame_idx=fi, bbox=(1420, 220, 180, 200), det_conf=0.95, eye_center_px=(1510.0, 290.0),
            interocular_px=55.0, mar_norm=0.04 if fi < 90 else 0.28, mar_var_400ms=0.0 if fi < 90 else 0.012,
            vad_active=True, asd_score=0.15 if fi < 90 else 0.88,
        )
        for fi in range(total_frames)
    ]
    fas = [
        FrameActiveSpeaker(
            frame_idx=fi,
            active_track_id="tA" if fi < 90 else "tB",
            top_score=0.85 if fi < 90 else 0.88,
            runner_up_track_id="tB" if fi < 90 else "tA",
            runner_up_score=0.15,
            vad_active=True,
        )
        for fi in range(total_frames)
    ]
    tracks = SpeakerTracksData(
        sample_stride=1,
        work_width=1920,
        work_height=1080,
        scenes_tracking=[
            SceneTrackingData(
                scene_id=0,
                tracks=[
                    FaceTrack(track_id="tA", first_frame=0, last_frame=179, mean_face_area_ratio=0.02, observations=obs_a),
                    FaceTrack(track_id="tB", first_frame=0, last_frame=179, mean_face_area_ratio=0.02, observations=obs_b),
                ],
                frame_active_speaker=fas,
            )
        ],
    )
    cam = run_virtual_camera(metadata=meta, scenes=scenes, speaker_tracks=tracks, cfg=VirtualCameraConfig())
    assert len(cam.frames) == total_frames
    assert len(cam.virtual_cuts_frames) >= 1
    assert any(f.fsm_state == CameraFSMState.VIRTUAL_HARD_CUT for f in cam.frames)
    # Verifica zoom dinâmico real no rosto (~80% da largura -> crop_w ~225px) e afastamento
    widths = [f.crop_w for f in cam.frames]
    heights = [f.crop_h for f in cam.frames]
    ys = [f.crop_y for f in cam.frames]
    assert min(widths) <= 270
    assert max(widths) >= 500
    assert max(ys) - min(ys) >= 40
    # Verifica movimento contínuo e que trocou de falante A -> B
    assert cam.frames[10].crop_x < 450
    assert cam.frames[-1].crop_x > 1000
    assert all(w % 2 == 0 and h % 2 == 0 for w, h in zip(widths, heights))
