"""Testes unitários do Segmentador Narrativo Global por Programação Dinâmica."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import SegmentationConfig
from core.models import (
    ActiveCropBox,
    AudioStreamInfo,
    BoundaryType,
    MediaMetadata,
    SanitizationInfo,
    SceneRecord,
    ScenesData,
    SourceMediaInfo,
    TranscriptData,
    Utterance,
    VerticalCropGeometry,
    VideoStreamInfo,
    WordTimestamp,
    WorkVideoInfo,
)
from pipeline.segmentation import run_segmentation


def _make_metadata(duration_sec: float, fps: float = 30.0) -> MediaMetadata:
    total_frames = int(round(duration_sec * fps))
    return MediaMetadata(
        source=SourceMediaInfo(
            container="mp4",
            duration_sec=duration_sec,
            file_size_bytes=10_000_000,
            video_stream=VideoStreamInfo(
                codec="h264",
                width=1920,
                height=1080,
                r_frame_rate="30/1",
                avg_frame_rate="30/1",
                is_vfr=False,
                vfr_jitter_ratio=0.0,
            ),
            audio_stream=AudioStreamInfo(has_audio=True, codec="aac"),
        ),
        sanitization=SanitizationInfo(
            letterbox_detected=False,
            active_crop_box=ActiveCropBox(x=0, y=0, w=1920, h=1080),
            cfr_normalized=True,
            work_video=WorkVideoInfo(
                path="work_cfr.mkv",
                width=1920,
                height=1080,
                fps_num=30,
                fps_den=1,
                fps_float=fps,
                total_frames=total_frames,
                duration_sec=duration_sec,
            ),
            vertical_crop_geometry=VerticalCropGeometry(
                crop_w=608, crop_h=1080, target_out_w=1080, target_out_h=1920, upscale_factor=1.778
            ),
            audio_analysis_wav="a.wav",
            audio_master_flac="a.flac",
        ),
    )


def _make_scenes(duration_sec: float, fps: float = 30.0, step_sec: float = 30.0) -> ScenesData:
    total_frames = int(round(duration_sec * fps))
    cuts = [0]
    t = step_sec
    while t < duration_sec - 2.0:
        cuts.append(int(round(t * fps)))
        t += step_sec
    cuts.append(total_frames)
    records = []
    for i in range(len(cuts) - 1):
        sf, ef = cuts[i], cuts[i + 1] - 1
        records.append(
            SceneRecord(
                scene_id=i,
                start_frame=sf,
                end_frame=ef,
                start_sec=round(sf / fps, 6),
                end_sec=round((ef + 1) / fps, 6),
                duration_sec=round((ef - sf + 1) / fps, 6),
                boundary_in_type=BoundaryType.VIDEO_START if i == 0 else BoundaryType.HARD_CUT,
                boundary_out_type=BoundaryType.VIDEO_END if i == len(cuts) - 2 else BoundaryType.HARD_CUT,
            )
        )
    return ScenesData(fps_float=fps, total_frames=total_frames, scenes=records)


def _make_transcript(duration_sec: float) -> TranscriptData:
    utterances: list[Utterance] = []
    wid = 0
    t = 0.5
    while t < duration_sec - 3.0:
        tokens = ["Você", "escondeu", "a", "verdade", "esse", "tempo", "todo?"]
        words = []
        cur = t
        for tok in tokens:
            s_ms = int(round(cur * 1000))
            e_ms = s_ms + 320
            words.append(WordTimestamp(word_id=wid, text=tok, start_ms=s_ms, end_ms=e_ms, prob=0.95))
            wid += 1
            cur += 0.36
        utterances.append(
            Utterance(
                utterance_id=len(utterances),
                start_sec=round(t, 3),
                end_sec=round(cur, 3),
                text=" ".join(tokens),
                end_punctuation="?",
                words=words,
            )
        )
        t = cur + 0.9
    return TranscriptData(utterances=utterances)


def test_anti_orphan_6m15s() -> None:
    meta = _make_metadata(375.0)
    scenes = _make_scenes(375.0)
    tr = _make_transcript(375.0)
    res = run_segmentation(metadata=meta, scenes=scenes, transcript=tr, speaker_tracks=None, cfg=SegmentationConfig())
    assert res.word_split_violations == 0
    assert res.coverage_verified is True
    assert len(res.segments) in {4, 5}
    for seg in res.segments:
        assert 60.0 <= seg.duration_sec <= 120.0
    assert res.segments[0].start_frame == 0
    assert res.segments[-1].end_frame == meta.sanitization.work_video.total_frames - 1


def test_single_part_70s() -> None:
    meta = _make_metadata(70.0)
    scenes = _make_scenes(70.0)
    tr = _make_transcript(70.0)
    res = run_segmentation(metadata=meta, scenes=scenes, transcript=tr, speaker_tracks=None, cfg=SegmentationConfig())
    assert len(res.segments) == 1
    assert res.segments[0].output_filename == "01_Parte_1_de_1.mp4"


def test_silent_video_2m30s() -> None:
    meta = _make_metadata(150.0)
    scenes = _make_scenes(150.0, step_sec=50.0)
    tr = TranscriptData(utterances=[])
    res = run_segmentation(metadata=meta, scenes=scenes, transcript=tr, speaker_tracks=None, cfg=SegmentationConfig())
    assert len(res.segments) == 2
    assert all(60.0 <= seg.duration_sec <= 120.0 for seg in res.segments)
