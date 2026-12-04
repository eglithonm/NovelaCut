"""Estágio S0: Ingestão, inspeção ffprobe, saneamento VFR->CFR, cropdetect e extração de áudio."""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Callable

from core.config import HardwareProfile, JobConfig
from core.exceptions import MediaIngestionError
from core.models import (
    ActiveCropBox,
    AudioStreamInfo,
    MediaMetadata,
    SanitizationInfo,
    SourceMediaInfo,
    VerticalCropGeometry,
    VideoStreamInfo,
    WorkVideoInfo,
)
from core.process_manager import CancellationToken, ProcessRegistry, run_managed_command
from core.storage import JobWorkspace, check_disk_space

ProgressCallback = Callable[[float, str], None]

_STANDARD_CFR_RATES: list[tuple[int, int]] = [
    (24000, 1001),
    (24, 1),
    (25, 1),
    (30000, 1001),
    (30, 1),
    (50, 1),
    (60000, 1001),
    (60, 1),
]
_CROP_RE = re.compile(r"crop=(\d+):(\d+):(\d+):(\d+)")


def _floor_even(value: int) -> int:
    return max(2, value - (value % 2))


def _parse_fraction(raw: str | None) -> Fraction:
    if not raw or raw in {"0/0", "N/A"}:
        return Fraction(30, 1)
    try:
        frac = Fraction(raw)
        return frac if frac > 0 else Fraction(30, 1)
    except (ValueError, ZeroDivisionError):
        return Fraction(30, 1)


def _snap_to_standard_fps(fps_float: float) -> tuple[int, int]:
    best = min(_STANDARD_CFR_RATES, key=lambda pair: abs((pair[0] / pair[1]) - fps_float))
    if abs((best[0] / best[1]) - fps_float) <= 0.35:
        return best
    rounded = max(15, min(60, round(fps_float)))
    return (rounded, 1)


def _extract_rotation_deg(stream: dict) -> int:
    tags = stream.get("tags") or {}
    if "rotate" in tags:
        try:
            return int(float(tags["rotate"])) % 360
        except (ValueError, TypeError):
            pass
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                return int(float(sd["rotation"])) % 360
            except (ValueError, TypeError):
                pass
    return 0


def probe_media(
    video_path: Path,
    ffprobe_path: str,
    *,
    cancel_token: CancellationToken | None = None,
    registry: ProcessRegistry | None = None,
) -> dict:
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    stdout, _ = run_managed_command(
        cmd,
        stage="s0_ingest",
        error_cls=MediaIngestionError,
        cancel_token=cancel_token,
        registry=registry,
        timeout_sec=60.0,
    )
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise MediaIngestionError(f"Saída JSON inválida do ffprobe: {exc}", stage="s0_ingest") from exc


def _detect_vfr_jitter(
    video_path: Path,
    ffprobe_path: str,
    avg_fps: float,
    *,
    cancel_token: CancellationToken | None = None,
    registry: ProcessRegistry | None = None,
) -> float:
    cmd = [
        ffprobe_path,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "packet=pts_time",
        "-read_intervals",
        "%+12",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    try:
        stdout, _ = run_managed_command(
            cmd,
            stage="s0_ingest",
            error_cls=MediaIngestionError,
            cancel_token=cancel_token,
            registry=registry,
            timeout_sec=30.0,
        )
    except MediaIngestionError:
        return 0.0

    pts_list: list[float] = []
    for line in stdout.splitlines():
        val = line.strip().rstrip(",")
        if not val or val == "N/A":
            continue
        try:
            pts_list.append(float(val))
        except ValueError:
            continue
    pts_list.sort()
    if len(pts_list) < 10:
        return 0.0
    deltas = [pts_list[i + 1] - pts_list[i] for i in range(len(pts_list) - 1) if pts_list[i + 1] > pts_list[i]]
    if len(deltas) < 8:
        return 0.0
    expected = 1.0 / max(1.0, avg_fps)
    mean_d = sum(deltas) / len(deltas)
    variance = sum((d - mean_d) ** 2 for d in deltas) / len(deltas)
    std_d = math.sqrt(variance)
    return round(std_d / max(expected, 1e-6), 4)


def _detect_letterbox_multisample(
    video_path: Path,
    ffmpeg_path: str,
    width: int,
    height: int,
    duration_sec: float,
    *,
    cancel_token: CancellationToken | None = None,
    registry: ProcessRegistry | None = None,
) -> tuple[bool, ActiveCropBox]:
    sample_fracs = (0.15, 0.35, 0.55, 0.75, 0.88)
    votes: Counter[tuple[int, int, int, int]] = Counter()

    for frac in sample_fracs:
        ts = max(0.0, min(duration_sec - 0.5, duration_sec * frac))
        cmd = [
            ffmpeg_path,
            "-hide_banner",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(video_path),
            "-t",
            "1.5",
            "-vf",
            "cropdetect=limit=24:round=2:reset=0",
            "-f",
            "null",
            "-",
        ]
        try:
            _, stderr = run_managed_command(
                cmd,
                stage="s0_ingest",
                error_cls=MediaIngestionError,
                cancel_token=cancel_token,
                registry=registry,
                timeout_sec=30.0,
            )
        except MediaIngestionError:
            continue
        matches = _CROP_RE.findall(stderr)
        if matches:
            w_s, h_s, x_s, y_s = matches[-1]
            votes[(int(x_s), int(y_s), int(w_s), int(h_s))] += 1

    default_box = ActiveCropBox(x=0, y=0, w=_floor_even(width), h=_floor_even(height))
    if not votes:
        return False, default_box

    (bx, by, bw, bh), count = votes.most_common(1)[0]
    if count < 2:
        return False, default_box

    bx = max(0, min(width - 2, bx - (bx % 2)))
    by = max(0, min(height - 2, by - (by % 2)))
    bw = _floor_even(min(width - bx, bw))
    bh = _floor_even(min(height - by, bh))

    area_ratio = (bw * bh) / max(1, width * height)
    trimmed_w = width - bw
    trimmed_h = height - bh
    if area_ratio < 0.45 or (trimmed_w < 16 and trimmed_h < 16):
        return False, default_box

    return True, ActiveCropBox(x=bx, y=by, w=bw, h=bh)


def compute_vertical_crop_geometry(work_w: int, work_h: int, target_w: int = 1080, target_h: int = 1920) -> VerticalCropGeometry:
    aspect = work_w / max(1, work_h)
    if aspect <= 0.65:
        upscale = max(target_w / max(1, work_w), target_h / max(1, work_h))
        return VerticalCropGeometry(
            crop_w=_floor_even(work_w),
            crop_h=_floor_even(work_h),
            target_out_w=target_w,
            target_out_h=target_h,
            upscale_factor=round(upscale, 3),
            is_already_vertical=True,
            quality_warning="Vídeo de entrada já é vertical; câmera virtual em modo passthrough.",
        )

    crop_h = _floor_even(work_h)
    crop_w = _floor_even(min(work_w, int(round(crop_h * (9.0 / 16.0)))))
    if crop_w > work_w:
        crop_w = _floor_even(work_w)
        crop_h = _floor_even(min(work_h, int(round(crop_w * (16.0 / 9.0)))))
    upscale = round(target_h / max(1, crop_h), 3)
    warning: str | None = None
    if upscale > 1.85:
        warning = (
            f"Resolução vertical útil ({crop_w}x{crop_h}) requer upscale de {upscale:.2f}x "
            f"para 1080x1920; nitidez pode ser reduzida."
        )
    return VerticalCropGeometry(
        crop_w=crop_w,
        crop_h=crop_h,
        target_out_w=target_w,
        target_out_h=target_h,
        upscale_factor=upscale,
        is_already_vertical=False,
        quality_warning=warning,
    )


def run_ingestion(
    *,
    input_path: Path,
    workspace: JobWorkspace,
    config: JobConfig,
    hardware: HardwareProfile,
    logger: logging.Logger,
    cancel_token: CancellationToken,
    registry: ProcessRegistry,
    progress_cb: ProgressCallback | None = None,
) -> MediaMetadata:
    """Executa inspeção ffprobe, saneamento VFR->CFR, remoção de barras e extração de áudio."""
    if not input_path.exists():
        raise MediaIngestionError(f"Arquivo de entrada não encontrado: {input_path}", stage="s0_ingest")

    min_bytes = int(config.render.min_free_disk_gb * (1024**3))
    check_disk_space(workspace.root, min_bytes, stage="s0_ingest")

    if progress_cb:
        progress_cb(5.0, "Inspecionando mídia original via ffprobe...")

    probe = probe_media(input_path, hardware.ffprobe_path, cancel_token=cancel_token, registry=registry)
    streams = probe.get("streams") or []
    fmt = probe.get("format") or {}

    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise MediaIngestionError("Arquivo não contém stream de vídeo válido.", stage="s0_ingest")
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    raw_w = int(v_stream.get("width") or 0)
    raw_h = int(v_stream.get("height") or 0)
    if raw_w < 160 or raw_h < 160:
        raise MediaIngestionError(f"Resolução de vídeo inválida: {raw_w}x{raw_h}.", stage="s0_ingest")

    rotation_deg = _extract_rotation_deg(v_stream)
    eff_w, eff_h = (raw_h, raw_w) if rotation_deg in {90, 270} else (raw_w, raw_h)

    duration_sec = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    if duration_sec <= 0.5:
        raise MediaIngestionError(f"Duração do vídeo inválida ({duration_sec:.2f}s).", stage="s0_ingest")

    r_fps = _parse_fraction(v_stream.get("r_frame_rate"))
    avg_fps = _parse_fraction(v_stream.get("avg_frame_rate"))
    avg_fps_float = float(avg_fps)
    r_fps_float = float(r_fps)
    fps_diff_ratio = abs(r_fps_float - avg_fps_float) / max(avg_fps_float, 1.0)
    vfr_jitter = _detect_vfr_jitter(
        input_path,
        hardware.ffprobe_path,
        avg_fps_float,
        cancel_token=cancel_token,
        registry=registry,
    )
    is_vfr = (fps_diff_ratio > 0.015) or (vfr_jitter > 0.08)

    if progress_cb:
        progress_cb(22.0, "Detectando barras pretas (letterbox/pillarbox) multi-amostra...")

    letterbox_detected, active_box = _detect_letterbox_multisample(
        input_path,
        hardware.ffmpeg_path,
        eff_w,
        eff_h,
        duration_sec,
        cancel_token=cancel_token,
        registry=registry,
    )

    target_fps_num, target_fps_den = _snap_to_standard_fps(avg_fps_float)
    target_fps_str = f"{target_fps_num}/{target_fps_den}"

    vf_filters: list[str] = []
    if letterbox_detected:
        vf_filters.append(f"crop={active_box.w}:{active_box.h}:{active_box.x}:{active_box.y}")
    else:
        even_w, even_h = _floor_even(eff_w), _floor_even(eff_h)
        if even_w != eff_w or even_h != eff_h:
            vf_filters.append(f"crop={even_w}:{even_h}:0:0")
    vf_filters.append(f"fps={target_fps_str}")
    vf_filters.append("format=yuv420p")

    can_stream_copy = (
        not is_vfr
        and not letterbox_detected
        and rotation_deg == 0
        and (eff_w % 2 == 0)
        and (eff_h % 2 == 0)
        and str(v_stream.get("pix_fmt") or "") in {"yuv420p", "yuvj420p"}
        and str(v_stream.get("codec_name") or "") in {"h264", "hevc", "vp9"}
    )

    if can_stream_copy:
        if progress_cb:
            progress_cb(42.0, "Vídeo já está em CFR sem barras: copiando stream sem recodificar...")
        work_cmd = [
            hardware.ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-an",
            "-sn",
            "-dn",
            "-c:v",
            "copy",
            str(workspace.work_video_path),
        ]
        run_managed_command(
            work_cmd,
            stage="s0_ingest",
            error_cls=MediaIngestionError,
            cancel_token=cancel_token,
            registry=registry,
            timeout_sec=180.0,
        )
    else:
        if progress_cb:
            enc_label = "GPU NVENC" if hardware.video_encoder == "h264_nvenc" else hardware.video_encoder
            progress_cb(38.0, f"Gerando vídeo CFR ({target_fps_num}/{target_fps_den} fps via {enc_label})...")

        gop = str(max(24, round(target_fps_num / target_fps_den)))
        if hardware.video_encoder == "h264_nvenc":
            enc_args = ["-c:v", "h264_nvenc", "-preset", "p3", "-rc", "vbr", "-cq", "18", "-g", gop]
        elif hardware.video_encoder == "h264_videotoolbox":
            enc_args = ["-c:v", "h264_videotoolbox", "-q:v", "72", "-g", gop]
        else:
            enc_args = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-g", gop]

        work_cmd = [
            hardware.ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-an",
            "-sn",
            "-dn",
            "-vf",
            ",".join(vf_filters),
            "-vsync",
            "cfr",
            *enc_args,
            "-pix_fmt",
            "yuv420p",
            str(workspace.work_video_path),
        ]
        run_managed_command(
            work_cmd,
            stage="s0_ingest",
            error_cls=MediaIngestionError,
            cancel_token=cancel_token,
            registry=registry,
            timeout_sec=max(600.0, duration_sec * 4.0),
        )

    if progress_cb:
        progress_cb(74.0, "Extraindo trilhas de áudio (16 kHz análise + 48 kHz master FLAC)...")

    has_audio = a_stream is not None
    if has_audio:
        wav_cmd = [
            hardware.ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(workspace.audio_analysis_wav_path),
        ]
        flac_cmd = [
            hardware.ffmpeg_path,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-vn",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-c:a",
            "flac",
            str(workspace.audio_master_flac_path),
        ]
        run_managed_command(
            wav_cmd,
            stage="s0_ingest",
            error_cls=MediaIngestionError,
            cancel_token=cancel_token,
            registry=registry,
            timeout_sec=180.0,
        )
        run_managed_command(
            flac_cmd,
            stage="s0_ingest",
            error_cls=MediaIngestionError,
            cancel_token=cancel_token,
            registry=registry,
            timeout_sec=240.0,
        )
    else:
        for out_path, channels, sr, codec in (
            (workspace.audio_analysis_wav_path, "1", "16000", "pcm_s16le"),
            (workspace.audio_master_flac_path, "2", "48000", "flac"),
        ):
            silent_cmd = [
                hardware.ffmpeg_path,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"anullsrc=r={sr}:cl={'mono' if channels == '1' else 'stereo'}",
                "-t",
                f"{duration_sec:.3f}",
                "-c:a",
                codec,
                str(out_path),
            ]
            run_managed_command(
                silent_cmd,
                stage="s0_ingest",
                error_cls=MediaIngestionError,
                cancel_token=cancel_token,
                registry=registry,
                timeout_sec=120.0,
            )

    if progress_cb:
        progress_cb(90.0, "Auditando contagem exata de frames do vídeo CFR...")

    work_probe = probe_media(
        workspace.work_video_path,
        hardware.ffprobe_path,
        cancel_token=cancel_token,
        registry=registry,
    )
    wv = next((s for s in work_probe.get("streams") or [] if s.get("codec_type") == "video"), None)
    if wv is None:
        raise MediaIngestionError("Falha ao inspecionar work_cfr.mkv gerado.", stage="s0_ingest")

    work_w = int(wv["width"])
    work_h = int(wv["height"])
    work_dur = float((work_probe.get("format") or {}).get("duration") or wv.get("duration") or duration_sec)
    work_fps_float = target_fps_num / target_fps_den

    # Leitura instantânea de contagem de frames: header -> tags MKV -> -count_packets (sem decodificar vídeo)
    wv_tags = wv.get("tags") or {}
    tag_frames = next(
        (str(val) for key, val in wv_tags.items() if key.upper().startswith("NUMBER_OF_FRAMES") and str(val).isdigit()),
        None,
    )
    nb_frames_raw = wv.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        total_frames = int(nb_frames_raw)
    elif tag_frames:
        total_frames = int(tag_frames)
    else:
        count_cmd = [
            hardware.ffprobe_path,
            "-v",
            "error",
            "-count_packets",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_packets",
            "-of",
            "csv=p=0",
            str(workspace.work_video_path),
        ]
        try:
            out_c, _ = run_managed_command(
                count_cmd,
                stage="s0_ingest",
                error_cls=MediaIngestionError,
                cancel_token=cancel_token,
                registry=registry,
                timeout_sec=60.0,
            )
            parsed = out_c.strip().splitlines()[0].strip() if out_c.strip() else ""
            total_frames = int(parsed) if parsed.isdigit() else max(1, int(round(work_dur * work_fps_float)))
        except MediaIngestionError:
            total_frames = max(1, int(round(work_dur * work_fps_float)))

    work_dur = round(total_frames / work_fps_float, 6)
    crop_geom = compute_vertical_crop_geometry(
        work_w,
        work_h,
        target_w=config.render.output_width,
        target_h=config.render.output_height,
    )

    metadata = MediaMetadata(
        source=SourceMediaInfo(
            container=str(fmt.get("format_name") or input_path.suffix.lstrip(".")),
            duration_sec=round(duration_sec, 6),
            file_size_bytes=input_path.stat().st_size,
            video_stream=VideoStreamInfo(
                codec=str(v_stream.get("codec_name") or "unknown"),
                width=raw_w,
                height=raw_h,
                sar=str(v_stream.get("sample_aspect_ratio") or "1:1"),
                dar=str(v_stream.get("display_aspect_ratio") or "16:9"),
                pix_fmt=str(v_stream.get("pix_fmt") or "yuv420p"),
                color_space=str(v_stream.get("color_space") or "bt709"),
                r_frame_rate=str(v_stream.get("r_frame_rate") or target_fps_str),
                avg_frame_rate=str(v_stream.get("avg_frame_rate") or target_fps_str),
                is_vfr=is_vfr,
                vfr_jitter_ratio=vfr_jitter,
                rotation_deg=rotation_deg,
            ),
            audio_stream=AudioStreamInfo(
                has_audio=has_audio,
                codec=str(a_stream.get("codec_name") or "none") if a_stream else "none",
                sample_rate=int(a_stream.get("sample_rate") or 48000) if a_stream else 48000,
                channels=int(a_stream.get("channels") or 2) if a_stream else 2,
                channel_layout=str(a_stream.get("channel_layout") or "stereo") if a_stream else "stereo",
            ),
        ),
        sanitization=SanitizationInfo(
            letterbox_detected=letterbox_detected,
            active_crop_box=active_box,
            cfr_normalized=True,
            work_video=WorkVideoInfo(
                path=str(workspace.work_video_path),
                width=work_w,
                height=work_h,
                fps_num=target_fps_num,
                fps_den=target_fps_den,
                fps_float=round(work_fps_float, 6),
                total_frames=total_frames,
                duration_sec=work_dur,
            ),
            vertical_crop_geometry=crop_geom,
            audio_analysis_wav=str(workspace.audio_analysis_wav_path),
            audio_master_flac=str(workspace.audio_master_flac_path),
        ),
    )

    logger.info(
        "Ingestão concluída: %dx%d -> CFR %dx%d @ %.3f fps (%d frames, %.2fs, letterbox=%s, crop9:16=%dx%d)",
        raw_w,
        raw_h,
        work_w,
        work_h,
        work_fps_float,
        total_frames,
        work_dur,
        letterbox_detected,
        crop_geom.crop_w,
        crop_geom.crop_h,
    )
    if progress_cb:
        progress_cb(100.0, "Ingestão e saneamento CFR concluídos.")
    return metadata
