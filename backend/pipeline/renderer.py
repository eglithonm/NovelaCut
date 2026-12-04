"""Estágio S4: Renderização 9:16 via rawvideo pipe + selo 'PARTE k/N' (5s) + loudnorm EBU R128."""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from core.config import HardwareProfile, JobConfig
from core.exceptions import JobCancelledError, RenderError
from core.models import (
    CameraPathData,
    MediaMetadata,
    PlaylistItem,
    PlaylistOrder,
    RenderMode,
    SegmentRecord,
    SegmentsData,
    VideoSpecSummary,
)
from core.process_manager import (
    CancellationToken,
    ProcessRegistry,
    run_managed_command,
    spawn_managed_process,
    terminate_process_tree,
)
from core.storage import JobWorkspace, atomic_write_model, compute_file_sha256
from pipeline.badge_overlay import composite_badge_onto_frame, create_sequence_badge_sprite

ProgressCallback = Callable[[float, str], None]

_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def _measure_loudnorm_pass1(
    *,
    audio_master: Path,
    start_sec: float,
    duration_sec: float,
    config: JobConfig,
    hardware: HardwareProfile,
    cancel_token: CancellationToken,
    registry: ProcessRegistry,
) -> dict[str, str]:
    rc = config.render
    af = f"loudnorm=I={rc.loudnorm_i}:TP={rc.loudnorm_tp}:LRA={rc.loudnorm_lra}:print_format=json"
    cmd = [
        hardware.ffmpeg_path,
        "-hide_banner",
        "-ss",
        f"{start_sec:.6f}",
        "-t",
        f"{duration_sec:.6f}",
        "-i",
        str(audio_master),
        "-af",
        af,
        "-f",
        "null",
        "-",
    ]
    _, stderr = run_managed_command(
        cmd,
        stage="s4_render",
        error_cls=RenderError,
        cancel_token=cancel_token,
        registry=registry,
        timeout_sec=120.0,
    )
    matches = _LOUDNORM_JSON_RE.findall(stderr)
    if not matches:
        return {}
    try:
        return json.loads(matches[-1])
    except json.JSONDecodeError:
        return {}


def _build_video_encoder_args(hardware: HardwareProfile, config: JobConfig) -> list[str]:
    rc = config.render
    enc = hardware.video_encoder
    if enc == "h264_nvenc":
        return [
            "-c:v", "h264_nvenc",
            "-preset", rc.nvenc_preset,
            "-rc", "vbr",
            "-cq", str(rc.cq_nvenc),
            "-b:v", rc.video_bitrate,
            "-maxrate", rc.video_maxrate,
            "-bufsize", rc.video_bufsize,
            "-pix_fmt", "yuv420p",
        ]
    if enc == "h264_videotoolbox":
        return [
            "-c:v", "h264_videotoolbox",
            "-q:v", str(rc.videotoolbox_q),
            "-b:v", rc.video_bitrate,
            "-maxrate", rc.video_maxrate,
            "-pix_fmt", "yuv420p",
        ]
    return [
        "-c:v", "libx264",
        "-preset", rc.cpu_preset,
        "-crf", str(rc.crf_cpu),
        "-maxrate", rc.video_maxrate,
        "-bufsize", rc.video_bufsize,
        "-pix_fmt", "yuv420p",
    ]


def _render_single_part(
    *,
    segment: SegmentRecord,
    metadata: MediaMetadata,
    camera_path: CameraPathData,
    workspace: JobWorkspace,
    config: JobConfig,
    hardware: HardwareProfile,
    fonts_dir: Path,
    logger: logging.Logger,
    cancel_token: CancellationToken,
    registry: ProcessRegistry,
    on_frames_rendered: Callable[[int], None] | None = None,
) -> PlaylistItem:
    cancel_token.raise_if_cancelled(stage="s4_render")
    work = metadata.sanitization.work_video
    rc = config.render
    out_w, out_h = rc.output_width, rc.output_height
    out_file = workspace.output_dir / segment.output_filename
    tmp_file = workspace.output_dir / f".{segment.output_filename}.tmp.{os.getpid()}.mp4"

    # Pré-renderiza o selo 'PARTE k/N' idêntico ao preview (sempre nos 5 primeiros segundos)
    badge_sprite = create_sequence_badge_sprite(
        part_index=segment.part_index,
        total_parts=segment.total_parts,
        segment_duration_sec=segment.duration_sec,
        out_w=out_w,
        out_h=out_h,
        cfg=config.badge,
        fonts_dir=fonts_dir,
        logger=logger,
    )

    # Passo 1: medição EBU R128 no trecho exato do áudio master FLAC
    ln_stats = _measure_loudnorm_pass1(
        audio_master=Path(metadata.sanitization.audio_master_flac),
        start_sec=segment.start_sec,
        duration_sec=segment.duration_sec,
        config=config,
        hardware=hardware,
        cancel_token=cancel_token,
        registry=registry,
    )
    if ln_stats and ln_stats.get("input_i") not in {None, "-inf", "inf"}:
        af_pass2 = (
            f"loudnorm=I={rc.loudnorm_i}:TP={rc.loudnorm_tp}:LRA={rc.loudnorm_lra}"
            f":measured_I={ln_stats['input_i']}:measured_LRA={ln_stats['input_lra']}"
            f":measured_TP={ln_stats['input_tp']}:measured_thresh={ln_stats['input_thresh']}"
            f":offset={ln_stats['target_offset']}:linear=true"
        )
        measured_lufs = float(rc.loudnorm_i)
        measured_tp = float(rc.loudnorm_tp)
    else:
        af_pass2 = f"loudnorm=I={rc.loudnorm_i}:TP={rc.loudnorm_tp}:LRA={rc.loudnorm_lra}"
        measured_lufs = None
        measured_tp = None

    fps_str = f"{work.fps_num}/{work.fps_den}"
    fps_float = max(1.0, float(work.fps_float))
    cmd = [
        hardware.ffmpeg_path,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        fps_str,
        "-i",
        "pipe:0",
        "-ss",
        f"{segment.start_sec:.6f}",
        "-t",
        f"{segment.duration_sec:.6f}",
        "-i",
        str(metadata.sanitization.audio_master_flac),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        *_build_video_encoder_args(hardware, config),
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-af",
        af_pass2,
        "-c:a",
        "aac",
        "-b:a",
        rc.audio_bitrate,
        "-ar",
        str(rc.audio_sample_rate),
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        "-shortest",
        str(tmp_file),
    ]

    proc = spawn_managed_process(
        cmd,
        registry=registry,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    stderr_chunks: list[bytes] = []

    def _drain_stderr() -> None:
        if proc.stderr is None:
            return
        try:
            while True:
                data = proc.stderr.read(65536)
                if not data:
                    break
                stderr_chunks.append(data)
        finally:
            try:
                proc.stderr.close()
            except OSError:
                pass

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_err.start()

    cap = cv2.VideoCapture(work.path)
    if not cap.isOpened():
        terminate_process_tree(proc)
        raise RenderError(f"Não foi possível abrir {work.path} para renderização.", stage="s4_render")

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, segment.start_frame)
        assert proc.stdin is not None
        pending_reported = 0
        for fi in range(segment.start_frame, segment.end_frame + 1):
            local_idx = fi - segment.start_frame
            if local_idx % 30 == 0 and cancel_token.is_cancelled:
                terminate_process_tree(proc)
                raise JobCancelledError("Renderização cancelada pelo usuário.", stage="s4_render")

            ok, frame = cap.read()
            if not ok:
                frame = np.zeros((work.height, work.width, 3), dtype=np.uint8)

            cam = camera_path.frames[min(fi, len(camera_path.frames) - 1)]
            if cam.render_mode == RenderMode.SPLIT_SCREEN_VERTICAL and cam.split_secondary_crop is not None:
                half_h = out_h // 2
                crop_top = frame[cam.crop_y : cam.crop_y + cam.crop_h, cam.crop_x : cam.crop_x + cam.crop_w]
                sx, sy, sw, sh = cam.split_secondary_crop
                crop_bot = frame[sy : sy + sh, sx : sx + sw]
                top_r = cv2.resize(crop_top, (out_w, half_h), interpolation=cv2.INTER_CUBIC)
                bot_r = cv2.resize(crop_bot, (out_w, out_h - half_h), interpolation=cv2.INTER_CUBIC)
                out_frame = np.vstack((top_r, bot_r))
            else:
                cropped = frame[cam.crop_y : cam.crop_y + cam.crop_h, cam.crop_x : cam.crop_x + cam.crop_w]
                interp = cv2.INTER_CUBIC if cam.crop_h < out_h else cv2.INTER_AREA
                out_frame = cv2.resize(cropped, (out_w, out_h), interpolation=interp)

            # Sobrepõe o selo 'PARTE k/N' apenas durante os 5 primeiros segundos da parte
            t_rel_sec = local_idx / fps_float
            if badge_sprite is not None and t_rel_sec < badge_sprite.duration_sec:
                composite_badge_onto_frame(out_frame, badge_sprite, t_rel_sec)

            try:
                proc.stdin.write(out_frame.tobytes())
            except BrokenPipeError as exc:
                raise RenderError(
                    f"Pipe rawvideo interrompido ao renderizar {segment.output_filename}.",
                    stage="s4_render",
                ) from exc

            pending_reported += 1
            if on_frames_rendered is not None and pending_reported >= 60:
                on_frames_rendered(pending_reported)
                pending_reported = 0

        if on_frames_rendered is not None and pending_reported > 0:
            on_frames_rendered(pending_reported)

        proc.stdin.flush()
        proc.stdin.close()
        ret = proc.wait(timeout=300.0)
        t_err.join(timeout=5.0)
        stderr_txt = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        if ret != 0:
            raise RenderError(
                f"FFmpeg falhou ao renderizar {segment.output_filename} (código {ret}).",
                stage="s4_render",
                stderr=stderr_txt,
            )
        os.replace(tmp_file, out_file)
    finally:
        cap.release()
        if proc.stdin and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
        registry.unregister(proc)
        if proc.poll() is None:
            terminate_process_tree(proc)
        if tmp_file.exists():
            try:
                tmp_file.unlink()
            except OSError:
                pass

    return PlaylistItem(
        order=segment.part_index,
        part_label=f"Parte {segment.part_index}/{segment.total_parts}",
        filename=segment.output_filename,
        sha256=compute_file_sha256(out_file),
        start_sec=segment.start_sec,
        end_sec=segment.end_sec,
        duration_sec=segment.duration_sec,
        file_size_bytes=out_file.stat().st_size,
        measured_lufs=measured_lufs,
        measured_true_peak_dbtp=measured_tp,
        suggested_caption_prefix=f"Parte {segment.part_index}/{segment.total_parts}",
        opening_transcript_snippet=segment.cut_reason.first_words_preview,
        closing_transcript_snippet=segment.cut_reason.last_words_preview,
    )


def run_render_pipeline(
    *,
    job_id: str,
    source_title: str,
    metadata: MediaMetadata,
    camera_path: CameraPathData,
    segments: SegmentsData,
    workspace: JobWorkspace,
    config: JobConfig,
    hardware: HardwareProfile,
    fonts_dir: Path,
    logger: logging.Logger,
    cancel_token: CancellationToken,
    registry: ProcessRegistry,
    progress_cb: ProgressCallback | None = None,
) -> PlaylistOrder:
    """Renderiza todas as partes em ordem exata, cria o pacote .zip e emite playlist_ordem.json."""
    workspace.output_dir.mkdir(parents=True, exist_ok=True)
    n_parts = len(segments.segments)
    items_by_order: dict[int, PlaylistItem] = {}
    completed = 0
    total_frames_all = max(1, sum(max(1, seg.end_frame - seg.start_frame + 1) for seg in segments.segments))
    rendered_frames = 0
    last_reported_pct = -1.0
    progress_lock = threading.Lock()

    def _on_frames_rendered(delta: int) -> None:
        nonlocal rendered_frames, last_reported_pct
        if not progress_cb:
            return
        with progress_lock:
            rendered_frames += delta
            pct = min(92.0, (rendered_frames / total_frames_all) * 92.0)
            if pct - last_reported_pct >= 1.0:
                last_reported_pct = pct
                progress_cb(
                    pct,
                    f"Renderizando vídeos 9:16 ({completed}/{n_parts} partes concluídas, {rendered_frames}/{total_frames_all} frames)...",
                )

    max_workers = max(1, min(hardware.max_parallel_renders, n_parts))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(
                _render_single_part,
                segment=seg,
                metadata=metadata,
                camera_path=camera_path,
                workspace=workspace,
                config=config,
                hardware=hardware,
                fonts_dir=fonts_dir,
                logger=logger,
                cancel_token=cancel_token,
                registry=registry,
                on_frames_rendered=_on_frames_rendered,
            ): seg
            for seg in segments.segments
        }
        for fut in as_completed(future_map):
            item = fut.result()
            items_by_order[item.order] = item
            with progress_lock:
                completed += 1
                pct = max(last_reported_pct, min(92.0, (completed / n_parts) * 92.0))
                last_reported_pct = pct
            logger.info(
                "Parte %d/%d renderizada: %s (%.1f MB).",
                item.order,
                n_parts,
                item.filename,
                item.file_size_bytes / (1024 * 1024),
            )
            if progress_cb:
                progress_cb(pct, f"Renderizada Parte {item.order}/{n_parts} ({item.filename})")

    ordered_items = [items_by_order[idx] for idx in sorted(items_by_order.keys())]

    # Empacota todas as partes + playlist em .zip ordenado
    zip_name = f"novelacut_{job_id}_sequencia_completa.zip"
    zip_path = workspace.output_dir / zip_name
    work = metadata.sanitization.work_video
    playlist = PlaylistOrder(
        job_id=job_id,
        source_title=source_title,
        total_parts=n_parts,
        total_duration_sec=segments.total_duration_sec,
        zip_filename=zip_name,
        video_spec=VideoSpecSummary(
            resolution=f"{config.render.output_width}x{config.render.output_height}",
            aspect_ratio="9:16",
            fps=work.fps_float,
            codec="h264",
            pix_fmt="yuv420p",
            audio_lufs_target=config.render.loudnorm_i,
        ),
        posting_sequence=ordered_items,
    )
    atomic_write_model(workspace.playlist_path, playlist)

    if progress_cb:
        progress_cb(95.0, "Gerando pacote .zip sequencial...")

    tmp_zip = workspace.output_dir / f".{zip_name}.tmp.{os.getpid()}"
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_STORED) as zf:
            for item in ordered_items:
                mp4 = workspace.output_dir / item.filename
                if mp4.exists():
                    zf.write(mp4, arcname=item.filename)
            zf.write(workspace.playlist_path, arcname="playlist_ordem.json")
        os.replace(tmp_zip, zip_path)
    finally:
        if tmp_zip.exists():
            try:
                tmp_zip.unlink()
            except OSError:
                pass

    logger.info("Renderização completa: %d arquivos MP4 + %s gerados.", n_parts, zip_name)
    if progress_cb:
        progress_cb(100.0, f"Todos os {n_parts} vídeos 9:16 prontos na ordem de postagem.")
    return playlist
