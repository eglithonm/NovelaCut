"""Renderizador do selo de sequência 'PARTE k/N' idêntico ao preview (Plus Jakarta Sans Bold, 5s)."""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from core.config import SequenceBadgeConfig

_PLUS_JAKARTA_BOLD_URL = (
    "https://fonts.gstatic.com/s/plusjakartasans/v12/LDIbaomQNQcsA88c7O9yZ4KMCoOg4IA6-91aHEjcWuA_TknNSg.ttf"
)

_SYSTEM_BOLD_FONT_FALLBACKS = (
    "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)


def _is_valid_ttf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 10_000:
        return False
    try:
        header = path.read_bytes()[:4]
        return header in (b"\x00\x01\x00\x00", b"OTTO", b"true", b"ttcf")
    except OSError:
        return False


@dataclass(frozen=True)
class RenderedBadgeSprite:
    """Sprite pré-renderizado em BGR + canal alpha float32 [0..1] para composição rápida."""

    bgr: np.ndarray  # shape (H, W, 3), uint8
    alpha: np.ndarray  # shape (H, W, 1), float32 in [0..1]
    x: int
    y: int
    duration_sec: float
    fade_in_sec: float
    fade_out_sec: float


def resolve_preview_font_path(
    fonts_dir: Path,
    font_filename: str = "PlusJakartaSans-Bold.ttf",
    logger: logging.Logger | None = None,
) -> Path | None:
    """Localiza PlusJakartaSans-Bold.ttf; se ausente/inválida, baixa a fonte oficial do Google Fonts."""
    fonts_dir.mkdir(parents=True, exist_ok=True)
    target = fonts_dir / font_filename
    if _is_valid_ttf(target):
        return target

    try:
        req = urllib.request.Request(
            _PLUS_JAKARTA_BOLD_URL,
            headers={"User-Agent": "NovelaCutStudio/1.0"},
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            data = resp.read()
        if len(data) > 10_000 and data[:4] in (b"\x00\x01\x00\x00", b"OTTO", b"true", b"ttcf"):
            tmp = target.with_suffix(".ttf.tmp")
            tmp.write_bytes(data)
            tmp.replace(target)
            if logger:
                logger.info("Fonte PlusJakartaSans-Bold.ttf baixada para %s.", target)
            return target
    except Exception as exc:
        if logger:
            logger.warning("Não foi possível baixar PlusJakartaSans-Bold.ttf (%s); usando fallback do sistema.", exc)

    for candidate in _SYSTEM_BOLD_FONT_FALLBACKS:
        p = Path(candidate)
        if p.exists():
            return p
    return None


def compute_badge_opacity(
    t_rel_sec: float,
    duration_sec: float = 5.0,
    fade_in_sec: float = 0.18,
    fade_out_sec: float = 0.35,
    max_opacity: float = 0.95,
) -> float:
    """Retorna a opacidade [0..max_opacity] do selo nos 5 primeiros segundos da parte."""
    if t_rel_sec < 0.0 or t_rel_sec >= duration_sec or duration_sec <= 0.0:
        return 0.0
    factor = 1.0
    if fade_in_sec > 0.0 and t_rel_sec < fade_in_sec:
        factor = min(factor, t_rel_sec / fade_in_sec)
    remaining = duration_sec - t_rel_sec
    if fade_out_sec > 0.0 and remaining < fade_out_sec:
        factor = min(factor, remaining / fade_out_sec)
    return max(0.0, min(max_opacity, max_opacity * factor))


def _render_badge_with_pillow(
    label: str,
    out_w: int,
    font_path: Path | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Renderiza o selo com supersampling 2x replicando exatamente o estilo CSS do preview."""
    from PIL import Image, ImageDraw, ImageFont  # type: ignore

    # Preview de referência: largura 268px -> texto 11px bold, px-2 (8px), py-0.5 (2px), rounded (4px)
    scale = out_w / 268.0
    ss = 2  # 2x supersampling para bordas e tipografia ultra nítidas

    font_px = max(16, int(round(11.0 * scale * ss)))
    pad_x = max(8, int(round(8.0 * scale * ss)))
    pad_y = max(4, int(round(4.0 * scale * ss)))
    radius = max(4, int(round(4.0 * scale * ss)))
    border_w = max(2, int(round(0.85 * scale * ss)))
    letter_spacing = max(1, int(round(0.32 * scale * ss)))  # tracking-wide (~0.025em)

    if font_path is not None and font_path.exists():
        font = ImageFont.truetype(str(font_path), font_px)
    else:
        font = ImageFont.load_default()

    # Medição exata com tracking-wide caractere por caractere
    dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    draw_m = ImageDraw.Draw(dummy)
    char_widths: list[int] = []
    max_ascent = 0
    max_descent = 0
    for ch in label:
        bbox = draw_m.textbbox((0, 0), ch, font=font)
        cw = max(1, int(round(draw_m.textlength(ch, font=font))))
        char_widths.append(cw)
        max_ascent = max(max_ascent, -bbox[1])
        max_descent = max(max_descent, bbox[3])

    full_bbox = draw_m.textbbox((0, 0), label, font=font)
    text_h = max(font_px, full_bbox[3] - full_bbox[1])
    text_w = sum(char_widths) + letter_spacing * max(0, len(label) - 1)

    w_ss = text_w + pad_x * 2 + border_w * 2
    h_ss = text_h + pad_y * 2 + border_w * 2

    img = Image.new("RGBA", (w_ss, h_ss), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Fundo #0B0E14 com 80% de opacidade (rgba(11, 14, 20, 204)) e ring-1 white/15 (rgba(255,255,255,38))
    inset = border_w // 2
    draw.rounded_rectangle(
        [inset, inset, w_ss - 1 - inset, h_ss - 1 - inset],
        radius=radius,
        fill=(11, 14, 20, 204),
        outline=(255, 255, 255, 38),
        width=border_w,
    )

    cursor_x = pad_x + border_w
    text_y = pad_y + border_w - full_bbox[1]
    for ch, cw in zip(label, char_widths):
        draw.text((cursor_x, text_y), ch, font=font, fill=(255, 255, 255, 255))
        cursor_x += cw + letter_spacing

    final_w = max(2, int(round(w_ss / ss)))
    final_h = max(2, int(round(h_ss / ss)))
    img_final = img.resize((final_w, final_h), Image.Resampling.LANCZOS)
    rgba = np.asarray(img_final, dtype=np.uint8)
    bgr = cv2.cvtColor(rgba[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
    return bgr, alpha


def _render_badge_with_opencv(label: str, out_w: int) -> tuple[np.ndarray, np.ndarray]:
    """Fallback puro OpenCV caso Pillow não esteja instalado."""
    scale = out_w / 1080.0
    font_face = cv2.FONT_HERSHEY_DUPLEX
    font_scale = max(0.5, 1.35 * scale)
    thickness = max(2, int(round(2.5 * scale)))
    (tw, th), baseline = cv2.getTextSize(label, font_face, font_scale, thickness)
    pad_x = max(12, int(round(32 * scale)))
    pad_y = max(8, int(round(16 * scale)))
    w = tw + pad_x * 2
    h = th + baseline + pad_y * 2

    bgr = np.zeros((h, w, 3), dtype=np.uint8)
    bgr[:, :] = (20, 14, 11)  # #0B0E14 em BGR
    alpha = np.full((h, w, 1), 204.0 / 255.0, dtype=np.float32)

    cv2.rectangle(bgr, (1, 1), (w - 2, h - 2), (60, 60, 60), thickness=max(1, int(round(2 * scale))))
    cv2.putText(
        bgr,
        label,
        (pad_x, pad_y + th),
        font_face,
        font_scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )
    return bgr, alpha


def create_sequence_badge_sprite(
    *,
    part_index: int,
    total_parts: int,
    segment_duration_sec: float,
    out_w: int,
    out_h: int,
    cfg: SequenceBadgeConfig,
    fonts_dir: Path,
    logger: logging.Logger | None = None,
) -> RenderedBadgeSprite | None:
    """Pré-renderiza o sprite 'PARTE k/N' com fonte, design e posição exatos do preview."""
    if not cfg.enabled or segment_duration_sec <= 0.0:
        return None

    label = f"PARTE {part_index}/{total_parts}"
    font_path = resolve_preview_font_path(fonts_dir, cfg.font_filename, logger=logger)

    try:
        bgr, alpha = _render_badge_with_pillow(label, out_w=out_w, font_path=font_path)
    except Exception:
        bgr, alpha = _render_badge_with_opencv(label, out_w=out_w)

    sz = cfg.safe_zones
    x = int(round(out_w * sz.badge_x_ratio))
    y = int(round(out_h * sz.badge_y_ratio))
    x = max(0, min(out_w - bgr.shape[1], x))
    y = max(0, min(out_h - bgr.shape[0], y))

    return RenderedBadgeSprite(
        bgr=bgr,
        alpha=alpha,
        x=x,
        y=y,
        duration_sec=min(float(segment_duration_sec), float(cfg.duration_sec)),
        fade_in_sec=float(cfg.fade_in_sec),
        fade_out_sec=float(cfg.fade_out_sec),
    )


def composite_badge_onto_frame(
    frame_bgr: np.ndarray,
    sprite: RenderedBadgeSprite | None,
    t_rel_sec: float,
) -> np.ndarray:
    """Sobrepõe o selo 'PARTE k/N' no frame BGR (em-place) apenas durante os 5 primeiros segundos."""
    if sprite is None:
        return frame_bgr
    opacity = compute_badge_opacity(
        t_rel_sec=t_rel_sec,
        duration_sec=sprite.duration_sec,
        fade_in_sec=sprite.fade_in_sec,
        fade_out_sec=sprite.fade_out_sec,
    )
    if opacity <= 1e-4:
        return frame_bgr

    sh, sw = sprite.bgr.shape[:2]
    fh, fw = frame_bgr.shape[:2]
    if sprite.x >= fw or sprite.y >= fh:
        return frame_bgr

    x2 = min(fw, sprite.x + sw)
    y2 = min(fh, sprite.y + sh)
    cw = x2 - sprite.x
    ch = y2 - sprite.y
    if cw <= 0 or ch <= 0:
        return frame_bgr

    roi = frame_bgr[sprite.y : y2, sprite.x : x2].astype(np.float32)
    fg = sprite.bgr[:ch, :cw].astype(np.float32)
    a = sprite.alpha[:ch, :cw] * opacity
    blended = fg * a + roi * (1.0 - a)
    frame_bgr[sprite.y : y2, sprite.x : x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return frame_bgr
