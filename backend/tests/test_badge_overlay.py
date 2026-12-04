"""Testes unitários do selo de sequência 'PARTE k/N' (estilo exato do preview, posição e 5s fixos)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import SequenceBadgeConfig
from pipeline.badge_overlay import (
    composite_badge_onto_frame,
    compute_badge_opacity,
    create_sequence_badge_sprite,
)


def test_badge_opacity_always_first_5_seconds() -> None:
    assert compute_badge_opacity(0.0, duration_sec=5.0) == 0.0
    assert compute_badge_opacity(0.5, duration_sec=5.0) > 0.90
    assert compute_badge_opacity(4.5, duration_sec=5.0) > 0.90
    assert compute_badge_opacity(4.9, duration_sec=5.0) > 0.0
    assert compute_badge_opacity(5.0, duration_sec=5.0) == 0.0
    assert compute_badge_opacity(12.0, duration_sec=5.0) == 0.0


def test_badge_sprite_position_and_compositing(tmp_path: Path) -> None:
    cfg = SequenceBadgeConfig()
    assert cfg.duration_sec == 5.0
    assert cfg.safe_zones.badge_x_ratio == 0.145
    assert cfg.safe_zones.badge_y_ratio == 0.195

    sprite = create_sequence_badge_sprite(
        part_index=2,
        total_parts=4,
        segment_duration_sec=90.0,
        out_w=1080,
        out_h=1920,
        cfg=cfg,
        fonts_dir=tmp_path,
    )
    assert sprite is not None
    assert sprite.duration_sec == 5.0
    assert abs(sprite.x - round(1080 * 0.145)) <= 1
    assert abs(sprite.y - round(1920 * 0.195)) <= 1

    frame = np.full((1920, 1080, 3), 120, dtype=np.uint8)
    frame_at_2s = composite_badge_onto_frame(frame.copy(), sprite, t_rel_sec=2.0)
    # Selo deve alterar pixels dentro da região do sprite aos 2.0s
    assert not np.array_equal(frame_at_2s, frame)

    frame_at_5s = composite_badge_onto_frame(frame.copy(), sprite, t_rel_sec=5.0)
    # Após 5.0s, o selo desaparece completamente
    assert np.array_equal(frame_at_5s, frame)
