"""Script de diagnóstico do ambiente local (FFmpeg, Python, GPU CUDA/MPS e bibliotecas)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.config import AppSettings, SpeedMode, detect_hardware_profile


def main() -> int:
    settings = AppSettings()
    profile = detect_hardware_profile(
        ffmpeg_bin=settings.ffmpeg_bin,
        ffprobe_bin=settings.ffprobe_bin,
        speed_mode=SpeedMode.QUALITY,
    )
    print(json.dumps(profile.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
