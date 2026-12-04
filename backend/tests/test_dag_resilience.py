"""Testes unitários de resiliência: hash de configuração, persistência atômica e SQLite WAL."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import AcceleratorType, HardwareProfile, JobConfig
from core.models import JobState, JobStatus
from core.queue_db import JobQueueDB
from core.storage import JobWorkspace, atomic_write_model, compute_stage_config_hash, load_and_validate_model


def test_config_hash_determinism_and_invalidation() -> None:
    h1 = compute_stage_config_hash("1.0", {"min": 60, "max": 120}, {"s0": "abc"})
    h2 = compute_stage_config_hash("1.0", {"max": 120, "min": 60}, {"s0": "abc"})
    h3 = compute_stage_config_hash("1.0", {"min": 70, "max": 120}, {"s0": "abc"})
    assert h1 == h2
    assert h1 != h3


def test_atomic_persistence_and_queue_db(tmp_path: Path) -> None:
    ws = JobWorkspace.create(tmp_path, "abcdef1234567890", "job01")
    hw = HardwareProfile(
        accelerator=AcceleratorType.CPU,
        device_name="Test CPU",
        cpu_count=4,
        ram_gb=16.0,
        asr_model="small",
        asr_compute_type="int8",
        asr_beam_size=2,
        video_encoder="libx264",
        available_encoders=["libx264"],
        ffmpeg_path="ffmpeg",
        ffprobe_path="ffprobe",
        face_sample_stride=2,
        max_parallel_renders=1,
    )
    state = JobState(
        job_id="job01",
        input_sha256="abcdef1234567890",
        source_filename="novela_ep10.mp4",
        status=JobStatus.RUNNING,
        hardware_profile=hw,
        config=JobConfig(),
    )
    atomic_write_model(ws.job_state_path, state)
    loaded = load_and_validate_model(ws.job_state_path, JobState)
    assert loaded.job_id == "job01"

    db = JobQueueDB(tmp_path)
    db.upsert_job(loaded, ws.root)
    assert db.get_job_dir("job01") == ws.root.resolve()
    jobs = db.list_jobs()
    assert len(jobs) == 1
    assert jobs[0]["source_filename"] == "novela_ep10.mp4"
