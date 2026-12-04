"""Logging estruturado por job (console + job.log + ring buffer para UI)."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


class RingBufferLogHandler(logging.Handler):
    def __init__(self, max_entries: int = 500) -> None:
        super().__init__()
        self._buffer: deque[str] = deque(maxlen=max_entries)
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            with self._lock:
                self._buffer.append(msg)
        except Exception:
            self.handleError(record)

    def get_lines(self, tail: int = 200) -> list[str]:
        with self._lock:
            return list(self._buffer)[-tail:]


class JobLogger:
    def __init__(self, job_id: str, log_file: Path, level: int = logging.INFO) -> None:
        self.job_id = job_id
        self.log_file = log_file
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(f"novelacut.job.{job_id}")
        self.logger.setLevel(level)
        self.logger.propagate = False
        self.close()

        formatter = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(self.log_file, mode="a", encoding="utf-8")
        fh.setFormatter(formatter)
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        self.ring_handler = RingBufferLogHandler(max_entries=600)
        self.ring_handler.setFormatter(formatter)

        self.logger.addHandler(fh)
        self.logger.addHandler(ch)
        self.logger.addHandler(self.ring_handler)

    def info(self, msg: str, *args: object) -> None:
        self.logger.info(msg, *args)

    def warning(self, msg: str, *args: object) -> None:
        self.logger.warning(msg, *args)

    def error(self, msg: str, *args: object) -> None:
        self.logger.error(msg, *args)

    def debug(self, msg: str, *args: object) -> None:
        self.logger.debug(msg, *args)

    def recent_lines(self, tail: int = 200) -> list[str]:
        return self.ring_handler.get_lines(tail=tail)

    @contextmanager
    def stage_timer(self, stage_name: str) -> Iterator[dict[str, float]]:
        metrics: dict[str, float] = {}
        self.info(">>> Iniciando estágio [%s]", stage_name)
        t0 = time.perf_counter()
        try:
            yield metrics
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            metrics["elapsed_sec"] = elapsed
            self.error("xxx Estágio [%s] falhou após %.2fs: %s", stage_name, elapsed, exc)
            raise
        else:
            elapsed = time.perf_counter() - t0
            metrics["elapsed_sec"] = elapsed
            self.info("<<< Estágio [%s] concluído em %.2fs", stage_name, elapsed)

    def close(self) -> None:
        for handler in list(self.logger.handlers):
            try:
                handler.flush()
                handler.close()
            finally:
                self.logger.removeHandler(handler)


def setup_job_logger(job_id: str, log_file: Path, level: int = logging.INFO) -> logging.Logger:
    """Cria e retorna o logging.Logger estruturado para o job (console + arquivo job.log)."""
    return JobLogger(job_id=job_id, log_file=log_file, level=level).logger

