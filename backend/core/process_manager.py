"""Gerenciador seguro de subprocessos FFmpeg/FFprobe com cancelamento gracioso sem zumbis."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import IO, Any

from core.exceptions import JobCancelledError, NovelaCutError


class CancellationToken:
    def __init__(self, sentinel_file: Path | None = None) -> None:
        self._event = threading.Event()
        self._sentinel_file = sentinel_file

    def cancel(self) -> None:
        self._event.set()
        if self._sentinel_file is not None:
            try:
                self._sentinel_file.parent.mkdir(parents=True, exist_ok=True)
                self._sentinel_file.write_text("cancelled", encoding="utf-8")
            except OSError:
                pass

    def reset(self) -> None:
        self._event.clear()
        if self._sentinel_file is not None and self._sentinel_file.exists():
            try:
                self._sentinel_file.unlink()
            except OSError:
                pass

    @property
    def is_cancelled(self) -> bool:
        if self._event.is_set():
            return True
        if self._sentinel_file is not None and self._sentinel_file.exists():
            self._event.set()
            return True
        return False

    def raise_if_cancelled(self, stage: str | None = None) -> None:
        if self.is_cancelled:
            raise JobCancelledError("Execução cancelada pelo usuário.", stage=stage)


def terminate_process_tree(proc: subprocess.Popen[Any], grace_sec: float = 3.0) -> None:
    if proc.poll() is not None:
        return
    is_windows = os.name == "nt"
    try:
        if is_windows:
            try:
                proc.send_signal(signal.CTRL_BREAK_EVENT)  # type: ignore[attr-defined]
            except (OSError, ValueError, AttributeError):
                proc.terminate()
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (ProcessLookupError, OSError):
        return

    deadline = time.monotonic() + grace_sec
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.05)

    try:
        if is_windows:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, timeout=5, check=False)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, OSError, subprocess.SubprocessError):
        try:
            proc.kill()
        except OSError:
            pass
    finally:
        try:
            proc.wait(timeout=2.0)
        except subprocess.SubprocessError:
            pass


class ProcessRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: set[subprocess.Popen[Any]] = set()

    def register(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._processes.add(proc)

    def unregister(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._processes.discard(proc)

    def terminate_all(self, grace_sec: float = 3.0) -> None:
        with self._lock:
            procs = list(self._processes)
        for proc in procs:
            terminate_process_tree(proc, grace_sec=grace_sec)
        with self._lock:
            self._processes.clear()


def _popen_kwargs_for_group() -> dict[str, Any]:
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}  # type: ignore[attr-defined]
    return {"start_new_session": True}


def spawn_managed_process(
    cmd: list[str],
    *,
    registry: ProcessRegistry | None = None,
    stdin: int | IO[Any] | None = None,
    stdout: int | IO[Any] | None = subprocess.PIPE,
    stderr: int | IO[Any] | None = subprocess.PIPE,
    cwd: Path | None = None,
) -> subprocess.Popen[bytes]:
    proc = subprocess.Popen(
        cmd,
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        cwd=str(cwd) if cwd else None,
        **_popen_kwargs_for_group(),
    )
    if registry is not None:
        registry.register(proc)
    return proc


def run_managed_command(
    cmd: list[str],
    *,
    stage: str,
    error_cls: type[NovelaCutError] = NovelaCutError,
    cancel_token: CancellationToken | None = None,
    registry: ProcessRegistry | None = None,
    timeout_sec: float | None = None,
    cwd: Path | None = None,
) -> tuple[str, str]:
    if cancel_token is not None:
        cancel_token.raise_if_cancelled(stage=stage)

    proc = spawn_managed_process(
        cmd,
        registry=registry,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
    )
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []

    def _drain(stream: IO[bytes] | None, target: list[bytes]) -> None:
        if stream is None:
            return
        try:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                target.append(chunk)
        finally:
            try:
                stream.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    start_time = time.monotonic()
    try:
        while proc.poll() is None:
            if cancel_token is not None and cancel_token.is_cancelled:
                terminate_process_tree(proc)
                raise JobCancelledError("Subprocesso interrompido por cancelamento do job.", stage=stage)
            if timeout_sec is not None and (time.monotonic() - start_time) > timeout_sec:
                terminate_process_tree(proc)
                raise error_cls(f"Tempo limite excedido ({timeout_sec:.0f}s) ao executar: {cmd[0]}", stage=stage)
            time.sleep(0.05)

        t_out.join(timeout=5.0)
        t_err.join(timeout=5.0)
        stdout_text = b"".join(stdout_chunks).decode("utf-8", errors="replace")
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise error_cls(
                f"Comando '{cmd[0]}' falhou com código {proc.returncode}.",
                stage=stage,
                stderr=stderr_text,
                details={"command": cmd[:12], "returncode": proc.returncode},
            )
        return stdout_text, stderr_text
    finally:
        if registry is not None:
            registry.unregister(proc)
        if proc.poll() is None:
            terminate_process_tree(proc)
