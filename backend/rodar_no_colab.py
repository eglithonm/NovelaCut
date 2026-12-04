"""Script utilitário para subir o backend NovelaCut Engine no Google Colab (GPU T4) com URL pública.

Uso recomendado em uma célula do Google Colab (Runtime -> Change runtime type -> T4 GPU):

    !git clone <URL_DO_SEU_REPOSITORIO> novelacut
    %cd novelacut/backend
    !python rodar_no_colab.py

O script instala FFmpeg e as dependências Python, inicia o servidor FastAPI na porta 8000
e abre um túnel HTTPS gratuito via Cloudflare Quick Tunnel (sem precisar de conta ou token),
imprimindo a URL pública para colar na aba "Servidor Python" do front-end NovelaCut Studio.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
TUNNEL_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


def _run(cmd: list[str], *, check: bool = True) -> None:
    print(f"-> Executando: {' '.join(cmd)}")
    subprocess.run(cmd, check=check)


def ensure_system_deps() -> None:
    if shutil.which("ffmpeg") is None:
        _run(["apt-get", "update", "-qq"])
        _run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=False)

    # Garante a fonte exata do preview (Plus Jakarta Sans Bold) para o selo PARTE k/N
    fonts_dir = BACKEND_DIR / "assets" / "fonts"
    fonts_dir.mkdir(parents=True, exist_ok=True)
    pjs_font = fonts_dir / "PlusJakartaSans-Bold.ttf"
    if not pjs_font.exists():
        _run(
            [
                "curl",
                "-sL",
                "https://github.com/google/fonts/raw/main/ofl/plusjakartasans/static/PlusJakartaSans-Bold.ttf",
                "-o",
                str(pjs_font),
            ],
            check=False,
        )

    req_file = BACKEND_DIR / "requirements.txt"
    if req_file.exists():
        _run([sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "-r", str(req_file)])

    # Pacotes opcionais para refinamento facial e libs CUDA 12 exigidas pelo CTranslate2/Faster-Whisper
    _run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--prefer-binary",
            "nvidia-cublas-cu12",
            "nvidia-cudnn-cu12",
            "mediapipe",
        ],
        check=False,
    )


def _build_cuda_ld_library_path() -> str:
    """Localiza bibliotecas CUDA 12 (libcublas.so.12 / libcudnn) no site-packages e sistema."""
    import site

    lib_dirs: list[str] = []
    candidates: list[Path] = [
        Path("/usr/local/cuda/lib64"),
        Path("/usr/local/cuda-12/lib64"),
        Path("/usr/local/cuda-12.2/lib64"),
        Path("/usr/local/cuda-12.4/lib64"),
        Path("/usr/local/cuda-12.6/lib64"),
        Path("/usr/lib/x86_64-linux-gnu"),
    ]
    for sp in site.getsitepackages():
        nvidia_root = Path(sp) / "nvidia"
        if nvidia_root.exists():
            for lib_dir in sorted(nvidia_root.glob("*/lib")):
                if lib_dir.is_dir():
                    candidates.insert(0, lib_dir)

    seen: set[str] = set()
    for p in candidates:
        s = str(p)
        if p.is_dir() and s not in seen:
            seen.add(s)
            lib_dirs.append(s)

    existing = os.environ.get("LD_LIBRARY_PATH", "")
    if existing:
        lib_dirs.append(existing)
    return ":".join(lib_dirs)


def ensure_cloudflared() -> Path:
    existing = shutil.which("cloudflared")
    if existing:
        return Path(existing)
    target = Path("/usr/local/bin/cloudflared")
    _run(["curl", "-sL", CLOUDFLARED_URL, "-o", str(target)])
    target.chmod(0o755)
    return target


def _cleanup_previous_processes() -> None:
    """Encerra instâncias antigas de uvicorn/cloudflared caso o usuário clique Parar e Play novamente."""
    for pattern in ("uvicorn api_server:app", "cloudflared tunnel"):
        subprocess.run(["pkill", "-f", pattern], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.8)


def _wait_for_health(url: str, timeout_sec: float = 25.0) -> bool:
    import urllib.request

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=4.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def start_server_and_tunnel(port: int = 8000) -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    _cleanup_previous_processes()

    env = os.environ.copy()
    env["PYTHONPATH"] = str(BACKEND_DIR)
    cuda_ld = _build_cuda_ld_library_path()
    if cuda_ld:
        env["LD_LIBRARY_PATH"] = cuda_ld

    print("-> Iniciando servidor FastAPI na porta", port, "...", flush=True)
    uvicorn_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "api_server:app",
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
        ],
        cwd=str(BACKEND_DIR),
        env=env,
    )

    if not _wait_for_health(f"http://127.0.0.1:{port}/health", timeout_sec=35.0):
        uvicorn_proc.terminate()
        raise RuntimeError(f"Servidor FastAPI não respondeu em http://127.0.0.1:{port}/health.")

    print("-> FastAPI online localmente! Abrindo túnel HTTPS gratuito...", flush=True)
    cloudflared_bin = ensure_cloudflared()
    tunnel_proc = subprocess.Popen(
        [
            str(cloudflared_bin),
            "tunnel",
            "--url",
            f"http://127.0.0.1:{port}",
            "--no-autoupdate",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    public_url: str | None = None
    recent_lines: list[str] = []
    assert tunnel_proc.stdout is not None
    try:
        for line in tunnel_proc.stdout:
            recent_lines.append(line.rstrip())
            if len(recent_lines) > 25:
                recent_lines.pop(0)
            match = TUNNEL_URL_RE.search(line)
            if match and public_url is None:
                public_url = match.group(0)
                print("\n" + "=" * 72, flush=True)
                print("NOVELACUT ENGINE ONLINE NO GOOGLE COLAB!", flush=True)
                print("Cole esta URL no campo 'URL do Servidor de Processamento' do site:", flush=True)
                print(f"   {public_url}", flush=True)
                print("=" * 72, flush=True)
                ok = _wait_for_health(f"{public_url}/health", timeout_sec=20.0)
                if ok:
                    print("Conexão pública verificada (200 OK). Pode clicar em 'Testar /health' no site!\n", flush=True)
                else:
                    print("Aguarde ~10 segundos para o DNS do link propagar e clique em 'Testar /health' no site.\n", flush=True)

        if public_url is None:
            print("\nCloudflare Tunnel encerrou sem gerar URL. Últimas linhas:", flush=True)
            for l in recent_lines:
                print("  ", l, flush=True)
    except KeyboardInterrupt:
        print("\nEncerrando servidor e túnel...", flush=True)
    finally:
        tunnel_proc.terminate()
        uvicorn_proc.terminate()


if __name__ == "__main__":
    ensure_system_deps()
    start_server_and_tunnel(port=int(os.environ.get("NOVELACUT_PORT", "8000")))
