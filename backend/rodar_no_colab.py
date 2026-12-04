"""Script utilitário para subir o backend NovelaCut Engine no Google Colab (GPU T4) com URL pública.

Uso recomendado em uma célula do Google Colab (Runtime -> Change runtime type -> T4 GPU):

    !rm -rf novelacut && git clone <URL_DO_SEU_REPOSITORIO> novelacut
    %cd novelacut/backend
    !python rodar_no_colab.py

O script instala FFmpeg e as dependências Python, inicia o servidor FastAPI na porta 8000
e abre um túnel HTTPS gratuito com fallback automático caso o Cloudflare retorne 429:
  1. Ngrok (se a variável de ambiente NGROK_AUTHTOKEN estiver definida)
  2. Cloudflare Quick Tunnel (*.trycloudflare.com)
  3. localhost.run via SSH (*.lhr.life — grátis, sem conta, sem tela intermediária)
  4. Pinggy via SSH (*.a.free.pinggy.link — grátis, sem conta, sem tela intermediária)
"""

from __future__ import annotations

import os
import re
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
PLUS_JAKARTA_BOLD_URL = (
    "https://fonts.gstatic.com/s/plusjakartasans/v12/LDIbaomQNQcsA88c7O9yZ4KMCoOg4IA6-91aHEjcWuA_TknNSg.ttf"
)

CLOUDFLARE_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
LHR_URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.lhr\.life")
PINGGY_URL_RE = re.compile(r"https://[a-zA-Z0-9.-]+\.pinggy\.link")


def _run(cmd: list[str], *, check: bool = True) -> None:
    print(f"-> Executando: {' '.join(cmd)}")
    subprocess.run(cmd, check=check)


def _is_valid_ttf(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 10_000:
        return False
    try:
        return path.read_bytes()[:4] in (b"\x00\x01\x00\x00", b"OTTO", b"true", b"ttcf")
    except OSError:
        return False


def ensure_system_deps() -> None:
    missing_apt: list[str] = []
    if shutil.which("ffmpeg") is None:
        missing_apt.append("ffmpeg")
    if shutil.which("ssh") is None:
        missing_apt.append("openssh-client")
    if missing_apt:
        _run(["apt-get", "update", "-qq"])
        _run(["apt-get", "install", "-y", "-qq", *missing_apt], check=False)

    # Garante a fonte exata do preview (Plus Jakarta Sans Bold) para o selo PARTE k/N
    fonts_dir = BACKEND_DIR / "assets" / "fonts"
    fonts_dir.mkdir(parents=True, exist_ok=True)
    pjs_font = fonts_dir / "PlusJakartaSans-Bold.ttf"
    if not _is_valid_ttf(pjs_font):
        _run(["curl", "-fsSL", PLUS_JAKARTA_BOLD_URL, "-o", str(pjs_font)], check=False)
        if not _is_valid_ttf(pjs_font) and pjs_font.exists():
            pjs_font.unlink(missing_ok=True)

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
    _run(["curl", "-fsSL", CLOUDFLARED_URL, "-o", str(target)])
    target.chmod(0o755)
    return target


def _cleanup_previous_processes() -> None:
    """Encerra instâncias antigas de uvicorn/túneis caso o usuário clique Parar e Play novamente."""
    for pattern in (
        "uvicorn api_server:app",
        "cloudflared tunnel",
        "nokey@localhost.run",
        "a.pinggy.io",
    ):
        subprocess.run(["pkill", "-f", pattern], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.8)


def _wait_for_health(url: str, timeout_sec: float = 25.0) -> bool:
    import urllib.request

    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(
                url,
                headers={"ngrok-skip-browser-warning": "true", "User-Agent": "NovelaCutColab/1.0"},
            )
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def _print_banner(public_url: str, provider_name: str) -> None:
    print("\n" + "=" * 72, flush=True)
    print(f"NOVELACUT ENGINE ONLINE NO GOOGLE COLAB ({provider_name})!", flush=True)
    print("Cole esta URL no campo 'URL do Servidor de Processamento' do site:", flush=True)
    print(f"   {public_url}", flush=True)
    print("=" * 72, flush=True)
    ok = _wait_for_health(f"{public_url}/health", timeout_sec=20.0)
    if ok:
        print("Conexão pública verificada (200 OK). Pode clicar em 'Testar /health' no site!\n", flush=True)
    else:
        print("Aguarde ~10 segundos para o DNS do link propagar e clique em 'Testar /health' no site.\n", flush=True)


def _spawn_and_wait_url(
    cmd: list[str],
    url_regex: re.Pattern[str],
    provider_name: str,
    startup_timeout_sec: float = 22.0,
) -> tuple[subprocess.Popen[str] | None, str | None, list[str]]:
    """Inicia um processo de túnel e aguarda até capturar a URL HTTPS pública."""
    print(f"-> Tentando túnel HTTPS via {provider_name}...", flush=True)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    recent_lines: list[str] = []
    deadline = time.monotonic() + startup_timeout_sec

    while time.monotonic() < deadline:
        if proc.poll() is not None:
            # Processo encerrou antes de gerar URL; drena saída restante
            for rem in proc.stdout:
                recent_lines.append(rem.rstrip())
            break
        ready, _, _ = select.select([proc.stdout], [], [], 0.5)
        if not ready:
            continue
        line = proc.stdout.readline()
        if not line:
            continue
        clean = line.rstrip()
        recent_lines.append(clean)
        if len(recent_lines) > 20:
            recent_lines.pop(0)
        match = url_regex.search(clean)
        if match:
            return proc, match.group(0), recent_lines

    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
    return None, None, recent_lines


def _try_ngrok(port: int) -> tuple[object | None, str | None]:
    token = os.environ.get("NGROK_AUTHTOKEN", "").strip()
    if not token:
        return None, None
    print("-> NGROK_AUTHTOKEN detectado! Abrindo túnel via ngrok...", flush=True)
    _run([sys.executable, "-m", "pip", "install", "-q", "pyngrok"], check=False)
    try:
        from pyngrok import ngrok  # type: ignore

        ngrok.set_auth_token(token)
        tunnel = ngrok.connect(port, bind_tls=True)
        return ngrok, str(tunnel.public_url)
    except Exception as exc:
        print(f"-> Ngrok indisponível ({exc}); seguindo para túneis gratuitos sem conta...", flush=True)
        return None, None


def _open_public_tunnel(port: int) -> tuple[subprocess.Popen[str] | None, object | None, str | None, str]:
    """Tenta abrir túnel HTTPS público com fallback automático se Cloudflare retornar 429."""
    # 1. Ngrok (opcional se o usuário configurar NGROK_AUTHTOKEN)
    ngrok_mod, ngrok_url = _try_ngrok(port)
    if ngrok_url:
        return None, ngrok_mod, ngrok_url, "Ngrok"

    # 2. Cloudflare Quick Tunnel (com 1 retry rápido caso haja 429 momentâneo)
    try:
        cf_bin = ensure_cloudflared()
        cf_cmd = [
            str(cf_bin),
            "tunnel",
            "--url",
            f"http://127.0.0.1:{port}",
            "--no-autoupdate",
        ]
        for attempt in range(1, 3):
            proc, url, logs = _spawn_and_wait_url(
                cf_cmd,
                CLOUDFLARE_URL_RE,
                f"Cloudflare Quick Tunnel (tentativa {attempt}/2)",
                startup_timeout_sec=18.0,
            )
            if proc and url:
                return proc, None, url, "Cloudflare"
            is_429 = any("429" in ln for ln in logs)
            if is_429:
                print(
                    "-> Cloudflare retornou HTTP 429 (limite temporário no IP do Colab). "
                    + ("Tentando novamente em 4s..." if attempt == 1 else "Alternando para túnel SSH gratuito..."),
                    flush=True,
                )
                if attempt == 1:
                    time.sleep(4.0)
                    continue
                break
            break
    except Exception as exc:
        print(f"-> Cloudflare indisponível ({exc}); alternando para túnel SSH gratuito...", flush=True)

    # 3. localhost.run via SSH (grátis, sem conta, HTTPS limpo sem tela de aviso)
    if shutil.which("ssh"):
        lhr_cmd = [
            "ssh",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
            "-o", "ConnectTimeout=15",
            "-R", f"80:127.0.0.1:{port}",
            "nokey@localhost.run",
        ]
        proc, url, logs = _spawn_and_wait_url(lhr_cmd, LHR_URL_RE, "localhost.run (SSH HTTPS)", startup_timeout_sec=22.0)
        if proc and url:
            return proc, None, url, "localhost.run"
        if logs:
            print("-> localhost.run não retornou URL:", logs[-1], flush=True)

        # 4. Pinggy Free SSH Tunnel (grátis, sem conta, HTTPS limpo na porta 443)
        pinggy_cmd = [
            "ssh",
            "-p", "443",
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ConnectTimeout=15",
            "-R", f"0:127.0.0.1:{port}",
            "a.pinggy.io",
        ]
        proc, url, logs = _spawn_and_wait_url(pinggy_cmd, PINGGY_URL_RE, "Pinggy (SSH HTTPS)", startup_timeout_sec=22.0)
        if proc and url:
            return proc, None, url, "Pinggy"
        if logs:
            print("-> Pinggy não retornou URL:", logs[-1], flush=True)

    return None, None, None, ""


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
    tunnel_proc, ngrok_mod, public_url, provider_name = _open_public_tunnel(port)

    if not public_url:
        print(
            "\nNenhum túnel gratuito conseguiu abrir no IP atual do Colab.\n"
            "Dica: defina um token gratuito do ngrok antes de rodar:\n"
            "  import os; os.environ['NGROK_AUTHTOKEN'] = 'SEU_TOKEN_AQUI'\n",
            flush=True,
        )
        uvicorn_proc.terminate()
        return

    _print_banner(public_url, provider_name)

    try:
        if tunnel_proc is not None and tunnel_proc.stdout is not None:
            for _line in tunnel_proc.stdout:
                pass
        else:
            uvicorn_proc.wait()
    except KeyboardInterrupt:
        print("\nEncerrando servidor e túnel...", flush=True)
    finally:
        if tunnel_proc is not None and tunnel_proc.poll() is None:
            tunnel_proc.terminate()
        if ngrok_mod is not None:
            try:
                ngrok_mod.kill()  # type: ignore[attr-defined]
            except Exception:
                pass
        uvicorn_proc.terminate()


if __name__ == "__main__":
    ensure_system_deps()
    start_server_and_tunnel(port=int(os.environ.get("NOVELACUT_PORT", "8000")))
