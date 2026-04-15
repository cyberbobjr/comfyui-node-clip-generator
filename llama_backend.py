"""
llama_backend — shared llama.cpp server lifecycle + chat for Gemma4 nodes.

All server state (subprocess handle, vision flag) is module-level because
llama-server is a single process-global resource on the host. Every node
in this package talks to the same server.
"""

import base64
import json
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zipfile


LLAMA_INSTALL_DIR = r"C:\llama"
MODELS_DIR = r"C:\models"
LLAMA_RELEASE_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b8664/"
    "llama-b8664-bin-win-cuda-cu12.4-x64.zip"
)

# Module-level state — the llama-server process is global to the host.
_llama_process = None
_llama_has_vision = False


def scan_models_folder() -> list:
    """Return non-mmproj .gguf filenames in MODELS_DIR, or a placeholder list."""
    if not os.path.isdir(MODELS_DIR):
        try:
            os.makedirs(MODELS_DIR, exist_ok=True)
        except Exception:
            pass
    try:
        ggufs = sorted([
            f for f in os.listdir(MODELS_DIR)
            if f.lower().endswith(".gguf") and "mmproj" not in f.lower()
        ])
        return ggufs if ggufs else ["No GGUFs found in C:\\models\\"]
    except Exception:
        return ["No GGUFs found in C:\\models\\"]


def check_health(server_url: str = "http://127.0.0.1:8080") -> bool:
    try:
        req = urllib.request.Request(f"{server_url}/health", method="GET")
        with urllib.request.urlopen(req, timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def find_or_install_llama() -> str:
    """Locate llama-server.exe, auto-downloading to C:\\llama\\ if absent.
    Returns full path to exe, or '❌ ...' error string.
    """
    candidate = os.path.join(LLAMA_INSTALL_DIR, "llama-server.exe")
    if os.path.isfile(candidate):
        return candidate

    try:
        result = subprocess.run(
            ["where", "llama-server"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=5,
        )
        if result.returncode == 0:
            found = result.stdout.strip().split("\n")[0].strip()
            if found and os.path.isfile(found):
                print(f"[llama_backend] Found llama-server in PATH: {found}")
                return found
    except Exception:
        pass

    common = [
        r"C:\llama\llama-server.exe",
        r"C:\Program Files\llama.cpp\llama-server.exe",
        os.path.expanduser(r"~\llama\llama-server.exe"),
    ]
    for p in common:
        if os.path.isfile(p):
            return p

    print(f"\n{'='*60}")
    print(f"[llama_backend] llama-server not found. Auto-installing to {LLAMA_INSTALL_DIR}...")
    print(f"Downloading: {LLAMA_RELEASE_URL}")
    print(f"{'='*60}\n")

    try:
        os.makedirs(LLAMA_INSTALL_DIR, exist_ok=True)
        zip_path = os.path.join(LLAMA_INSTALL_DIR, "llama_install.zip")
        urllib.request.urlretrieve(LLAMA_RELEASE_URL, zip_path)
        print("[llama_backend] Download complete. Extracting...")

        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                filename = os.path.basename(member)
                if not filename:
                    continue
                source = zf.open(member)
                target_path = os.path.join(LLAMA_INSTALL_DIR, filename)
                with open(target_path, "wb") as target:
                    target.write(source.read())

        os.remove(zip_path)
        print(f"[llama_backend] Extracted to {LLAMA_INSTALL_DIR}")

        if os.path.isfile(candidate):
            print(f"[llama_backend] ✅ llama-server installed at {candidate}")
            return candidate
        return f"❌ Installation completed but llama-server.exe not found in {LLAMA_INSTALL_DIR}"
    except Exception as e:
        return f"❌ Auto-install failed: {e}. Download manually from: {LLAMA_RELEASE_URL}"


def ensure_running(server_url: str, llama_exe: str, model_path: str,
                   want_vision: bool = False) -> str:
    """Boot llama-server if not already running, wait for health check.

    If the server is running without vision but want_vision is True, kill and
    relaunch with --mmproj. Auto-detects mmproj alongside the main GGUF.
    """
    global _llama_process, _llama_has_vision

    if check_health(server_url):
        if want_vision and not _llama_has_vision:
            print("[llama_backend] Running server has no vision but want_vision is ON — restarting with mmproj...")
            kill_server()
            freed = False
            for i in range(30):
                if not check_health(server_url):
                    freed = True
                    print(f"[llama_backend] Port freed after {i+1}s.")
                    break
                time.sleep(1)
            if not freed:
                return "❌ Old llama-server did not release the port within 30s. Kill it manually and retry."
            time.sleep(2)
        else:
            return f"✅ llama-server already running{' (vision)' if _llama_has_vision else ''}"

    if not os.path.isfile(llama_exe):
        return f"❌ llama-server not found at: {llama_exe}"
    if not os.path.isfile(model_path):
        return f"❌ Model GGUF not found at: {model_path}"

    mmproj_path = None
    models_dir = os.path.dirname(model_path)
    if want_vision:
        for f in os.listdir(models_dir):
            if "mmproj" in f.lower() and f.lower().endswith(".gguf"):
                mmproj_path = os.path.join(models_dir, f)
                print(f"[llama_backend] mmproj found: {mmproj_path} — vision enabled")
                break
    else:
        print("[llama_backend] want_vision is OFF — skipping mmproj, text-only mode")

    cmd = [
        llama_exe,
        "-m", model_path,
        "-ngl", "99",
        "--ctx-size", "8192",
        "--flash-attn", "on",
        "--reasoning-budget", "0",
    ]
    if mmproj_path:
        cmd += ["--mmproj", mmproj_path]

    log_path = os.path.join(tempfile.gettempdir(), "gemma4_llama_server.log")
    print(f"[llama_backend] Launching: {' '.join(cmd)}")
    print(f"[llama_backend] Server log: {log_path}")
    try:
        CREATE_NEW_PROCESS_GROUP = 0x00000200
        DETACHED_PROCESS = 0x00000008
        log_fh = open(log_path, "w", encoding="utf-8", errors="replace")
        _llama_process = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            creationflags=CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS,
        )
    except Exception as e:
        return f"❌ Failed to start llama-server: {e}"

    print(f"[llama_backend] llama-server starting {'with vision' if mmproj_path else 'text-only'}, waiting for health check...")
    max_wait = 120
    waited = 0
    while waited < max_wait:
        rc = _llama_process.poll()
        if rc is not None:
            tail = ""
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    tail = f.read()[-1500:]
            except Exception:
                pass
            return f"❌ llama-server exited with code {rc} after {waited}s. Log tail:\n{tail}"
        if check_health(server_url):
            _llama_has_vision = bool(mmproj_path)
            return f"✅ llama-server started ({waited}s){' — vision enabled' if mmproj_path else ''}"
        time.sleep(2)
        waited += 2

    return f"❌ llama-server health check timed out after 120s. Check log: {log_path}"


def kill_server():
    """Kill llama-server process to free VRAM."""
    global _llama_process, _llama_has_vision
    for proc_name in ["llama-server.exe", "llama-server", "llama-cli.exe"]:
        try:
            subprocess.run(
                ["taskkill", "/F", "/IM", proc_name],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=10,
            )
        except Exception:
            pass
    if _llama_process is not None:
        try:
            _llama_process.kill()
        except Exception:
            pass
    _llama_process = None
    _llama_has_vision = False
    print("[llama_backend] llama-server killed — VRAM freed.")


def call_chat(server_url: str, system_prompt: str, user_text: str,
              image_path: str = None, max_tokens: int = 800,
              temperature: float = 1.0, top_p: float = 0.95,
              top_k: int = 64, seed: int = -1) -> str:
    """Call /v1/chat/completions. Returns assistant text, or '❌ ...' on error.

    If image_path is provided (and file exists), sends it as a multimodal
    image_url block — requires the server to be running with mmproj.
    """
    endpoint = f"{server_url}/v1/chat/completions"

    if image_path and os.path.exists(image_path):
        try:
            with open(image_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode("utf-8")
            user_content = [
                {"type": "image_url",
                 "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": user_text},
            ]
            print("[llama_backend] Image sent as base64 vision input")
        except Exception as e:
            print(f"[llama_backend] Image encode failed, falling back to text: {e}")
            user_content = user_text
    else:
        user_content = user_text

    payload = {
        "model": "gemma4",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }

    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        content = result["choices"][0]["message"]["content"]
        return content.strip()
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        print(f"[llama_backend] HTTP {e.code} from llama-server. Body:\n{body}")
        return f"❌ llama-server HTTP {e.code}: {body[:500] if body else e.reason}"
    except urllib.error.URLError as e:
        return f"❌ llama-server connection failed: {e}"
    except Exception as e:
        return f"❌ Error calling llama-server: {e}"


def tensor_to_tempfile(image_tensor) -> str:
    """Convert a ComfyUI IMAGE tensor (B,H,W,C) to a 512px JPEG for LLM vision.

    JPEG q=75 at 512px keeps base64 payload small enough not to blow context.
    """
    import numpy as np
    from PIL import Image as PILImage

    frame = image_tensor[0] if image_tensor.ndim == 4 else image_tensor
    arr = (frame.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    pil_img = PILImage.fromarray(arr, mode="RGB")

    max_side = 512
    w, h = pil_img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        pil_img = pil_img.resize((int(w * scale), int(h * scale)), PILImage.LANCZOS)

    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    pil_img.save(tmp.name, format="JPEG", quality=75, optimize=True)
    tmp.close()
    return tmp.name
