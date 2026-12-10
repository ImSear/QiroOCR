"""Own local llama/qev processes, with bounded startup and explicit cleanup."""
from __future__ import annotations
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from .client import ValidationUnavailable, URL_OVERRIDES, URL_POOLS


_SHARED = {"runtime": None, "key": None, "timer": None, "users": 0}
import threading as _threading
_LOCK = _threading.RLock()       # two episodes running concurrently (one in Lens, one validating) share the server


def _shutdown_shared():
    rt = _SHARED["runtime"]
    _SHARED.update(runtime=None, key=None, timer=None, users=0)
    if rt is not None:
        rt._close_now()


import atexit as _atexit
from .client import backend_of, custom_of, model_dir, model_size, quant_of
_atexit.register(_shutdown_shared)


_GPU_VRAM_MB_CACHE: int | None = None


def detect_gpu_vram_mb() -> int:
    """Return total VRAM in MB for the primary CUDA GPU, or 0 if none is detected."""
    global _GPU_VRAM_MB_CACHE
    if _GPU_VRAM_MB_CACHE is not None:
        return _GPU_VRAM_MB_CACHE
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=4,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        vals = [int(ln.strip()) for ln in out.splitlines() if ln.strip().isdigit()]
        _GPU_VRAM_MB_CACHE = max(vals) if vals else 0
    except Exception:
        _GPU_VRAM_MB_CACHE = 0
    return _GPU_VRAM_MB_CACHE


def resolve_parallel_slots(value, adapter: str = "qev") -> int:
    """Resolve the number of concurrent slots for llama.cpp / qev."""
    raw = str(value if value is not None else "1").strip().lower()
    if raw == "auto":
        vram = detect_gpu_vram_mb()
        if vram >= 40000:
            return 8
        if vram >= 20000:
            return 6
        if vram >= 10000:
            return 4
        if vram >= 6000:
            return 2
        return 1
    try:
        return max(1, int(raw))
    except ValueError:
        return 1


class LocalRuntime:
    """llama.cpp + qev processes. Shared across phases: a second validation in the same run
    (or the next extraction) reuses the already loaded server and closes after idle ``linger_s``."""

    def __init__(self, cfg, is_cancelled=None):
        self.cfg, self.is_cancelled = cfg, is_cancelled
        self.processes, self.logs = [], []
        self.linger_s = float(cfg.get("linger_s", 120))
        self.parallel = resolve_parallel_slots(cfg.get("parallel", 1), backend_of(cfg))
        self.qev_workers = 1
        self._pool_key = None
        # If a shared server is waiting for deferred shutdown, this phase reclaims it: cancel
        # the idle timer so it is not terminated while in use.
        if _SHARED["runtime"] is not None and _SHARED["key"] == self._key():
            if _SHARED["timer"]:
                _SHARED["timer"].cancel()
                _SHARED["timer"] = None
            self._shared = True

    def _key(self):
        custom = custom_of(self.cfg)
        return (backend_of(self.cfg), model_size(self.cfg), quant_of(self.cfg), self.cfg.get("url", "http://127.0.0.1:8000"),
                self.parallel,
                str(custom.get("gguf") or "") if backend_of(self.cfg) == "custom" else "")

    def _plan(self, root):
        """Return (llama binary, gguf, mmproj, adapter, name, folder) for the chosen decision model."""
        backend, size, quant = backend_of(self.cfg), model_size(self.cfg), quant_of(self.cfg)
        if backend == "custom":
            custom = custom_of(self.cfg)
            if custom.get("mode") == "url":
                raise ValidationUnavailable("The custom model server is not responding at " + str(custom.get("url") or "(no URL)"))
            gguf = Path(str(custom.get("gguf") or ""))
            proj = Path(str(custom.get("mmproj") or "")) if custom.get("mmproj") else None
            folder = gguf.parent
            if proj is None or not proj.is_file():
                proj = next((p for p in folder.glob("*mmproj*.gguf")), None)
            if not gguf.is_file() or proj is None:
                raise ValidationUnavailable("Custom model: missing .gguf or mmproj (vision projector) file")
            binary = root/".tools/llama/llama-server.exe"
            return binary, gguf, proj, "qev", str(custom.get("name") or gguf.stem), folder
        if quant not in ("Q8_0","Q6_K","Q4_K_M"):
            raise ValidationUnavailable("Unsupported quantization")
        models = model_dir(size, backend)
        ggufs = [p for p in models.glob(f"*{quant}.gguf") if "mmproj" not in p.name]
        projs = list(models.glob("*mmproj*.gguf"))
        binary = root/".tools/llama/llama-server.exe"
        if not (binary.exists() and ggufs and projs and (models/"tokenizer").exists()):
            raise ValidationUnavailable(f"Missing OneJev-{size.upper()} files in {models}. Run setup_onejev.ps1.")
        return binary, ggufs[0], projs[0], "qev", f"OneJev-{size.upper()}-{quant}", models

    def start(self):
        with _LOCK:
            self._start_locked()
            if not getattr(self, "_counted", False):
                _SHARED["users"] = _SHARED.get("users", 0) + 1
                self._counted = True

    def _start_locked(self):
        shared = _SHARED["runtime"]
        if shared is not None and _SHARED["key"] == self._key() and all(p.poll() is None for p in shared.processes):
            if _SHARED["timer"]:
                _SHARED["timer"].cancel()
                _SHARED["timer"] = None
            self.processes, self.logs = shared.processes, shared.logs
            self.qev_workers = getattr(shared, "qev_workers", 1)
            self._shared = True
            return
        if shared is not None:
            _shutdown_shared()
        self._start_new()
        _SHARED.update(runtime=self, key=self._key())
        self._shared = True

    def _start_new(self):
        from urllib.parse import urlparse
        root = Path(__file__).resolve().parents[3]
        binary, gguf, proj, adapter, name, folder = self._plan(root)
        python = root/"venv-onejev"/"Scripts/python.exe"
        tokenizer = folder/"tokenizer"
        if not python.exists() or not binary.exists():
            raise ValidationUnavailable(f"Missing {python.parent.parent.name} or {binary}; run setup_onejev.ps1.")
        if adapter == "qev" and not tokenizer.exists():
            raise ValidationUnavailable(f"Missing tokenizer folder next to {gguf.name} (required for qev)")
        with socket.socket() as port_socket:
            port_socket.bind(("127.0.0.1",0))
            llama_port=port_socket.getsockname()[1]
        llama_url=f"http://127.0.0.1:{llama_port}"
        server_url=self.cfg.get("url","http://127.0.0.1:8000")
        requested_base=server_url.rstrip("/")
        parsed=urlparse(server_url)
        if parsed.hostname not in ("127.0.0.1","localhost"):
            raise ValidationUnavailable("Auto-start supports localhost only")
        with socket.socket() as check_port:
            check_port.settimeout(.25)
            busy=check_port.connect_ex(("127.0.0.1",parsed.port or 8000))==0
        if busy:
            if not self.cfg.get("port_fallback",True):
                raise ValidationUnavailable("The OneJev port is already in use; stop the previous server or choose another local port.")
            # Another service occupies the port: start this server on a free local port and point the client to it.
            with socket.socket() as free_socket:
                free_socket.bind(("127.0.0.1",0))
                free_port=free_socket.getsockname()[1]
            server_url=f"http://127.0.0.1:{free_port}"
            URL_OVERRIDES[requested_base]=server_url
            self._requested_url=requested_base
            parsed=urlparse(server_url)
        device = self._llama_device(root, binary, gguf, proj)
        offload = ["-ngl","99"] if device=="gpu" else ["-ngl","0","--no-mmproj-offload"]
        port = str(parsed.port or 8000)
        fa_args = ["-fa", "on"] if device == "gpu" else []
        slots = resolve_parallel_slots(self.cfg.get("parallel", 1), adapter)
        qev_workers = 2 if (device == "gpu" and slots >= 4) else 1
        llama_slots = slots * qev_workers
        ctx_per_slot = 4096 if qev_workers > 1 else 8192
        qev_ports = [port]
        if qev_workers > 1:
            for _ in range(qev_workers - 1):
                while True:
                    with socket.socket() as s2:
                        s2.bind(("127.0.0.1", 0))
                        p2 = str(s2.getsockname()[1])
                    if p2 not in qev_ports:
                        qev_ports.append(p2)
                        break
        qev_urls = [f"http://127.0.0.1:{p}" for p in qev_ports]
        self.parallel = slots
        self.qev_workers = qev_workers
        commands = [
            [str(binary),"-m",str(gguf),"--mmproj",str(proj),*offload,*fa_args,
             "-c",str(ctx_per_slot*llama_slots),"-np",str(llama_slots),"--host","127.0.0.1","--port",str(llama_port)],
            *([str(python),"-m","qev.cli","serve","--gguf",str(gguf),"--mmproj",str(proj),
               "--llama-url",llama_url,"--tokenizer",str(tokenizer),"--name",name,
               "--max-branch-tokens",str(ctx_per_slot),"--parallel",str(slots),"--host","127.0.0.1","--port",p]
              for p in qev_ports)]
        wait_urls = [llama_url + "/health", *[f"{u}/v1/models" for u in qev_urls]]
        URL_POOLS[requested_base] = qev_urls
        self._pool_key = requested_base
        env=os.environ.copy()
        env["HF_HOME"]=str(root/".cache/huggingface")
        (root/"reports").mkdir(exist_ok=True)
        try:
            for i,command in enumerate(commands):
                log_path = root/"reports"/f"onejev-{i}.log"
                if log_path.exists() and log_path.stat().st_size > 5 * 1024 * 1024:
                    log_path.write_bytes(b"")
                log=log_path.open("ab")
                self.logs.append(log)
                proc=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=log,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
                self.processes.append(proc)
                self._wait(proc, wait_urls[i])
        except BaseException:
            self._close_now()
            raise

    def _llama_device(self, root, binary, gguf, proj):
        """Return 'gpu' or 'cpu' for llama.cpp. With CUDA builds always use GPU; with Vulkan (AMD/Intel)
        benchmark once (since on some laptops integrated GPUs lose to CPU) and cache in .cache/onejev-device.json."""
        import json
        import platform
        flavor_file = Path(binary).parent/"flavor.txt"
        flavor = flavor_file.read_text(encoding="utf-8").strip() if flavor_file.exists() else "cuda"
        setting = str(self.cfg.get("device", "auto") or "auto").lower()
        if flavor.startswith("cuda"):
            return "gpu"
        if flavor == "cpu":
            return "cpu"
        if setting in ("gpu", "cpu"):
            return setting
        cache = root/".cache"/"onejev-device.json"
        key = f"{flavor}|{gguf.name}|{platform.node()}|{os.cpu_count()}"
        try:
            known = json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            known = {}
        if key in known:
            return known[key]["device"]
        timings = {d: self._bench(binary, gguf, proj, d) for d in ("gpu", "cpu")}
        choice = min(timings, key=timings.get)
        known[key] = {"device": choice, "seconds": timings}
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(known, indent=1), encoding="utf-8")
        return choice

    def _bench(self, binary, gguf, proj, device):
        """Time one image query (matching validation calls) on gpu or cpu; inf if it fails."""
        import base64
        import json
        import cv2
        import numpy as np
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        offload = ["-ngl", "99"] if device == "gpu" else ["-ngl", "0", "--no-mmproj-offload"]
        proc = subprocess.Popen([str(binary), "-m", str(gguf), "--mmproj", str(proj), *offload, "-c", "4096",
                                 "--host", "127.0.0.1", "--port", str(port)],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            self._wait(proc, f"http://127.0.0.1:{port}/health")
            image = np.full((96, 640, 3), 30, np.uint8)
            cv2.putText(image, "QIRO OCR 2026", (40, 66), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
            png = base64.b64encode(cv2.imencode(".png", image)[1]).decode()
            body = json.dumps({"max_tokens": 1, "temperature": 0, "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}},
                {"type": "text", "text": "Is there legible text in this image? Answer yes or no."}]}]}).encode()
            best = float("inf")
            for attempt in range(3):          # warm up on first attempt
                started = time.perf_counter()
                request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                                 headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=120) as response:
                    response.read()
                if attempt:
                    best = min(best, time.perf_counter() - started)
            return best
        except Exception:
            return float("inf")
        finally:
            proc.kill()
            try:
                proc.wait(timeout=10)
            except Exception:
                pass

    def _wait(self,process,url):
        until=time.monotonic()+180
        while time.monotonic()<until:
            if self.is_cancelled and self.is_cancelled():
                from qiroocr.extraction.pipeline import ExtractionCancelled
                raise ExtractionCancelled()
            if process.poll() is not None:
                raise ValidationUnavailable("OneJev server exited; see reports/onejev-*.log")
            try:
                with urllib.request.urlopen(url,timeout=2) as response:
                    if response.status==200: return
            except Exception:
                time.sleep(.25)
        raise ValidationUnavailable("OneJev server did not start within 180 seconds")

    def close(self):
        """Release the server after idle time (not immediately: another phase may reuse it)."""
        with _LOCK:
            return self._close_locked()

    def _close_locked(self):
        import threading
        if not getattr(self, "_shared", False):
            return self._close_now()
        if getattr(self, "_counted", False):
            self._counted = False
            _SHARED["users"] = max(0, _SHARED.get("users", 0) - 1)
            if _SHARED["users"] > 0:
                return        # another episode is using it; the last one will close it
        if _SHARED["timer"]:
            _SHARED["timer"].cancel()
        if self.linger_s <= 0:
            return _shutdown_shared()
        timer = threading.Timer(self.linger_s, _shutdown_shared)
        timer.daemon = True
        _SHARED["timer"] = timer
        timer.start()

    def _close_now(self):
        for process in reversed(self.processes):
            if process.poll() is None:
                process.terminate()
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        for log in self.logs: log.close()
        self.processes.clear()
        self.logs.clear()
        requested=getattr(self,"_requested_url",None)
        if requested: URL_OVERRIDES.pop(requested,None)
        pool_key=getattr(self,"_pool_key",None)
        if pool_key:
            URL_POOLS.pop(pool_key,None)
            self._pool_key=None
