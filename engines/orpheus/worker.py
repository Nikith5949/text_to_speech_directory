"""Orpheus TTS (3B, Q4_K_M GGUF via llama.cpp) + SNAC 24 kHz decoder.

Line-delimited JSON on stdin/stdout, run inside this engine's .venv.
Supports inline emotion tags such as <laugh>, <chuckle>, <sigh>, <gasp>.

Run on (option "device"):
  cpu  -> llama-cpp-python in this process (CPU build).
  gpu  -> the official llama.cpp Vulkan build in llama-vulkan/ (llama-server, AMD / NVIDIA / Intel GPUs),
          driven over HTTP on a private localhost port. Only one of the two is kept in memory.
  auto -> gpu when llama-vulkan/ is installed and finds a graphics card, else cpu.
"""
import atexit, json, os, platform, re, socket, subprocess, sys, time, traceback, urllib.request

PROTO = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

import numpy as np
import soundfile as sf
import torch
from llama_cpp import Llama
from snac import SNAC

HERE = os.path.dirname(os.path.abspath(__file__))
GGUF = os.path.join(HERE, "models", "orpheus-3b-0.1-ft-q4_k_m.gguf")
VK_DIR = os.path.join(HERE, "llama-vulkan")
VK_SERVER = os.path.join(VK_DIR, "llama-server.exe" if os.name == "nt" else "llama-server")
N_CTX = 4096

# llama.cpp's Metal backend misbehaves on Intel-Mac GPUs; stay on CPU there.
INTEL_MAC = platform.system() == "Darwin" and platform.machine() == "x86_64"
VOCAB = Llama(model_path=GGUF, vocab_only=True, verbose=False)  # tokenizer only, a few MB
SNAC_MODEL = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()

START, END_TEXT, START_HUMAN_END, START_AI, START_SPEECH = 128259, 128009, 128260, 128261, 128257
END_SPEECH, AUDIO_BASE = 128258, 128266

_cpu = None   # in-process Llama
_gpu = None   # (Popen, port) of llama-server


# ---------- keep llama-server tied to this worker (Windows: a job object kills it when we die) ----------
def _tie_to_me(proc):
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    job = k32.CreateJobObjectW(None, None)

    class LIMIT(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in ("r", "w", "o", "rb", "wb", "ob")]

    class EXT(ctypes.Structure):
        _fields_ = [("Basic", LIMIT), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    info = EXT()
    info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))  # 9 = ExtendedLimitInformation
    k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc._handle)))
    _tie_to_me.jobs = getattr(_tie_to_me, "jobs", []) + [job]  # handle must stay open while we live


def _gpu_device():
    """The discrete card, not the CPU's built-in graphics (set ORPHEUS_VULKAN_DEVICE to override)."""
    if os.environ.get("ORPHEUS_VULKAN_DEVICE"):
        return os.environ["ORPHEUS_VULKAN_DEVICE"]
    out = subprocess.run([VK_SERVER, "--list-devices"], capture_output=True, text=True, cwd=VK_DIR).stdout
    devs = re.findall(r"^\s*(Vulkan\d+):\s*(.+)$", out, re.M)
    if not devs:
        raise RuntimeError("llama.cpp Vulkan found no graphics card")
    igpu = re.compile(r"Radeon\(TM\) Graphics|Radeon Graphics|Intel\(R\) (UHD|Iris|Graphics)|Microsoft Basic", re.I)
    return next((d for d, name in devs if not igpu.search(name)), devs[0][0])


def stop_gpu():
    global _gpu
    if _gpu:
        _gpu[0].kill()
        _gpu = None


def start_gpu():
    global _gpu
    if _gpu and _gpu[0].poll() is None:
        return _gpu[1]
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = open(os.path.join(HERE, "llama-server.log"), "w")
    proc = subprocess.Popen([VK_SERVER, "-m", GGUF, "--device", _gpu_device(), "-ngl", "99", "-c", str(N_CTX),
                             "-np", "1", "--host", "127.0.0.1", "--port", str(port), "--no-webui"],
                            cwd=VK_DIR, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    _tie_to_me(proc)
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError("GPU server stopped while loading (see engines/orpheus/llama-server.log)")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as r:
                if b"ok" in r.read():
                    break
        except OSError:
            pass
        time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError("GPU server did not start in time")
    _gpu = (proc, port)
    return port


atexit.register(stop_gpu)


def pick_device(choice):
    choice = (choice or "auto").lower()
    has_vk = os.path.exists(VK_SERVER) and not INTEL_MAC
    if choice == "cpu":
        return "cpu"
    if choice == "gpu" and not has_vk:
        raise RuntimeError("GPU build of llama.cpp not installed (engines/orpheus/llama-vulkan). Pick CPU or Auto.")
    return "gpu" if has_vk else "cpu"


# ---------- token generation ----------
def gen_cpu(toks, req, max_new):
    global _cpu
    stop_gpu()
    if _cpu is None:
        _cpu = Llama(model_path=GGUF, n_ctx=N_CTX, n_threads=os.cpu_count() // 2 or 4, n_gpu_layers=0, verbose=False)
    for tok in _cpu.generate(toks, temp=float(req.get("temperature", 0.6)), top_p=float(req.get("top_p", 0.9)),
                             repeat_penalty=float(req.get("repetition_penalty", 1.1)), reset=True):
        yield tok
        max_new -= 1
        if max_new <= 0:
            return


def gen_gpu(toks, req, max_new):
    global _cpu
    _cpu = None  # free the CPU copy (~2.5 GB RAM)
    port = start_gpu()
    body = {"prompt": toks, "n_predict": max_new, "temperature": float(req.get("temperature", 0.6)),
            "top_p": float(req.get("top_p", 0.9)), "top_k": 0, "min_p": 0.0,
            "repeat_penalty": float(req.get("repetition_penalty", 1.1)), "repeat_last_n": 64,
            "stream": True, "return_tokens": True, "cache_prompt": False}
    seed = str(req.get("seed", "")).strip()
    if seed.lstrip("-").isdigit():
        body["seed"] = int(seed)
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps(body).encode(),
                                                      {"Content-Type": "application/json"}), timeout=600)
    try:  # closing the stream early (at end-of-speech) makes llama-server stop generating
        for line in r:
            line = line.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            d = json.loads(line[5:])
            yield from d.get("tokens", [])
            if d.get("stop"):
                return
    finally:
        r.close()


def to_audio(codes):
    """Orpheus emits 7 tokens per frame; redistribute them over SNAC's 3 codebooks."""
    n = len(codes) // 7
    c0, c1, c2 = [], [], []
    for i in range(n):
        f = codes[7 * i: 7 * i + 7]
        c0.append(f[0]); c1 += [f[1], f[4]]; c2 += [f[2], f[3], f[5], f[6]]
    t = [torch.tensor(c, dtype=torch.long).unsqueeze(0) for c in (c0, c1, c2)]
    if any(((x < 0) | (x > 4095)).any() for x in t):
        raise RuntimeError("model produced invalid audio codes, try again or rephrase")
    with torch.inference_mode():
        return SNAC_MODEL.decode(t).squeeze().numpy()


def handle(req):
    t = time.time()
    voice, text = req.get("voice") or "tara", req["text"]
    toks = [START] + VOCAB.tokenize(f"{voice}: {text}".encode(), add_bos=True, special=True) \
        + [END_TEXT, START_HUMAN_END, START_AI, START_SPEECH]
    max_new = int(min(N_CTX - len(toks) - 8, 120 + len(text) * 14))  # ~86 audio tokens per second of speech
    device = pick_device(req.get("device"))
    gen = gen_gpu if device == "gpu" else gen_cpu
    codes = []
    for tok in gen(toks, req, max_new):
        if tok in (END_SPEECH, END_TEXT) or len(codes) >= max_new:
            break
        if tok >= AUDIO_BASE:
            codes.append(tok - AUDIO_BASE - (len(codes) % 7) * 4096)
    if len(codes) < 7:
        raise RuntimeError("no audio generated")
    audio = to_audio(codes)
    sf.write(req["out_path"], audio, 24000)
    return {"ok": True, "path": req["out_path"], "seconds": round(time.time() - t, 2),
            "duration": round(len(audio) / 24000, 2), "device": "vulkan" if device == "gpu" else "cpu"}


PROTO.write(json.dumps({"ready": True}) + "\n")
for line in sys.stdin:
    if not line.strip():
        continue
    try:
        reply = handle(json.loads(line))
    except Exception as e:
        traceback.print_exc()
        reply = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    PROTO.write(json.dumps(reply) + "\n")
stop_gpu()
