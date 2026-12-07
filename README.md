# All TTS

A local text-to-speech playground: one clean web UI for several open-source TTS models, each in its own isolated uv environment.

**Local models:** Kokoro-82M, TinyTTS, VelvetVoice (presets, voice design, voice cloning), Orpheus 3B (emotes such as `<laugh>` and `<sigh>`), Qwen3-TTS (9 speakers with style instructions, voice design, voice cloning, full sampling controls).

**Cloud APIs:** ElevenLabs and MiniMax Speech. In **⚙︎ Models** click *Set API key* (saved locally in `secrets.json`, git-ignored), or set `ELEVENLABS_API_KEY` / `MINIMAX_API_KEY`. Your account's own voices load automatically.

## Run

Needs [uv](https://docs.astral.sh/uv/) and bash (on Windows, Git Bash).

```bash
./start.sh        # or: uv run app/server.py   → http://127.0.0.1:7860
```

Open **⚙︎ Models** in the UI to install or remove each engine. Clips are saved to `output/<model>/<date>/`.

## GPU

Qwen3-TTS can run on the graphics card. Its installer detects an AMD Radeon (RX 7000 / RX 9000 / AI PRO, Windows, AMD driver 26.2.2+) and installs the ROCm build of PyTorch, or an NVIDIA card and installs the CUDA build. Set `QWEN_GPU=none` before installing to skip it. Pick **Run on: auto / gpu / cpu** per clip; the History list shows which one made each clip.

The ROCm build is very slow on CPU, so a regular CPU PyTorch is kept next to it in `engines/qwen3tts/.torch-cpu` (~0.5 GB) and used when you pick *cpu*. Switching restarts the engine and reloads the model once.

Measured on an RX 9070 XT vs a Ryzen 7 7800X3D: about 12 s per 5 s of speech on the GPU for both 0.6B and 1.7B, against about 25 s (0.6B) and 36 s (1.7B) on the CPU. The ROCm libraries add about 5.5 GB to the engine's environment.

## Adding a model

Create `engines/<id>/` with `engine.json` (manifest), `worker.py` (reads JSON lines on stdin, writes JSON lines on stdout) and `install.sh`. The server picks it up automatically.

Manifest options: a `choices` list makes a dropdown, `"type": "range"` a slider, `"type": "text"` a text box; add `"modes": ["clone"]` to show an option only on some tabs. `"worker_env"` sets environment variables for the worker, and `"cpu_env"` the extra ones used when *Run on* is `cpu` (a `PYTHONPATH` entry is relative to the engine folder). A cloud engine adds `"api_key": {"label", "env", "url"}` (the key arrives in each request as `api_key`) and, with `"dynamic_voices": true`, answers `{"cmd": "voices"}` with its live voice list.

> The pinned versions in `overrides.txt` target an Intel Mac (torch 2.2.2). On other machines you may want newer versions.
