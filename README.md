# All TTS

A local text-to-speech playground: one clean web UI for several open-source TTS models, each in its own isolated uv environment.

**Models:** Kokoro-82M, TinyTTS, VelvetVoice (presets, voice design, voice cloning), Orpheus 3B (emotes such as `<laugh>` and `<sigh>`).

## Run

Needs [uv](https://docs.astral.sh/uv/) and bash (on Windows, Git Bash).

```bash
./start.sh        # or: uv run app/server.py   → http://127.0.0.1:7860
```

Open **⚙︎ Models** in the UI to install or remove each engine. Clips are saved to `output/<model>/<date>/`.

## Adding a model

Create `engines/<id>/` with `engine.json` (manifest), `worker.py` (reads JSON lines on stdin, writes JSON lines on stdout) and `install.sh`. The server picks it up automatically.

> The pinned versions in `overrides.txt` target an Intel Mac (torch 2.2.2). On other machines you may want newer versions.
