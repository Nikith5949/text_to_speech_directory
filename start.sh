#!/bin/bash
# Start All TTS at http://127.0.0.1:7860
cd "$(dirname "$0")"
( sleep 2 && open "http://127.0.0.1:${PORT:-7860}" ) &
exec uv run app/server.py
