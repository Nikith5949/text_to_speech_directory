#!/bin/bash
# Cloud engine: the worker uses only the Python standard library, so this just makes an empty venv.
cd "$(dirname "$0")"
uv venv -p 3.12 .venv
