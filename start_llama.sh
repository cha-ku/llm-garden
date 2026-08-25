#!/usr/bin/env bash
set -euo pipefail
LLAMA="$(command -v llama || true)"
LLAMA="${LLAMA:-$HOME/.local/bin/llama}"
exec "$LLAMA" serve -hf Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --port 8080
