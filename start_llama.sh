#!/usr/bin/env bash
set -euo pipefail
exec /home/chaku/.local/bin/llama serve -hf Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --port 8080
