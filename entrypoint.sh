#!/usr/bin/env bash
set -euo pipefail

llama serve -hf Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M --port 8080 &
LLAMA_PID=$!

LD_LIBRARY_PATH=/app/sdcpp-bin /app/sdcpp-bin/sd-server \
    --listen-port 1234 -m /app/models/sd/stable-diffusion-v2-1-turbo-Q8_0.gguf \
    --steps 1 --cfg-scale 1 --sampling-method euler &
SD_PID=$!

cleanup() { kill "$LLAMA_PID" "$SD_PID" 2>/dev/null || true; }
trap cleanup EXIT INT TERM

for port in 8080 1234; do
  until (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; do sleep 1; done
  exec 3>&- 3<&-
done

exec /app/.venv/bin/streamlit run /app/app.py \
    --server.address=0.0.0.0 --server.port=8501
