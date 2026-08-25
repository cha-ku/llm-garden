#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DIR="$ROOT/sdcpp-bin"
MODEL="$ROOT/models/sd/stable-diffusion-v2-1-turbo-Q8_0.gguf"
export LD_LIBRARY_PATH="$DIR"
exec "$DIR/sd-server" --listen-port 1234 -m "$MODEL" \
  --steps 1 --cfg-scale 1 --sampling-method euler
