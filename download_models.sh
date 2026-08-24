#!/usr/bin/env bash
# Fetches the binaries/weights start_llama.sh and start_sd.sh expect on disk.
# Safe to re-run: each step is skipped if its target already exists.
#
# Not handled here: the LLM (Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M) needs no
# action — `llama serve -hf ...` in start_llama.sh auto-downloads it to
# ~/.cache/huggingface/hub on first run.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SDCPP_RELEASE="https://github.com/leejet/stable-diffusion.cpp/releases/download/master-827-97d2990/sd-master-97d2990-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"
SD_MODEL_REPO="second-state/stable-diffusion-v1-5-GGUF"
SD_MODEL_FILE="stable-diffusion-v1-5-pruned-emaonly-Q8_0.gguf"

if [ -x "$DIR/sdcpp-bin/sd-server" ]; then
  echo "sdcpp-bin/sd-server already present, skipping."
else
  echo "Downloading stable-diffusion.cpp (Vulkan build, $SDCPP_RELEASE)..."
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' EXIT
  curl -fL "$SDCPP_RELEASE" -o "$tmp/sdcpp.zip"
  unzip -q "$tmp/sdcpp.zip" -d "$tmp/extracted"

  src_dir="$(dirname "$(find "$tmp/extracted" -name 'sd-server' -print -quit)")"
  if [ -z "$src_dir" ]; then
    echo "Couldn't find sd-server in the downloaded archive" >&2
    exit 1
  fi

  mkdir -p "$DIR/sdcpp-bin"
  cp -a "$src_dir/." "$DIR/sdcpp-bin/"
  chmod +x "$DIR/sdcpp-bin/sd-server" "$DIR/sdcpp-bin/sd-cli"
  rm -rf "$tmp"
  trap - EXIT
  echo "sdcpp-bin/ ready."
fi

if [ -f "$DIR/models/sd/$SD_MODEL_FILE" ]; then
  echo "models/sd/$SD_MODEL_FILE already present, skipping."
else
  echo "Downloading $SD_MODEL_FILE from $SD_MODEL_REPO..."
  mkdir -p "$DIR/models/sd"
  hf download "$SD_MODEL_REPO" "$SD_MODEL_FILE" --local-dir "$DIR/models/sd"
fi
