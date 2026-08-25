# Garden Generator

A tiny Streamlit app that, given a place, asks a local LLM for flowers native
to that region plus its terrain and weather, then renders a garden scene with
a local Stable Diffusion server.

Everything runs locally: a `llama` server for the LLM and a
`stable-diffusion.cpp` server for image generation, both served over
OpenAI-compatible HTTP APIs that `app.py` calls directly.

## How it works

1. `app.py` (Streamlit UI) takes a location from the user.
2. It asks the LLM server (`llama serve`, port `8080`) for 3-5 flowers
   native to that place, and separately for a short terrain/weather
   description, via `/v1/chat/completions`.
3. It asks the Stable Diffusion server (`sd-server`, port `1234`) to render
   a garden at that place, planted with those flowers under that terrain
   and weather, via `/v1/images/generations`.
4. The resulting image is displayed in the browser.

## Prerequisites

- Python virtualenv at `.venv/` with dependencies from `requirements.txt`
- [`llama`](https://github.com/ggml-org/llama.cpp) CLI available at
  `~/.local/bin/llama` (used to serve the LLM)
- A GPU/driver setup supported by `stable-diffusion.cpp`'s Vulkan backend
  (no ROCm/CUDA required — see Notes below)

## Setup

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt

# Fetches sdcpp-bin/ and the SD model into models/sd/ (safe to re-run,
# skips anything already present)
./download_models.sh
```

The LLM (`Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M`) doesn't need a separate
download step — `llama serve -hf ...` fetches it to
`~/.cache/huggingface/hub` automatically on first run.

This setup step is required for both ways of running the app below —
Docker reuses `models/` and `sdcpp-bin/` from the host rather than
re-downloading them.

## Running (without Docker)

Start each piece in its own terminal:

```bash
# 1. LLM server (Qwen2.5-7B-Instruct, port 8080)
./start_llama.sh

# 2. Image server (stable-diffusion.cpp, Vulkan, port 1234)
./start_sd.sh

# 3. The app
.venv/bin/streamlit run app.py
```

Then open the Streamlit URL it prints, enter a location, and hit Generate.

## Running (with Docker)

One image runs all three processes (LLM server, image server, Streamlit
UI) via `entrypoint.sh`. `models/`, `sdcpp-bin/`, and the Hugging Face
cache are bind-mounted from the host — run `./download_models.sh` there
first — so the image itself stays small and doesn't need rebuilding when
models change.

```bash
docker build -t bouquet .
docker run --rm -p 8501:8501 --device /dev/dri:/dev/dri \
    -v "$(pwd)/models:/app/models" \
    -v "$(pwd)/sdcpp-bin:/app/sdcpp-bin" \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    bouquet
```

`--device /dev/dri` passes the GPU through for Vulkan; drop it to fall
back to (much slower) CPU rendering. Open http://localhost:8501.

## Notes

- `sd-server` runs on Vulkan (tested on an AMD Radeon RX 6600 XT), roughly
  10s/iteration and 3-4 minutes per 512x512 image at the default 20 steps.
  RDNA2 has no matrix cores, so this is compute-bound, not a bug.
