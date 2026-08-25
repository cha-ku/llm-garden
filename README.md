# Garden Generator

A tiny Streamlit app that, given a place, asks a local LLM for flowers native
to that region plus its terrain and weather, renders a garden scene with a
local Stable Diffusion server, and then lets you refine it turn by turn in a
chat-style conversation.

Everything runs locally: a `llama` server for the LLM and a
`stable-diffusion.cpp` server for image generation, both served over HTTP
APIs that `app.py` calls directly (OpenAI-compatible for the LLM, WebUI
(`sdapi`)-compatible for image generation).

## Demo

<video src="demo.webm" controls width="600"></video>

(If your viewer doesn't render inline video, see [`demo.webm`](demo.webm) directly.)

## How it works

1. `app.py` (Streamlit chat UI) takes a location from the user.
2. It asks the LLM server (`llama serve`, port `8080`) for 3-5 flowers
   native to that place, and separately for a short terrain/weather
   description, via `/v1/chat/completions`.
3. It asks the Stable Diffusion server (`sd-server`, port `1234`) to render
   a garden at that place, planted with those flowers under that terrain
   and weather, via `/sdapi/v1/txt2img`.
4. The resulting image is displayed in the browser. From here, describe a
   change (e.g. "add a pond") and choose how to apply it:
   - **Refine** re-renders the same image via `/sdapi/v1/img2img`, reusing
     the previous image and random seed with `denoising_strength=0.5` so the
     composition stays largely intact.
   - **New take** re-renders from scratch via `/sdapi/v1/txt2img` with a
     fresh random seed, for a different interpretation of the same request.

   Either way, the LLM first folds your instruction into the running image
   prompt (it sees the full conversation so far), and that updated prompt is
   what actually drives the next render.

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
docker build -t llm-garden .
docker run --rm -p 8501:8501 --device /dev/dri:/dev/dri \
    -v "$(pwd)/models:/app/models" \
    -v "$(pwd)/sdcpp-bin:/app/sdcpp-bin" \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    llm-garden
```

`--device /dev/dri` passes the GPU through for Vulkan; drop it to fall
back to (much slower) CPU rendering. Open http://localhost:8501.

## Notes

- The image model is [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo)
  (GGUF build from `gpustack/stable-diffusion-v2-1-turbo-GGUF`), a distilled
  SD 2.1 that needs only 1 sampling step instead of SD1.5's usual 20 — see
  `start_sd.sh`'s `--steps 1 --cfg-scale 1`. Use `--cfg-scale 1`, not `0`:
  in stable-diffusion.cpp, `1` is what disables extra guidance while still
  using the prompt (`pred_cond`); `0` discards the prompt entirely
  (`pred_uncond`).
- Its license (Stability AI Community License) is non-commercial/research
  use only — fine for local/personal use, not for anything sold or hosted
  commercially.
- `sd-server` runs on Vulkan (tested on an AMD Radeon RX 6600 XT). Measured
  end-to-end: ~35s per 512x512 image at steady state (1s condition + ~4s
  sampling + ~30s VAE decode — decode no longer amortizes over many steps,
  so it now dominates), versus 3-4 minutes on the previous SD1.5/20-step
  setup. The *first* request after `sd-server` starts is much slower
  (several minutes) while Vulkan compiles and caches its shader pipelines;
  that cost doesn't recur on later requests. RDNA2 has no matrix cores, so
  this is compute-bound, not a bug.
