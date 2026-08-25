FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip \
        curl ca-certificates \
        libvulkan1 mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# --- llama.cpp (LLM server) ---
RUN curl -LsSf https://llama.app/install.sh | sh \
    && ln -s /root/.local/bin/llama /usr/local/bin/llama

# --- Python deps ---
COPY requirements.txt .
RUN python3 -m venv /app/.venv \
    && /app/.venv/bin/pip install -r requirements.txt

# --- app code ---
COPY app.py entrypoint.sh ./
RUN chmod +x entrypoint.sh

# models/ and sdcpp-bin/ are bind-mounted at runtime, not baked in here —
# see README.md for the docker run command and ./download_models.sh.
EXPOSE 8501
ENTRYPOINT ["./entrypoint.sh"]
