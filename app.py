import base64
import io
import json

import requests
import streamlit as st
from PIL import Image

LLAMA_PORT = "8080"
LLAMA_URL = f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions"
SD_PORT = "1234"
SD_URL = f"http://127.0.0.1:{SD_PORT}/v1/images/generations"


def get_flowers(place: str) -> list[dict]:
    resp = requests.post(
        LLAMA_URL,
        json={
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"List 3 to 5 flowers native to {place}. Reply with ONLY a JSON "
                        "array, no markdown fences, no other text, like: "
                        '[{"name": "Rose", "description": "a fragrant flower"}]'
                    ),
                }
            ],
            "temperature": 0.3,
        },
        timeout=60,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()
    content = content.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    flowers = json.loads(content)
    if not flowers:
        raise ValueError("LLM returned an empty flower list")
    return flowers


def get_terrain_weather(place: str) -> str:
    resp = requests.post(
        LLAMA_URL,
        json={
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Describe the terrain and typical weather of {place} in one short "
                        "phrase suitable for an image generation prompt, e.g. 'rolling green "
                        "hills under a misty overcast sky'. Reply with ONLY the phrase, no "
                        "explanation."
                    ),
                }
            ],
            "temperature": 0.3,
        },
        timeout=60,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()
    content = content.strip("\"'").strip()
    if not content:
        raise ValueError("LLM returned an empty terrain/weather description")
    return content


def generate_image(place: str, flowers: list[dict], terrain_weather: str) -> Image.Image:
    names = ", ".join(f["name"] for f in flowers)
    prompt = (
        f"a garden in {place}, {terrain_weather}, planted with "
        f"{names}, landscape photograph, natural lighting"
    )
    resp = requests.post(
        SD_URL,
        json={"prompt": prompt, "n": 1, "size": "512x512"},
        timeout=300,
    )
    resp.raise_for_status()
    b64 = resp.json()["data"][0]["b64_json"]
    return Image.open(io.BytesIO(base64.b64decode(b64)))


st.title("Garden Generator")
st.caption("Enter a place, get a garden of flowers native to that region.")

place = st.text_input("Enter a location", placeholder="London, UK")

if st.button("Generate") and place:
    try:
        with st.spinner("Looking up native flowers..."):
            flowers = get_flowers(place)
        flower_list = "\n".join(f"- **{f['name']}**: {f['description']}" for f in flowers)
        st.write(f"**Flowers:**\n\n{flower_list}")
    except (requests.RequestException, ValueError, KeyError) as e:
        st.error(f"Couldn't look up flowers (is llama server running on :8080?): {e}")
        st.stop()

    try:
        with st.spinner("Working out terrain and weather..."):
            terrain_weather = get_terrain_weather(place)
        st.write(f"**Terrain & weather:** {terrain_weather}")
    except (requests.RequestException, ValueError, KeyError) as e:
        st.error(f"Couldn't look up terrain/weather (is llama server running on :8080?): {e}")
        st.stop()

    try:
        with st.spinner("Generating garden image..."):
            image = generate_image(place, flowers, terrain_weather)
        st.image(image, caption=f"Garden in {place}")
    except (requests.RequestException, KeyError, IndexError) as e:
        st.error(f"Couldn't generate image (is sd-server running on :1234?): {e}")
