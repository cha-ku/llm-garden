import base64
import io

import requests
import streamlit as st
from PIL import Image

LLAMA_PORT = "8080"
LLAMA_URL = f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions"
SD_PORT = "1234"
SD_URL = f"http://127.0.0.1:{SD_PORT}/v1/images/generations"


def get_flowers(place: str) -> str:
    resp = requests.post(
        LLAMA_URL,
        json={
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"List 3 to 5 flowers native to {place}. "
                        "Reply with ONLY the flower names, comma separated, no explanation."
                    ),
                }
            ],
            "temperature": 0.3,
        },
        timeout=60,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()
    if not content:
        raise ValueError("LLM returned an empty flower list")
    return content


def generate_image(flowers: str) -> Image.Image:
    prompt = f"a bouquet of {flowers}, botanical illustration, soft natural lighting"
    resp = requests.post(
        SD_URL,
        json={"prompt": prompt, "n": 1, "size": "512x512"},
        timeout=300,
    )
    resp.raise_for_status()
    b64 = resp.json()["data"][0]["b64_json"]
    return Image.open(io.BytesIO(base64.b64decode(b64)))


st.title("Bouquet Generator")
st.caption("Enter a place, get a bouquet of flowers native to that region.")

place = st.text_input("Enter a location", placeholder="London, UK")

if st.button("Generate") and place:
    try:
        with st.spinner("Looking up native flowers..."):
            flowers = get_flowers(place)
        st.write(f"**Flowers:** {flowers}")
    except (requests.RequestException, ValueError, KeyError) as e:
        st.error(f"Couldn't look up flowers (is llama server running on :8080?): {e}")
        st.stop()

    try:
        with st.spinner("Generating bouquet image..."):
            image = generate_image(flowers)
        st.image(image, caption=f"Bouquet from {place}")
    except (requests.RequestException, KeyError, IndexError) as e:
        st.error(f"Couldn't generate image (is sd-server running on :1234?): {e}")
