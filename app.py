"""Streamlit chat UI for generating and iteratively refining a garden scene.

Asks a local llama server for flowers and terrain/weather native to a
place, then renders and refines the resulting image via a local
stable-diffusion.cpp server.
"""

import base64
import io
import json
import random

import requests
import streamlit as st
from PIL import Image

LLAMA_PORT = "8080"
LLAMA_URL = f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions"
SD_PORT = "1234"
SD_TXT2IMG_URL = f"http://127.0.0.1:{SD_PORT}/sdapi/v1/txt2img"
SD_IMG2IMG_URL = f"http://127.0.0.1:{SD_PORT}/sdapi/v1/img2img"

IMAGE_SIZE = 512
SD_STEPS = 1
SD_CFG_SCALE = 1
SD_SAMPLER = "euler"
REFINE_DENOISING_STRENGTH = 0.5

PROMPT_EDITOR_SYSTEM = (
    "You maintain a single image-generation prompt describing a garden scene. "
    "You will be given the current prompt and a user's requested change. Rewrite "
    "the ENTIRE prompt from scratch to reflect the change: keep details that "
    "still apply, and remove or replace any detail the change contradicts (e.g. "
    "a season, weather, or flower being swapped out). Do not simply append the "
    "change to the end of the old prompt. Keep the result under 40 words, as a "
    "single comma-separated description suitable for an image generation "
    "prompt. Reply with ONLY the revised prompt text. No explanation, no "
    "markdown, no quotes."
)


def get_flowers(place: str) -> list[dict]:
    """Ask the LLM for flowers native to a place.

    :param place: Free-text location, e.g. "London, UK".
    :returns: 3-5 dicts of the form {"name": str, "description": str}.
    :raises requests.RequestException: if the request to llama fails.
    :raises ValueError: if the LLM returns an empty flower list.
    """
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
    """Ask the LLM for a short terrain/weather description of a place.

    :param place: Free-text location, e.g. "London, UK".
    :returns: A short phrase suitable for an image generation prompt.
    :raises requests.RequestException: if the request to llama fails.
    :raises ValueError: if the LLM returns an empty description.
    """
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


def build_initial_prompt(place: str, flowers: list[dict], terrain_weather: str) -> str:
    """Build the first image-generation prompt for a garden scene.

    :param place: Free-text location, e.g. "London, UK".
    :param flowers: Flower dicts as returned by :func:`get_flowers`; only "name" is used.
    :param terrain_weather: Terrain/weather phrase as returned by :func:`get_terrain_weather`.
    :returns: A single image-generation prompt string.
    """
    names = ", ".join(f["name"] for f in flowers)
    return (
        f"a garden in {place}, {terrain_weather}, planted with "
        f"{names}, landscape photograph, natural lighting"
    )


def revise_prompt(llm_messages: list[dict], instruction: str) -> str:
    """Ask the LLM to rewrite the running image prompt to reflect a requested change.

    :param llm_messages: Conversation so far (system message plus prior user/assistant
        turns), each a {"role": str, "content": str} dict; not mutated.
    :param instruction: The user's requested change, e.g. "add a pond".
    :returns: The complete revised image-generation prompt.
    :raises requests.RequestException: if the request to llama fails.
    :raises ValueError: if the LLM returns an empty revised prompt.
    """
    messages = llm_messages + [{"role": "user", "content": instruction}]
    resp = requests.post(
        LLAMA_URL,
        json={"messages": messages, "temperature": 0.3},
        timeout=60,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"].strip()
    content = content.strip("\"'").strip()
    if not content:
        raise ValueError("LLM returned an empty revised prompt")
    return content


def txt2img(prompt: str, seed: int) -> str:
    """Render a fresh image from a text prompt via sd-server's txt2img endpoint.

    :param prompt: Image-generation prompt text.
    :param seed: RNG seed to use for generation.
    :returns: The generated image, base64-encoded PNG.
    :raises requests.RequestException: if the request to sd-server fails.
    """
    resp = requests.post(
        SD_TXT2IMG_URL,
        json={
            "prompt": prompt,
            "width": IMAGE_SIZE,
            "height": IMAGE_SIZE,
            "steps": SD_STEPS,
            "cfg_scale": SD_CFG_SCALE,
            "sampler_name": SD_SAMPLER,
            "seed": seed,
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["images"][0]


def img2img(prompt: str, init_image_b64: str, seed: int) -> str:
    """Refine an existing image toward a text prompt via sd-server's img2img endpoint.

    :param prompt: Image-generation prompt text.
    :param init_image_b64: The base64-encoded PNG to refine (e.g. a prior generation).
    :param seed: RNG seed to use for generation; pass the same seed used to produce
        ``init_image_b64`` to keep the composition consistent.
    :returns: The refined image, base64-encoded PNG.
    :raises requests.RequestException: if the request to sd-server fails.
    """
    resp = requests.post(
        SD_IMG2IMG_URL,
        json={
            "prompt": prompt,
            "init_images": [init_image_b64],
            "width": IMAGE_SIZE,
            "height": IMAGE_SIZE,
            "steps": SD_STEPS,
            "cfg_scale": SD_CFG_SCALE,
            "sampler_name": SD_SAMPLER,
            "seed": seed,
            "denoising_strength": REFINE_DENOISING_STRENGTH,
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["images"][0]


def decode_image(b64: str) -> Image.Image:
    """Decode a base64-encoded PNG, as returned by sd-server, into a PIL Image.

    :param b64: Base64-encoded PNG data.
    :returns: The decoded image.
    """
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def new_seed() -> int:
    """Generate a fresh random seed for sd-server's ``seed`` field.

    :returns: A random non-negative integer within sd-server's accepted seed range.
    """
    return random.randint(1, 2**31 - 1)


SD_ERRORS = (requests.RequestException, ValueError, KeyError, IndexError)


def run_generate(place: str) -> None:
    """Run the first turn: look up flowers/terrain for a place and render the garden.

    Looks up native flowers and terrain/weather for ``place``, builds the initial
    image prompt, renders it, and updates ``st.session_state`` (``started``,
    ``last_seed``, ``last_image_b64``, ``llm_messages``, ``turns``) on success.
    Raises on failure without touching session state, so the caller can retry.

    :param place: Free-text location entered by the user, e.g. "London, UK".
    :raises requests.RequestException: if a server request fails.
    :raises ValueError: if the LLM returns empty content.
    :raises KeyError: if a server response is missing an expected field.
    """
    with st.spinner("Looking up native flowers..."):
        flowers = get_flowers(place)
    with st.spinner("Working out terrain and weather..."):
        terrain_weather = get_terrain_weather(place)
    prompt = build_initial_prompt(place, flowers, terrain_weather)
    seed = new_seed()
    with st.spinner("Generating garden image..."):
        image_b64 = txt2img(prompt, seed)

    st.session_state.started = True
    st.session_state.last_seed = seed
    st.session_state.last_image_b64 = image_b64
    st.session_state.llm_messages = [
        {"role": "system", "content": PROMPT_EDITOR_SYSTEM},
        {"role": "assistant", "content": prompt},
    ]
    flower_list = "\n".join(f"- **{f['name']}**: {f['description']}" for f in flowers)
    text = f"**Flowers:**\n\n{flower_list}\n\n**Terrain & weather:** {terrain_weather}"
    st.session_state.turns.append(
        {"role": "assistant", "text": text, "image": decode_image(image_b64)}
    )


def run_edit(instruction: str, mode: str) -> None:
    """Run a follow-up turn: revise the prompt and refine or regenerate the image.

    Revises the running image prompt per ``instruction``, then either refines the
    previous image (mode "refine", via img2img with the same seed) or renders a
    fresh one (any other mode, via txt2img with a new random seed). Updates
    ``st.session_state`` (``last_seed``, ``last_image_b64``, ``llm_messages``,
    ``turns``) only after every network call succeeds, so a failed attempt can
    be retried without corrupting the running history.

    :param instruction: The user's requested change, e.g. "add a pond".
    :param mode: "refine" to keep the current composition, anything else (e.g.
        "new_take") to render a fresh interpretation.
    :raises requests.RequestException: if a server request fails.
    :raises ValueError: if the LLM returns empty content.
    :raises KeyError: if a server response is missing an expected field.
    """
    with st.spinner("Updating the prompt..."):
        new_prompt = revise_prompt(st.session_state.llm_messages, instruction)

    if mode == "refine":
        with st.spinner("Refining image..."):
            image_b64 = img2img(
                new_prompt, st.session_state.last_image_b64, st.session_state.last_seed
            )
        seed_used = st.session_state.last_seed
        label = "Refined"
    else:
        seed_used = new_seed()
        with st.spinner("Generating a new take..."):
            image_b64 = txt2img(new_prompt, seed_used)
        label = "New take"

    # Only mutate state once every network call above has succeeded, so a
    # failed attempt can be retried without corrupting the running history.
    st.session_state.last_seed = seed_used
    st.session_state.last_image_b64 = image_b64
    st.session_state.llm_messages.append({"role": "user", "content": instruction})
    st.session_state.llm_messages.append({"role": "assistant", "content": new_prompt})
    st.session_state.turns.append(
        {
            "role": "assistant",
            "text": f"_{label} — updated prompt:_ {new_prompt}",
            "image": decode_image(image_b64),
        }
    )


st.title("Garden Generator")
st.caption(
    "Enter a place to generate a garden of flowers native to that region, "
    "then describe changes to refine it."
)

if "turns" not in st.session_state:
    st.session_state.turns = []
    st.session_state.started = False
    st.session_state.last_seed = None
    st.session_state.last_image_b64 = None
    st.session_state.llm_messages = []
    st.session_state.pending = None

history_box = st.container(height=800)
for turn in st.session_state.turns:
    with history_box.chat_message(turn["role"]):
        if turn.get("text"):
            st.write(turn["text"])
        if turn.get("image"):
            st.image(turn["image"])

if st.session_state.pending is None:
    placeholder = (
        "Enter a location, e.g. London, UK"
        if not st.session_state.started
        else "Describe a change, e.g. add a pond"
    )
    user_text = st.chat_input(placeholder)
    if user_text:
        st.session_state.turns.append({"role": "user", "text": user_text})
        if not st.session_state.started:
            # No real choice on the first turn (there's no prior image to
            # refine yet), so generate immediately instead of an extra click.
            try:
                run_generate(user_text)
            except SD_ERRORS as e:
                st.session_state.turns.append(
                    {
                        "role": "assistant",
                        "text": (
                            "⚠️ Couldn't generate the garden (are llama and "
                            f"sd-server running?): {e}"
                        ),
                    }
                )
        else:
            st.session_state.pending = user_text
        st.rerun()
else:
    instruction = st.session_state.pending
    col1, col2, col3 = st.columns(3)
    refine = col1.button("Refine (keep composition)")
    new_take = col2.button("New take (start over)")
    cancel = col3.button("Cancel")

    if cancel:
        st.session_state.pending = None
        if st.session_state.turns and st.session_state.turns[-1]["role"] == "user":
            st.session_state.turns.pop()
        st.rerun()
    elif refine or new_take:
        try:
            run_edit(instruction, "refine" if refine else "new_take")
        except SD_ERRORS as e:
            st.error(f"Couldn't update the image (are llama and sd-server running?): {e}")
        else:
            st.session_state.pending = None
            st.rerun()
