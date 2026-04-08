import io
import os
import re
import wave
from base64 import b64decode

import requests
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()


def get_effective_api_key(user_input_key: str = "") -> str:
    entered_key = user_input_key.strip()
    if entered_key:
        return entered_key

    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    return gemini_key or google_key

st.set_page_config(page_title="Haryanvi Translator", layout="centered")

VOICE_OPTIONS = [
    "Zephyr",
    "Puck",
    "Charon",
    "Kore",
    "Fenrir",
    "Leda",
    "Orus",
    "Aoede",
    "Callirrhoe",
    "Autonoe",
    "Enceladus",
    "Iapetus",
    "Umbriel",
    "Algieba",
    "Despina",
    "Erinome",
    "Algenib",
    "Rasalgethi",
    "Laomedeia",
    "Achernar",
    "Alnilam",
    "Schedar",
    "Gacrux",
    "Pulcherrima",
    "Achird",
    "Zubenelgenubi",
    "Vindemiatrix",
    "Sadachbia",
    "Sadaltager",
    "Sulafat",
]


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


def build_translation_prompt(text: str, input_lang: str) -> str:
    source = "English" if input_lang == "en" else "Hindi"
    return (
        f"Translate the following transcript from {source} into natural Haryanvi. "
        "Keep the tone conversational and regionally authentic. "
        "Return only translated Haryanvi text without explanation or quotes.\n\n"
        f"{text.strip()}"
    )


def build_tts_prompt(text: str, style_notes: str) -> str:
    if style_notes.strip():
        return f"{style_notes.strip()}\n\n{text.strip()}"
    return text.strip()


def translate_with_gemini(
    text: str,
    input_lang: str,
    api_key: str,
    model_name: str,
    api_version: str,
):
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": build_translation_prompt(text, input_lang)}],
            }
        ]
    }

    preferred_version = api_version.strip() or "v1"
    versions = [preferred_version, "v1beta"]
    seen = set()
    last_error = "Unknown upstream error."

    for version in versions:
        if version in seen:
            continue
        seen.add(version)

        url = (
            f"https://generativelanguage.googleapis.com/{version}/models/"
            f"{model_name}:generateContent?key={api_key}"
        )

        try:
            response = requests.post(url, json=payload, timeout=45)
        except requests.RequestException as exc:
            last_error = f"Network error: {exc}"
            continue

        if response.ok:
            data = response.json()
            translated = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            if translated:
                return translated, None
            last_error = "Model returned an empty response."
            continue

        try:
            details = response.json()
        except ValueError:
            details = {"raw": response.text}

        last_error = f"Upstream error ({version}): {details}"
        if response.status_code != 404:
            break

    return None, last_error


def pcm_to_wav_bytes(pcm_data: bytes, sample_rate: int = 24000) -> bytes:
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_data)
    wav_buffer.seek(0)
    return wav_buffer.read()


def extract_pcm_from_tts_response(response) -> bytes | None:
    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        if not parts:
            continue

        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data is None:
                continue
            data = getattr(inline_data, "data", None)
            if not data:
                continue

            if isinstance(data, str):
                return b64decode(data)
            return bytes(data)

    return None


def summarize_tts_response(response) -> str:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return "No candidates returned."

    details = []
    for index, candidate in enumerate(candidates):
        finish_reason = getattr(candidate, "finish_reason", "UNKNOWN")
        has_content = getattr(candidate, "content", None) is not None
        details.append(
            f"candidate {index}: finish_reason={finish_reason}, has_content={has_content}"
        )
    return "; ".join(details)


def generate_tts_wav_with_gemini(
    text: str,
    api_key: str,
    tts_model: str,
    voice_name: str,
    style_notes: str,
):
    client = genai.Client(api_key=api_key)
    model_candidates = [tts_model.strip(), "gemini-2.5-flash-preview-tts"]
    tried_models = set()
    failures = []

    for model_name in model_candidates:
        if not model_name or model_name in tried_models:
            continue
        tried_models.add(model_name)

        try:
            response = client.models.generate_content(
                model=model_name,
                contents=build_tts_prompt(text, style_notes),
                config=types.GenerateContentConfig(
                    response_modalities=["AUDIO"],
                    speech_config=types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(
                                voice_name=voice_name,
                            )
                        )
                    ),
                ),
            )
        except Exception as exc:
            failures.append(f"{model_name}: API error: {exc}")
            continue

        pcm_data = extract_pcm_from_tts_response(response)
        if pcm_data:
            return pcm_to_wav_bytes(pcm_data), model_name

        failures.append(f"{model_name}: {summarize_tts_response(response)}")

    raise RuntimeError(
        "TTS model did not return audio. "
        + " | ".join(failures)
    )


st.title("Haryanvi Translator")
st.write("Convert Hindi or English transcripts into Haryanvi text and Gemini TTS voice.")

if "user_api_key" not in st.session_state:
    st.session_state.user_api_key = ""

text_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
tts_model = (
    os.getenv("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts").strip()
    or "gemini-2.5-flash-preview-tts"
)
api_version = os.getenv("GEMINI_API_VERSION", "v1").strip() or "v1"

with st.expander("API and Model Settings", expanded=False):
    user_api_key = st.text_input(
        "Google API key",
        value=st.session_state.user_api_key,
        type="password",
        placeholder="Paste your Google API key",
        help=(
            "Used for both translation and TTS. If empty, the app falls back to "
            "GEMINI_API_KEY or GOOGLE_API_KEY from environment variables."
        ),
    )
    st.session_state.user_api_key = user_api_key

    text_model = st.text_input("Gemini text model", value=text_model)
    tts_model = st.text_input("Gemini TTS model", value=tts_model)
    api_version = st.selectbox(
        "Text API version",
        options=["v1", "v1beta"],
        index=0 if api_version == "v1" else 1,
    )

api_key = get_effective_api_key(st.session_state.user_api_key)
if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key
    os.environ.pop("GEMINI_API_KEY", None)

missing_api_key_message = (
    "Missing Google API key. Enter it in API and Model Settings or set "
    "GEMINI_API_KEY/GOOGLE_API_KEY in .env"
)

if st.session_state.user_api_key.strip():
    st.caption("Using Google API key from the input field.")
elif api_key:
    st.caption("Using Google API key from environment variables.")

if "translated_text" not in st.session_state:
    st.session_state.translated_text = ""
if "tts_audio_bytes" not in st.session_state:
    st.session_state.tts_audio_bytes = None
if "tts_voice_name" not in st.session_state:
    st.session_state.tts_voice_name = "Kore"
if "tts_style_notes" not in st.session_state:
    st.session_state.tts_style_notes = "Say this in a warm, natural Haryanvi style."

voice_index = 0
if st.session_state.tts_voice_name in VOICE_OPTIONS:
    voice_index = VOICE_OPTIONS.index(st.session_state.tts_voice_name)

col1, col2 = st.columns(2)
with col1:
    input_lang = st.radio(
        "Input language",
        options=["hi", "en"],
        format_func=lambda x: "Hindi" if x == "hi" else "English",
        horizontal=True,
    )
with col2:
    voice_name = st.selectbox("Voice", options=VOICE_OPTIONS, index=voice_index)

style_notes = st.text_input(
    "Speech style prompt",
    value=st.session_state.tts_style_notes,
    placeholder="Example: Say this in a friendly, clear, conversational Haryanvi tone.",
)

st.session_state.tts_voice_name = voice_name
st.session_state.tts_style_notes = style_notes

input_text = st.text_area(
    "Transcript",
    height=220,
    placeholder="Paste your Hindi or English transcript here...",
)
st.caption(f"Words: {word_count(input_text)}")

if st.button("Translate to Haryanvi", type="primary"):
    if not api_key:
        st.error(missing_api_key_message)
    elif not input_text.strip():
        st.warning("Please enter a transcript.")
    else:
        with st.spinner("Translating..."):
            translated, error = translate_with_gemini(
                text=input_text,
                input_lang=input_lang,
                api_key=api_key,
                model_name=text_model,
                api_version=api_version,
            )
        if error:
            st.error(error)
        else:
            st.session_state.translated_text = translated
            st.session_state.tts_audio_bytes = None
            st.success("Translation ready.")

st.text_area(
    "Haryanvi Output",
    value=st.session_state.translated_text,
    height=220,
    disabled=True,
)

if st.session_state.translated_text:
    action_col1, action_col2 = st.columns(2)

    with action_col1:
        st.download_button(
            "Download Text",
            data=st.session_state.translated_text,
            file_name="haryanvi_translation.txt",
            mime="text/plain",
        )

    with action_col2:
        if st.button("Generate Voice (Gemini TTS)"):
            if not api_key:
                st.error(missing_api_key_message)
            else:
                try:
                    with st.spinner("Generating audio..."):
                        (
                            st.session_state.tts_audio_bytes,
                            used_tts_model,
                        ) = generate_tts_wav_with_gemini(
                            text=st.session_state.translated_text,
                            api_key=api_key,
                            tts_model=tts_model,
                            voice_name=voice_name,
                            style_notes=style_notes,
                        )
                    st.success(f"Voice generated using {used_tts_model}.")
                except Exception as exc:
                    st.error(f"TTS error: {exc}")

if st.session_state.tts_audio_bytes:
    st.audio(st.session_state.tts_audio_bytes, format="audio/wav")
    st.download_button(
        "Download WAV",
        data=st.session_state.tts_audio_bytes,
        file_name="haryanvi_voice.wav",
        mime="audio/wav",
    )

st.caption(f"Text model: {text_model} | TTS model: {tts_model}")
