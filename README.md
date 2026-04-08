# Haryanvi Translator (Streamlit + Python)

This app converts Hindi or English transcript text into Haryanvi using Gemini, then generates speech using Gemini TTS.

## Setup

1. Optional: create a `.env` file and add API/model defaults.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

## Features

- Input language toggle: Hindi or English
- Live word count
- Haryanvi translation output
- Gemini TTS voice generation and WAV download
- Google API key input field in the app (used for both translation and TTS)

## Environment Variables

- `GEMINI_API_KEY` optional
- `GOOGLE_API_KEY` optional
- `GEMINI_MODEL` optional, default `gemini-2.5-flash`
- `GEMINI_TTS_MODEL` optional, default `gemini-2.5-flash-preview-tts`
- `GEMINI_API_VERSION` optional, default `v1`

API key precedence:
1. Key entered in the app UI
2. `GEMINI_API_KEY`
3. `GOOGLE_API_KEY`

The app tries the configured API version first and falls back to `v1beta` if it gets a 404 model error.

## Notes

- TTS implementation follows Gemini speech-generation documentation: response modality `AUDIO`, `speech_config`, and prebuilt voices.
- Gemini TTS returns PCM audio data, which the app wraps into a WAV file for playback and download.
