# Pronunciation Demo Suite — All-in-One

A single web app with three pages, served by one local backend:

1. **Why We Build** — the visual argument (Whisper fails, our engine scores sounds, the investment case)
2. **The Experience** — the child practice-loop product mockup
3. **Live Demo** — speak a prompted sentence and get real Whisper + sound-score results

Navigate between them using the tabs at the top. Everything runs on your machine.

## Files
- `server.py`   — FastAPI backend (loads models, runs Whisper + AF-GOP, serves the app)
- `index.html`  — the unified three-page app
- `demo_beach.wav` — (add this) the audio clip for the "Why We Build" play button

## Setup (one time)

```bash
pip install fastapi uvicorn python-multipart soundfile librosa openai-whisper transformers torch
brew install ffmpeg
```

## Run

```bash
cd unified
python server.py
```

Wait for `[ready] open http://localhost:8000`, then open **http://localhost:8000**.

The first launch loads the models (~30s). The **Why We Build** and **The Experience**
pages work instantly (static). The **Live Demo** page needs the backend (already running).

## Add the audio clip
The "Why We Build" page has a play button expecting `demo_beach.wav`. From your notebook:

```python
import soundfile as sf
sf.write("demo_beach.wav", s93['audio']['array'], s93['audio']['sampling_rate'])
```

Put that file in this folder. (Everything else works without it — only the one play
button is affected.)

## Presenting flow (suggested)
1. Open on **Why We Build** — walk through the argument (plain terms → Whisper fails → we score sounds → cost).
2. Switch to **The Experience** — "here's what the child actually sees."
3. Switch to **Live Demo** — "let me show you it working" — have someone speak into it.

## Notes
- First live analysis is slowest (model warmup) — do a throwaway recording before presenting.
- Expect some amber "uncertain" false alarms on the live page — that's the untrained model,
  and it's on-message: it's exactly what training fixes.
- Live prompts use a built-in word dictionary (`PRON_DICT` in server.py). Add words +
  ARPABET phones there to support new sentences.
