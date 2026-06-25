"""
Live Pronunciation Demo — FastAPI backend
==========================================

Run locally:
    pip install fastapi uvicorn python-multipart soundfile librosa cmudict
    python server.py

Then open http://localhost:8000 in your browser.

This reuses the AF-GOP + Whisper pipeline you already validated in the notebook.
"""

import io
import re
import numpy as np
import torch
import soundfile as sf
import librosa

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
import whisper

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
PHONEME_MODEL = "vitouphy/wav2vec2-xls-r-300m-timit-phoneme"

print(f"[init] device = {DEVICE}")
print("[init] loading phoneme model...")
processor = Wav2Vec2Processor.from_pretrained(PHONEME_MODEL)
model = Wav2Vec2ForCTC.from_pretrained(PHONEME_MODEL).to(DEVICE)
model.eval()
vocab = processor.tokenizer.get_vocab()
BLANK_ID = model.config.pad_token_id
print(f"[init] phoneme model loaded. blank id = {BLANK_ID}")

print("[init] loading Whisper (base)...")
whisper_model = whisper.load_model("base")
print("[init] Whisper loaded")

# ARPABET (CMUdict) -> this model's IPA vocab
ARPABET_TO_IPA = {
    'AA': 'ɑ', 'AE': 'æ', 'AH': 'ə', 'AO': 'ɑ', 'AW': 'aʊ', 'AY': 'aɪ',
    'EH': 'ɛ', 'ER': 'ɝ', 'EY': 'eɪ', 'IH': 'ɪ', 'IY': 'i', 'OW': 'oʊ',
    'OY': 'ɔɪ', 'UH': 'ʊ', 'UW': 'u',
    'B': 'b', 'CH': 'ʧ', 'D': 'd', 'DH': 'ð', 'DX': 'ɾ', 'F': 'f',
    'G': 'g', 'HH': 'h', 'JH': 'ʤ', 'K': 'k', 'L': 'l', 'M': 'm',
    'N': 'n', 'NG': 'ŋ', 'P': 'p', 'R': 'ɹ', 'S': 's', 'SH': 'ʃ',
    'T': 't', 'TH': 'θ', 'V': 'v', 'W': 'w', 'Y': 'j', 'Z': 'z', 'ZH': 'ʃ',
}

# IPA -> plain label for display
PLAIN = {
    'θ': 'TH', 'ð': 'TH', 'ŋ': 'NG', 'ʃ': 'SH', 'ʒ': 'ZH', 'ʧ': 'CH', 'ʤ': 'J',
    'ɹ': 'R', 'ɾ': 'D', 'ɑ': 'AH', 'æ': 'A', 'ə': 'UH', 'ɛ': 'EH', 'ɝ': 'ER',
    'ɪ': 'IH', 'ʊ': 'OO', 'aʊ': 'OW', 'aɪ': 'IGH', 'eɪ': 'AY', 'oʊ': 'OH',
    'ɔɪ': 'OY', 'i': 'EE', 'u': 'OO', 'b': 'B', 'd': 'D', 'f': 'F', 'g': 'G',
    'h': 'H', 'k': 'K', 'l': 'L', 'm': 'M', 'n': 'N', 'p': 'P', 's': 'S',
    't': 'T', 'v': 'V', 'w': 'W', 'j': 'Y', 'z': 'Z',
}

# Pronunciation lookup: word -> ARPABET phones.
# Primary source is CMUdict (134k words, no espeak dependency).
# Falls back to a tiny built-in dict if cmudict isn't installed.
_FALLBACK_DICT = {
    "MARY": ["M", "EH", "R", "IY"], "THIS": ["DH", "IH", "S"], "IS": ["IH", "Z"],
    "GARDEN": ["G", "AA", "R", "D", "AH", "N"], "BEACH": ["B", "IY", "CH"],
    "THE": ["DH", "AH"], "CAT": ["K", "AE", "T"], "SAT": ["S", "AE", "T"],
    "ON": ["AA", "N"], "MAT": ["M", "AE", "T"], "SHE": ["SH", "IY"],
    "SELLS": ["S", "EH", "L", "Z"], "SEA": ["S", "IY"], "SHELLS": ["SH", "EH", "L", "Z"],
    "THREE": ["TH", "R", "IY"], "GREEN": ["G", "R", "IY", "N"], "TREES": ["T", "R", "IY", "Z"],
    "RED": ["R", "EH", "D"], "FISH": ["F", "IH", "SH"], "SWIM": ["S", "W", "IH", "M"],
    "FAST": ["F", "AE", "S", "T"],
    "THINK": ["TH", "IH", "NG", "K"], "RICE": ["R", "AY", "S"],
    "VERY": ["V", "EH", "R", "IY"], "SHIP": ["SH", "IH", "P"],
}

try:
    import cmudict as _cmudict_lib
    _CMU = _cmudict_lib.dict()   # {word(lower): [[phones with stress digits], ...]}
    print(f"[init] CMUdict loaded ({len(_CMU)} words)")
    _USE_CMU = True
except Exception as e:
    print(f"[init] cmudict not available ({e}); using small fallback dict")
    _CMU = {}
    _USE_CMU = False


def lookup_phones(word):
    """Return ARPABET phones (stress digits kept; stripped later) for a word, or None."""
    w = word.lower()
    if _USE_CMU and w in _CMU:
        # CMUdict may list several pronunciations; take the first
        return _CMU[w][0]
    # fallback dict uses uppercase keys, no stress digits
    return _FALLBACK_DICT.get(word.upper())


# Demo prompts for the A/B difference-detector.
# Each is a single word with one "target" sound that's easy to break audibly.
PROMPTS = [
    {"word": "THINK", "target": "TH", "tip": 'say "tink" — harden the TH into "t"'},
    {"word": "RICE",  "target": "R",  "tip": 'say "lice" — swap the R for an L'},
    {"word": "VERY",  "target": "V",  "tip": 'say "wery" — swap the V for a W'},
]

# ---------------------------------------------------------------------------
# AF-GOP CORE (verified functions from the notebook)
# ---------------------------------------------------------------------------
def ctc_loss(params, seq, blank=0):
    seqLen = seq.shape[0]; L = 2*seqLen+1; T = params.shape[1]
    alphas = torch.zeros((L, T)).double()
    alpha_bar = torch.zeros(T).double()
    alphas[0, 0] = params[blank, 0]
    alphas[1, 0] = params[seq[0], 0]
    alpha_bar[0] = torch.sum(alphas[:, 0])
    alphas[:, 0] = alphas[:, 0] / alpha_bar[0]
    for t in range(1, T):
        start = max(0, L-1-2*(T-t))
        for s in range(start, L):
            l = int((s-1)/2)
            if s % 2 == 0:
                if s == 0:
                    alphas[s, t] = alphas[s, t-1] * params[blank, t]
                else:
                    alphas[s, t] = (alphas[s, t-1] + alphas[s-1, t-1]) * params[blank, t]
            elif s == 1 or seq[l] == seq[l-1]:
                alphas[s, t] = (alphas[s, t-1] + alphas[s-1, t-1]) * params[seq[l], t]
            else:
                alphas[s, t] = (alphas[s, t-1] + alphas[s-1, t-1] + alphas[s-2, t-1]) * params[seq[l], t]
        alpha_bar[t] = torch.sum(alphas[:, t])
        alphas[:, t] = alphas[:, t] / alpha_bar[t]
    return -torch.log(alpha_bar).sum()


def check_arbitrary(in_alphas, s, t, pos, zero_pos=[]):
    if (s-1)/2 == pos:
        if len(zero_pos) != 0:
            mask = torch.ones_like(in_alphas[s, t])
            for i in zero_pos:
                mask[i] = 0
            return (in_alphas[s, t] * mask).sum()
        else:
            return (in_alphas[s, t]).sum()
    return None


def get_alpha_bar(alphas, t):
    return alphas[:, t, :].sum()


def ctc_loss_denom(params, seq, pos, blank=0):
    seqLen = seq.shape[0]; L = 2*seqLen+1; T = params.shape[1]; P = params.shape[0]
    alphas = torch.zeros((L, T, P)).double()
    alpha_bar = torch.zeros(T).double()
    next_label_idx = None if pos == seqLen-1 else seq[pos+1]
    mask_ins = torch.eye(P).double()
    if next_label_idx:
        mask_ins[next_label_idx, next_label_idx] = 0
    if pos == 0:
        alphas[0, 0, 0] = params[blank, 0]
        alphas[2, 0, 0] = 0
        if len(seq) > 1:
            alphas[3, 0, 0] = params[seq[1], 0]
        alphas[1, 0] = params[0:, 0]
        alphas[1, 0, blank] = 0
        if next_label_idx:
            alphas[1, 0, next_label_idx] = 0
        alpha_bar[0] = get_alpha_bar(alphas, 0)
    else:
        alphas[0, 0, 0] = params[blank, 0]
        alphas[1, 0, 0] = params[seq[0], 0]
        alpha_bar[0] = alphas[0, 0, 0] + alphas[1, 0, 0]
    alphas[:, 0, :] = alphas[:, 0, :] / alpha_bar[0]
    for t in range(1, T):
        lowest_state = L-1-2*(T-t)
        if (lowest_state-1)/2 == pos:
            lowest_state -= 2
        start = max(0, lowest_state)
        for s in range(start, L):
            l = int((s-1)/2)
            if s % 2 == 0:
                if s == 0:
                    alphas[s, t, 0] = alphas[s, t-1, 0] * params[blank, t]
                else:
                    summ = check_arbitrary(alphas, s-1, t-1, pos, [blank])
                    if summ is not None:
                        alphas[s, t, 0] = (alphas[s, t-1, 0] + summ) * params[blank, t]
                    else:
                        alphas[s, t, 0] = (alphas[s, t-1, 0] + alphas[s-1, t-1, 0]) * params[blank, t]
            elif pos != l and pos != l-1:
                if s == 1 or seq[l] == seq[l-1]:
                    alphas[s, t, 0] = (alphas[s, t-1, 0] + alphas[s-1, t-1, 0]) * params[seq[l], t]
                else:
                    alphas[s, t, 0] = (alphas[s, t-1, 0] + alphas[s-1, t-1, 0] + alphas[s-2, t-1, 0]) * params[seq[l], t]
            elif pos == l-1:
                summ = check_arbitrary(alphas, s-2, t-1, pos, [blank, seq[l]])
                if l-2 < 0 or seq[l-2] == seq[l]:
                    skip_token = 0
                else:
                    skip_token = alphas[s-4, t-1, 0] * params[seq[l], t]
                skip_empty = alphas[s-3, t-1, 0] * params[seq[l], t]
                alphas[s, t, 0] = (alphas[s, t-1, 0] + alphas[s-1, t-1, 0] + summ) * params[seq[l], t] + skip_empty + skip_token
            else:
                if s == 1:
                    empty_prob = alphas[s-1, t-1, 0] * params[:, t]
                    empty_prob[blank] = 0
                    if next_label_idx:
                        empty_prob[next_label_idx] = 0
                    alphas[s, t, :] = (alphas[s, t-1, :].view(1, -1) * params[:, t].view(-1, 1) * mask_ins).sum(-1) + empty_prob
                else:
                    skip_prob = alphas[s-2, t-1, 0] * params[:, t]
                    skip_prob[seq[l-1]] = 0
                    skip_prob[blank] = 0
                    empty_prob = alphas[s-1, t-1, 0] * params[:, t]
                    empty_prob[blank] = 0
                    if next_label_idx:
                        empty_prob[next_label_idx] = 0
                        skip_prob[next_label_idx] = 0
                    alphas[s, t, :] = (alphas[s, t-1, :].view(1, -1) * params[:, t].view(-1, 1) * mask_ins).sum(-1) + skip_prob + empty_prob
        alpha_bar[t] = get_alpha_bar(alphas, t)
        alphas[:, t, :] = alphas[:, t, :] / alpha_bar[t]
    occ = alphas[2*pos+1, :, :].sum()
    return (-torch.log(alpha_bar).sum(), occ)


# ---------------------------------------------------------------------------
# PIPELINE
# ---------------------------------------------------------------------------
def normalize_phone(p):
    base = re.sub(r'[0-9]', '', p).upper()
    return ARPABET_TO_IPA.get(base)


def plain_label(sym):
    return PLAIN.get(sym, sym.upper())


def sentence_to_phones(sentence):
    """Return list of (word, ipa_symbol) for words we can look up."""
    out = []
    for raw_word in sentence.split():
        # strip surrounding punctuation
        word = re.sub(r"[^A-Za-z']", "", raw_word)
        if not word:
            continue
        phones = lookup_phones(word)
        if not phones:
            continue
        for arp in phones:
            ipa = normalize_phone(arp)
            if ipa and ipa in vocab:
                out.append((word.upper(), ipa))
    return out


def categorize(gop):
    if gop > -1.5:
        return "correct"
    if gop < -5.0:
        return "error"
    return "uncertain"


def gop_to_score(gop):
    return round(max(0.0, min(10.0, 10.0 + gop)), 1)


def run_pipeline(audio, sr, sentence):
    # resample to 16k mono
    if sr != 16000:
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=16000)
        sr = 16000
    audio = audio.astype(np.float32)

    # --- audio validity gate: reject empty / too-short / silent recordings ---
    duration = len(audio) / 16000.0
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0

    MIN_DURATION = 0.4    # seconds — anything shorter can't be a spoken sentence
    MIN_RMS = 0.003       # average energy floor — below this is effectively silence
    MIN_PEAK = 0.02       # must have at least one audible moment

    if duration < MIN_DURATION:
        return {"error": "too_short",
                "message": f"That recording was only {duration:.1f}s. Tap record, say the sentence, then stop."}
    if rms < MIN_RMS or peak < MIN_PEAK:
        return {"error": "no_speech",
                "message": "We didn't hear any speech. Check your mic and try reading the sentence aloud."}

    # --- Whisper ---
    whisper_text = whisper_model.transcribe(audio, language="en", fp16=False)["text"].strip()

    # If Whisper heard nothing at all, treat as no-speech (corroborates the energy check)
    if len(re.sub(r"[^A-Za-z]", "", whisper_text)) == 0:
        return {"error": "no_speech",
                "message": "We couldn't make out any words. Try reading the sentence aloud, a bit louder."}

    # --- phoneme model forward ---
    input_values = processor(audio, return_tensors="pt", sampling_rate=16000).input_values.to(DEVICE)
    with torch.no_grad():
        logits = model(input_values).logits.squeeze(0)
    params = logits.softmax(dim=-1).double().cpu().transpose(0, 1)

    # guard: need more audio frames than expected phonemes for GOP to be meaningful
    pairs = sentence_to_phones(sentence)
    if not pairs:
        return {"error": "no_known_words", "message": "No recognizable words in the prompt."}
    if params.shape[1] < 2 * len(pairs):
        return {"error": "too_short",
                "message": "That recording was too short for the full sentence. Try again, reading the whole thing."}

    labels = torch.tensor([vocab[ipa] for (_, ipa) in pairs], dtype=torch.int32)

    # numerator once
    ll_self = ctc_loss(params, labels, blank=BLANK_ID)

    # per-phoneme GOP grouped by word
    words_out = []
    cur_word = None
    cur_phones = []
    all_scores = []
    for i, (word, ipa) in enumerate(pairs):
        ll_denom, occ = ctc_loss_denom(params, labels, i, blank=BLANK_ID)
        gop = float((-ll_self + ll_denom).item())
        cat = categorize(gop)
        sc = gop_to_score(gop)
        all_scores.append(sc)
        entry = {"symbol": plain_label(ipa), "score": sc, "category": cat, "gop": round(gop, 3)}
        if word != cur_word:
            if cur_word is not None:
                words_out.append({"word": cur_word, "phonemes": cur_phones})
            cur_word = word
            cur_phones = [entry]
        else:
            cur_phones.append(entry)
    if cur_word is not None:
        words_out.append({"word": cur_word, "phonemes": cur_phones})

    overall = round(sum(all_scores)/len(all_scores), 1) if all_scores else 0

    # phoneme transcription (what our model heard)
    pred_ids = torch.argmax(logits, dim=-1)
    our_phonemes = processor.batch_decode(pred_ids.unsqueeze(0))[0]

    return {
        "sentence": sentence,
        "whisper": whisper_text,
        "our_phonemes": our_phonemes,
        "overall": overall,
        "words": words_out,
    }

# check exactly how SH and CH are represented in YOUR model's vocab
vocab = processor.tokenizer.get_vocab()

print("Checking target sounds:")
for sym in ['ʃ', 'ʧ', 'tʃ', 't͡ʃ', 'θ', 'ɹ', 'v']:
    print(f"  '{sym}'  in vocab: {sym in vocab}   id: {vocab.get(sym, 'MISSING')}")

print("\nAll vocab tokens (to eyeball SH/CH representation):")
for tok, idx in sorted(vocab.items(), key=lambda x: x[1]):
    print(f"  {idx:3d}: '{tok}'")
# ---------------------------------------------------------------------------
# FASTAPI APP
# ---------------------------------------------------------------------------
app = FastAPI()


@app.get("/")
def index():
    with open("index.html") as f:
        return HTMLResponse(f.read())


@app.get("/prompts")
def get_prompts():
    return {"prompts": PROMPTS}


@app.post("/analyze")
async def analyze(audio: UploadFile = File(...), sentence: str = Form(...)):
    raw = await audio.read()
    try:
        data, sr = sf.read(io.BytesIO(raw))
    except Exception:
        # browsers often send webm/opus; librosa+audioread can handle it
        import tempfile, os
        with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        data, sr = librosa.load(tmp_path, sr=16000, mono=True)
        os.unlink(tmp_path)

    if data.ndim > 1:
        data = data.mean(axis=1)  # to mono

    result = run_pipeline(data, sr, sentence)
    return JSONResponse(result)


if __name__ == "__main__":
    import uvicorn
    print("\n[ready] open http://localhost:8000 in your browser\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)