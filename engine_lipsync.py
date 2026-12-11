"""SYSTMS-POSE engine_lipsync -- Phoneme-accurate voice-to-viseme facial lipsync for Sapiens2 Goliath-308.

Pipeline:
  1. Extract frame-accurate 50 Hz IPA phoneme probabilities from ComfyUI AUDIO via
     `wav2vec2_ipa_onnx` (onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX INT8, ~318 MB,
     multilingual, CPU via onnxruntime -> 0 MB VRAM conflict with video diffusion models!)
     or zero-download `acoustic_formant` DSP fallback (F1/F2 formants + ZCR + energy).
  2. Decode CTC non-blank phoneme spikes with energy-gated vowel sustain, diphthong gliding
     (e.g. aɪ -> AA->EE, aʊ -> AA->OO, oʊ -> OH->OO), plosive anticipation & lock (M/B/P never
     skipped at 16 fps), animator visual lead (+1.0f default), and optional animate-on-2s stepping.
  3. Map 13 Preston Blair + tongue visemes (REST, MBP, FV, TH, L, OO, OH, AA, EH, EE, SH, SZ, TDN)
     onto Goliath-308's 32 lip landmarks (188..219) + chin (76, 77), emitting explicit
     `tongue_out` (TH) and `tongue_up` (L) curves + embedded frame metadata for optional subtle
     tongue-silhouette rendering in Draw Sapiens2 Pose.
"""
from __future__ import annotations

import json
import math
import os
import re
from typing import Any

import numpy as np
import torch

from .core import curves as C
from .core import goliath308 as G
from .core import widgets as Wg

try:
    import cv2
except ImportError:
    cv2 = None

LIPSYNC_ENGINES = ("wav2vec2_ipa_onnx", "acoustic_formant")
ARTICULATION_STYLES = ("animated", "natural", "cartoon")
BRIEF_DRAFT_MODES = ("wav2vec_and_energy", "energy_anchors_only", "audio_only")
LLM_TIMING_MODES = ("forced_align", "trust_llm")

# Concise single-source viseme legend embedded in LLM briefing prompts
VISEME_LEGEND: tuple[tuple[str, str], ...] = (
    ("MBP", "closed pressed lips (M, B, P) — always place a crisp 0.05-0.10s MBP at/before every M/B/P"),
    ("FV",  "lower lip tucked under upper teeth (F, V)"),
    ("TH",  "tongue tip between teeth (voiced/unvoiced TH: 'the', 'this', 'think', 'that')"),
    ("L",   "raised tongue tip behind upper teeth (true L ONLY — never use L for R!)"),
    ("OO",  "tight circular lip pucker (OO, U, W: 'two', 'you', 'who', 'we', 'what')"),
    ("OH",  "medium rounded oval (O, AW, R: 'go', 'boy', 'or', 'right', 'for')"),
    ("AA",  "wide open dropped jaw (AH, AE, UH: 'bad', 'hot', 'up', 'got', 'my' start)"),
    ("EH",  "relaxed mid-open (EH, schwa, AY start: 'red', 'say', 'the' vowel, 'pressure')"),
    ("EE",  "wide horizontal stretched smile (EE, IH, Y: 'see', 'bit', 'yes', 'boy' end)"),
    ("SH",  "flared square trumpet pout (SH, CH, J, ZH: 'she', 'pressure', 'check', 'just')"),
    ("SZ",  "crisp narrow flat teeth hiss (S, Z: 'selecta', 'say', 'zip')"),
    ("TDN", "light neutral alveolar/velar tap (T, D, N, K, G, NG, H)"),
    ("REST", "neutral closed silence (any gap between events is automatically REST)"),
)

# Permissive alias table so minor LLM label slips (ARPAbet / single letters) resolve cleanly
_VISEME_ALIASES: dict[str, str] = {
    "REST": "REST", "SIL": "REST", "SILENCE": "REST", "NONE": "REST",
    "PAUSE": "REST", "CLOSED": "REST", "NEUTRAL": "REST", "IDLE": "REST",
    "MBP": "MBP", "BMP": "MBP", "PBM": "MBP", "M": "MBP", "B": "MBP", "P": "MBP",
    "FV": "FV", "VF": "FV", "F": "FV", "V": "FV",
    "TH": "TH", "DH": "TH",
    "L": "L", "EL": "L",
    "OO": "OO", "UW": "OO", "W": "OO", "U": "OO", "WQ": "OO", "OO_W": "OO",
    "OH": "OH", "OW": "OH", "AO": "OH", "AW": "OH", "R": "OH", "ER": "OH", "O": "OH", "OR": "OH",
    "AA": "AA", "AH": "AA", "AE": "AA", "UH": "AA", "A": "AA", "AI": "AA", "AY": "AA",
    "EH": "EH", "EY": "EH", "E": "EH", "SCHWA": "EH", "AX": "EH",
    "EE": "EE", "IY": "EE", "IH": "EE", "I": "EE", "Y": "EE",
    "SH": "SH", "CH": "SH", "JH": "SH", "ZH": "SH", "J": "SH", "SHCH": "SH", "CHJ": "SH",
    "SZ": "SZ", "S": "SZ", "Z": "SZ", "TS": "SZ", "DZ": "SZ", "CDGKNRSYZ": "SZ",
    "TDN": "TDN", "TD": "TDN", "T": "TDN", "D": "TDN", "N": "TDN",
    "K": "TDN", "G": "TDN", "NG": "TDN", "H": "TDN", "HH": "TDN", "KG": "TDN", "DN": "TDN",
}

_STYLE_SHAPE_SCALE: dict[str, tuple[float, float]] = {
    # (general_exag_mul, extreme_silhouette_break_mul)
    "natural":  (0.85, 0.55),
    "animated": (1.05, 1.00),
    "cartoon":  (1.30, 1.38),
}

ONNX_REPO_ID = "onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX"
ONNX_MODEL_FILE = "onnx/model_int8.onnx"
ONNX_VOCAB_FILE = "vocab.json"

# 13 Preston Blair + Tongue visemes (index 0 = REST)
VISEMES: tuple[str, ...] = (
    "REST",  # 0: neutral silence
    "MBP",   # 1: bilabial closed seal (m, b, p)
    "FV",    # 2: labiodental lower-lip tuck (f, v)
    "TH",    # 3: interdental tongue-between-teeth (θ, ð)
    "L",     # 4: alveolar raised tongue tip (l, ɭ, ʎ, ɫ)
    "OO",    # 5: tight circular pucker (u, ʊ, w, y)
    "OH",    # 6: medium rounded oval (o, ɔ, ɹ, ɝ)
    "AA",    # 7: wide open jaw (a, ɑ, æ, ʌ)
    "EH",    # 8: relaxed mid-open (ɛ, ə, ɜ, e)
    "EE",    # 9: wide horizontal stretch (i, ɪ, j)
    "SH",    # 10: flared rounded sibilant (ʃ, ʒ, tʃ, dʒ)
    "SZ",    # 11: crisp narrow teeth hiss (s, z, ts)
    "TDN",   # 12: light alveolar/velar stop (t, d, n, k, g, ŋ, h)
)
VISEME_TO_IDX: dict[str, int] = {v: i for i, v in enumerate(VISEMES)}
VOWEL_INDICES: frozenset[int] = frozenset(VISEME_TO_IDX[v] for v in ("OO", "OH", "AA", "EH", "EE"))
CONTINUANT_INDICES: frozenset[int] = frozenset(VISEME_TO_IDX[v] for v in ("FV", "TH", "L", "SH", "SZ"))

# Visual palette for on-node timeline preview (RGB)
VISEME_COLORS: dict[str, tuple[int, int, int]] = {
    "REST": (46, 50, 62),
    "MBP":  (213, 85, 85),   # coral red (plosive seal!)
    "FV":   (240, 152, 62),  # amber
    "TH":   (236, 98, 168),  # bright rose (tongue out!)
    "L":    (194, 114, 238), # violet (tongue up!)
    "OO":   (68, 186, 232),  # cyan
    "OH":   (78, 146, 224),  # cobalt
    "AA":   (146, 200, 46),  # SYSTMS acid lime
    "EH":   (174, 214, 96),  # light lime
    "EE":   (238, 214, 72),  # yellow
    "SH":   (96, 204, 174),  # teal
    "SZ":   (132, 184, 198), # steel cyan
    "TDN":  (138, 148, 168), # cool gray
}

# Biomechanical Goliath-308 mouth parameters per viseme (12 animation sculpt channels):
# (0:open_y, 1:width_x, 2:seal, 3:lower_tuck, 4:upper_lift, 5:lip_flare,
#  6:corner_y, 7:tongue_out, 8:tongue_up, 9:box_flat, 10:lip_roll_in, 11:trumpet_sq)
#   - box_flat:    breaks almond oval into a wide flat rectangular teeth-bar (SZ, EE, AA top)
#   - lip_roll_in: rolls outer red vermilion INWARD onto the seam (tight pressed M/B/P, tucked F/V!)
#   - trumpet_sq:  flares outer lips outward into a thick boxy trumpet / pinhole (SH, OO)
VISEME_PARAMS: np.ndarray = np.array([
    # open_y, width_x, seal,  lo_tuck, up_lift, flare, corner_y, t_out, t_up, box,   roll_in, trmp
    [0.00,    0.00,    0.00,  0.00,    0.00,    0.00,  0.00,     0.00,  0.00, 0.00,  0.00,    0.00],  # REST
    [0.00,   -0.28,    1.00,  0.18,   -0.16,   -0.25, -0.06,     0.00,  0.00, 0.25,  1.00,    0.00],  # MBP (lips rolled IN & pursed flat!)
    [0.05,    0.06,    0.00,  1.00,    0.58,   -0.10, -0.04,     0.00,  0.00, 0.35,  0.65,    0.00],  # FV  (lower lip flattened/tucked under arched upper lip!)
    [0.34,    0.10,    0.00,  0.00,    0.26,    0.05,  0.05,     1.00,  0.00, 0.25,  0.00,    0.00],  # TH  (tongue between teeth)
    [0.44,    0.02,    0.00,  0.00,    0.20,    0.05,  0.04,     0.00,  1.00, 0.15,  0.00,    0.00],  # L   (raised tongue tip)
    [0.30,   -0.70,    0.00,  0.00,    0.06,    0.88, -0.14,     0.00,  0.00, 0.00,  0.00,    0.90],  # OO  (tiny tight circular pinhole + thick pout!)
    [0.58,   -0.50,    0.00,  0.00,    0.16,    0.58, -0.10,     0.00,  0.00, 0.00,  0.00,    0.45],  # OH  (narrow rounded O / R oval)
    [1.00,   -0.18,    0.00,  0.00,    0.30,    0.12, -0.06,     0.00,  0.00, 0.45,  0.00,    0.00],  # AA  (flat-top dropped-jaw pear/bell!)
    [0.52,    0.16,    0.00,  0.00,    0.18,    0.05,  0.08,     0.00,  0.00, 0.35,  0.00,    0.00],  # EH
    [0.24,    0.48,    0.00,  0.00,    0.38,   -0.08,  0.30,     0.00,  0.00, 0.85,  0.00,    0.00],  # EE  (extreme wide stretched slot + grin!)
    [0.26,   -0.54,    0.00,  0.00,    0.36,    0.86, -0.12,     0.00,  0.00, 0.70,  0.00,    1.00],  # SH  (boxy flared square trumpet pout!)
    [0.20,    0.38,    0.00,  0.00,    0.40,   -0.12,  0.12,     0.00,  0.00, 1.00,  0.00,    0.00],  # SZ  (wide flat rectangular clenched-teeth bar!)
    [0.24,    0.05,    0.00,  0.00,    0.12,    0.00,  0.02,     0.00,  0.00, 0.25,  0.00,    0.00],  # TDN
], dtype=np.float64)

# Diphthong split table: cleaned IPA prefix -> (start_viseme, glide_viseme)
_DIPHTHONGS: dict[str, tuple[str, str]] = {
    "aɪ": ("AA", "EE"),
    "ai": ("AA", "EE"),
    "ɑɪ": ("AA", "EE"),
    "ɑi": ("AA", "EE"),
    "aʊ": ("AA", "OO"),
    "au": ("AA", "OO"),
    "ɑʊ": ("AA", "OO"),
    "ɑu": ("AA", "OO"),
    "oʊ": ("OH", "OO"),
    "ou": ("OH", "OO"),
    "əʊ": ("OH", "OO"),
    "ɔɪ": ("OH", "EE"),
    "ɔi": ("OH", "EE"),
    "oi": ("OH", "EE"),
    "eɪ": ("EH", "EE"),
    "ei": ("EH", "EE"),
    "ɪə": ("EE", "EH"),
    "ɛə": ("EH", "OH"),
    "ʊə": ("OO", "OH"),
}

# Clean single/multi-char IPA token -> viseme name
_IPA_PREFIX_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    # Postalveolar / palatal affricates & fricatives (check before t/d/s/z!)
    (("tʃ", "dʒ", "ʧ", "ʤ", "tɕ", "dʑ", "tʂ", "dʐ", "ʃ", "ʒ", "ɕ", "ʑ", "ʂ", "ʐ"), "SH"),
    # Sibilant affricates & fricatives
    (("ts", "dz", "s", "z"), "SZ"),
    # Interdental tongue-between-teeth (TH)
    (("θ", "ð"), "TH"),
    # Labiodental (FV)
    (("f", "v", "ʋ"), "FV"),
    # Bilabial closed (MBP)
    (("m", "b", "p", "ɱ", "β", "ɸ", "ɓ"), "MBP"),
    # Alveolar true laterals ONLY (L -> tongue tip raised behind upper teeth; NEVER r/ɾ!)
    (("l", "ɭ", "ʎ", "ɫ", "ɬ", "ɮ", "əl"), "L"),
    # Tight lip round (OO)
    (("u", "ʊ", "w", "y", "ɥ", "ʉ", "ɯ", "ʏ"), "OO"),
    # Mid rounded & English/rhotic R (OH -- rounded lips, NO raised L tongue!)
    (("o", "ɔ", "ø", "œ", "ɒ", "ɹ", "ɻ", "ɚ", "ɝ", "ʁ", "ɤ", "r", "ɾ", "ɽ"), "OH"),
    # Wide open jaw (AA)
    (("a", "ɑ", "æ", "ʌ", "ɐ", "ɶ"), "AA"),
    # Wide front high (EE)
    (("i", "ɪ", "j", "ᵻ", "ɨ"), "EE"),
    # Mid open (EH)
    (("ɛ", "ə", "ɜ", "e", "ɵ", "ɘ", "ɞ"), "EH"),
    # Alveolar / velar / glottal stops & nasals (TDN)
    (("t", "d", "n", "k", "g", "ɡ", "ŋ", "h", "ɦ", "x", "ɣ", "ç", "ɲ", "ɳ", "c", "ɟ", "q", "ɢ", "ʔ", "ħ", "ʕ", "ʈ", "ɖ"), "TDN"),
)

_CLEAN_RE = re.compile(r"[0-9ːˑˈˌ\.\-\s̥̬̃̈ʰʲʷˠˤʼ̪̺̻̟̠̝̞̘̙̩̯͜͡]+")

# Process-level cached ONNX session (0 VRAM, loads once in ~0.5s)
_ONNX_CACHE: dict[str, Any] = {}


def ipa_to_viseme(token: str) -> tuple[str, str | None]:
    """Map any eSpeak / TIMIT IPA token to (primary_viseme, optional_diphthong_glide_viseme).
    Returns ('REST', None) for blank/pad/special tokens."""
    if not token or token in ("<pad>", "<s>", "</s>", "<unk>", "[PAD]", "[UNK]", "|", " "):
        return "REST", None
    cleaned = _CLEAN_RE.sub("", token).strip().lower()
    if not cleaned:
        return "REST", None
    # Special check: English 'th' digraph sometimes emitted as 'th' aspirated t vs θ
    if cleaned in _DIPHTHONGS:
        return _DIPHTHONGS[cleaned]
    for dip, pair in _DIPHTHONGS.items():
        if cleaned.startswith(dip):
            return pair
    for prefixes, vis in _IPA_PREFIX_RULES:
        for p in prefixes:
            if cleaned.startswith(p):
                return vis, None
    # Fallback: scan any recognized character inside composite symbol
    for ch in cleaned:
        for prefixes, vis in _IPA_PREFIX_RULES:
            if ch in prefixes:
                return vis, None
    return "EH", None


def _load_onnx_phoneme_model() -> tuple[Any, dict[int, str], int]:
    """Lazy-load cached ONNX wav2vec2 IPA phoneme recognizer (CPU, 0 VRAM)."""
    if "sess" in _ONNX_CACHE:
        return _ONNX_CACHE["sess"], _ONNX_CACHE["id2tok"], _ONNX_CACHE["pad_id"]

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError(
            "onnxruntime is required for engine='wav2vec2_ipa_onnx'. "
            "Install onnxruntime or switch engine='acoustic_formant'."
        ) from exc
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download wav2vec2_ipa_onnx. "
            "Install huggingface_hub or switch engine='acoustic_formant'."
        ) from exc

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    vocab_path = hf_hub_download(ONNX_REPO_ID, ONNX_VOCAB_FILE)
    model_path = hf_hub_download(ONNX_REPO_ID, ONNX_MODEL_FILE)

    with open(vocab_path, "r", encoding="utf-8") as fh:
        vocab = json.load(fh)
    id2tok = {int(v): str(k) for k, v in vocab.items()}
    pad_id = int(vocab.get("<pad>", 0))

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])

    _ONNX_CACHE["sess"] = sess
    _ONNX_CACHE["id2tok"] = id2tok
    _ONNX_CACHE["pad_id"] = pad_id
    return sess, id2tok, pad_id


def _resample_to_16k(mono: np.ndarray, sr: int) -> np.ndarray:
    """Cleanly resample 1D float32 audio to 16000 Hz."""
    if sr == 16000 or mono.size == 0:
        return mono.astype(np.float32, copy=False)
    try:
        from scipy import signal as sp_sig
        g = math.gcd(int(sr), 16000)
        return sp_sig.resample_poly(mono, 16000 // g, int(sr) // g).astype(np.float32)
    except Exception:
        n_out = max(1, int(round(mono.size * 16000.0 / float(sr))))
        xp = np.linspace(0.0, 1.0, mono.size, dtype=np.float64)
        xq = np.linspace(0.0, 1.0, n_out, dtype=np.float64)
        return np.interp(xq, xp, mono).astype(np.float32)


def _compute_50hz_rms(x16k: np.ndarray, n_steps: int, step_s: float) -> np.ndarray:
    """Compute aligned vocal RMS envelope (0..1 normalized) at each 50 Hz CTC time step."""
    sr = 16000.0
    win_half = int(round(0.018 * sr))  # 36 ms window centered on each step
    rms = np.zeros((n_steps,), dtype=np.float64)
    n = x16k.size
    if n == 0 or n_steps == 0:
        return rms
    for i in range(n_steps):
        c = int(round((i + 0.5) * step_s * sr))
        a = max(0, c - win_half)
        b = min(n, c + win_half)
        if b > a:
            seg = x16k[a:b]
            rms[i] = float(np.sqrt(np.mean(seg * seg)))
    hi = float(np.percentile(rms, 96.0)) if rms.size > 0 else 0.0
    if hi < 1e-6:
        return np.zeros_like(rms)
    return np.clip(rms / hi, 0.0, 1.5)


def _run_wav2vec2_50hz(
    x16k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, str], np.ndarray, np.ndarray, set[int], float]:
    """Run ONNX wav2vec2 IPA model and return 50 Hz probabilities, summed viseme probs, blank mass, and RMS energy."""
    sess, id2tok, pad_id = _load_onnx_phoneme_model()
    n = x16k.size
    if n < 640:
        x16k = np.pad(x16k, (0, 640 - n))
    dur_s = x16k.size / 16000.0

    # Chunk safely if clip > 30s so memory stays flat
    max_chunk_samples = 16000 * 30
    inp_name = sess.get_inputs()[0].name
    if x16k.size <= max_chunk_samples:
        mu = float(x16k.mean())
        sd = math.sqrt(float(x16k.var()) + 1e-7)
        xn = ((x16k - mu) / sd)[None, :].astype(np.float32)
        logits = sess.run(None, {inp_name: xn})[0][0]  # [T, V]
    else:
        chunks = []
        pos = 0
        while pos < x16k.size:
            seg = x16k[pos:pos + max_chunk_samples]
            if seg.size < 640:
                seg = np.pad(seg, (0, 640 - seg.size))
            mu = float(seg.mean())
            sd = math.sqrt(float(seg.var()) + 1e-7)
            xn = ((seg - mu) / sd)[None, :].astype(np.float32)
            chunks.append(sess.run(None, {inp_name: xn})[0][0])
            pos += max_chunk_samples
        logits = np.concatenate(chunks, axis=0)

    T, V = logits.shape
    step_s = dur_s / max(1, T)

    # Numerically stable softmax
    l_shift = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(l_shift)
    probs /= np.maximum(1e-12, probs.sum(axis=-1, keepdims=True))

    # Precompute token -> (primary_viseme_idx, optional_glide_idx) lookup
    tok_primary = np.zeros((V,), dtype=np.int32)
    tok_glide = np.full((V,), -1, dtype=np.int32)
    special_ids = {pad_id}
    for tid, tok in id2tok.items():
        if tid >= V:
            continue
        p_vis, g_vis = ipa_to_viseme(tok)
        if p_vis == "REST":
            special_ids.add(tid)
            tok_primary[tid] = 0
        else:
            tok_primary[tid] = VISEME_TO_IDX[p_vis]
            if g_vis is not None:
                tok_glide[tid] = VISEME_TO_IDX[g_vis]

    blank_mass = np.zeros((T,), dtype=np.float64)
    for sid in special_ids:
        if 0 <= sid < V:
            blank_mass += probs[:, sid]

    vis_probs = np.zeros((T, len(VISEMES)), dtype=np.float64)
    vis_probs[:, 0] = np.clip(blank_mass, 0.0, 1.0)
    for tid in range(V):
        if tid in special_ids:
            continue
        vis_probs[:, tok_primary[tid]] += probs[:, tid]

    energy = _compute_50hz_rms(x16k, T, step_s)
    return probs, vis_probs, blank_mass, energy, id2tok, tok_primary, tok_glide, special_ids, step_s


def _decode_wav2vec2_raw_events(
    probs: np.ndarray,
    vis_probs: np.ndarray,
    blank_mass: np.ndarray,
    energy: np.ndarray,
    id2tok: dict[int, str],
    tok_primary: np.ndarray,
    tok_glide: np.ndarray,
    silence_threshold: float,
) -> list[tuple[int, int, int, float, str]]:
    """Decode discrete 50 Hz phoneme spike events: (step, vis_idx, glide_idx, conf, raw_tok)."""
    T, V = probs.shape
    nonblank_mass = np.clip(1.0 - blank_mass, 0.0, 1.0)
    sil_gate = max(0.015, float(silence_threshold))

    mbp_idx = VISEME_TO_IDX["MBP"]
    tdn_idx = VISEME_TO_IDX["TDN"]
    oo_idx = VISEME_TO_IDX["OO"]
    oh_idx = VISEME_TO_IDX["OH"]
    raw_events: list[tuple[int, int, int, float, str]] = []
    for t in range(T):
        # Catch high-energy rounded glides (e.g. 'w+u+o' in 'boi') even when CTC blank is ~0.75
        round_p = float(vis_probs[t, oo_idx] + vis_probs[t, oh_idx])
        if nonblank_mass[t] < 0.28:
            if round_p >= 0.18 and energy[t] >= max(0.35, sil_gate * 4.0):
                best_v = oo_idx if vis_probs[t, oo_idx] >= vis_probs[t, oh_idx] else oh_idx
                best_p = round_p
            else:
                continue
        else:
            best_v = 1 + int(np.argmax(vis_probs[t, 1:]))
            best_p = float(vis_probs[t, best_v])
            mbp_p = float(vis_probs[t, mbp_idx])

            # Bilabial stop rescue: on rapid/accented speech (e.g. 'boi', 'up'), a burst right after
            # a low-energy stop-closure valley often splits probability between TDN(k/t) and MBP(p/b).
            in_valley = (t >= 2 and float(np.min(energy[max(0, t - 3):t])) < sil_gate * 1.35)
            if best_v == tdn_idx and mbp_p >= 0.16 and in_valley:
                best_v = mbp_idx
                best_p = mbp_p

        if best_p < 0.18:
            continue
        if energy[t] < sil_gate * 0.45 and best_v != mbp_idx:
            continue
        best_tid = -1
        best_tp = -1.0
        for tid in range(V):
            if tok_primary[tid] == best_v and probs[t, tid] > best_tp:
                best_tp = float(probs[t, tid])
                best_tid = tid
        glide_v = int(tok_glide[best_tid]) if best_tid >= 0 else -1
        raw_tok = id2tok.get(best_tid, VISEMES[best_v])
        if raw_events and raw_events[-1][1] == best_v and (t - raw_events[-1][0]) <= 2:
            if best_p > raw_events[-1][3]:
                raw_events[-1] = (t, best_v, glide_v, best_p, raw_tok)
        else:
            raw_events.append((t, best_v, glide_v, best_p, raw_tok))
    return raw_events


def _reconstruct_wav2vec2_weights(
    raw_events: list[tuple[int, int, int, float, str]],
    energy: np.ndarray,
    T: int,
    step_s: float,
    silence_threshold: float,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, str, str]]]:
    """Reconstruct continuous 50 Hz viseme weight matrix from discrete CTC events using real speech biomechanics."""
    sil_gate = max(0.015, float(silence_threshold))
    mbp_idx = VISEME_TO_IDX["MBP"]
    weights = np.zeros((T, len(VISEMES)), dtype=np.float64)
    events_log: list[tuple[float, str, str]] = []
    mbp_steps: list[int] = []

    n_ev = len(raw_events)

    # Pass 1: vowels, continuants, and stops (non-MBP)
    for ei, (t_ev, v_idx, glide_idx, conf, raw_tok) in enumerate(raw_events):
        events_log.append((t_ev * step_s, VISEMES[v_idx], raw_tok))
        if v_idx == mbp_idx:
            mbp_steps.append(t_ev)
            continue
        next_t = raw_events[ei + 1][0] if (ei + 1 < n_ev) else T
        prev_is_mbp = (ei > 0 and raw_events[ei - 1][1] == mbp_idx)
        prev_t = raw_events[ei - 1][0] if (ei > 0) else 0

        if v_idx in VOWEL_INDICES:
            # Never bleed backward into a preceding MBP closure!
            s0 = max(prev_t + 1, t_ev) if prev_is_mbp else max(0, t_ev - 1)
            s1 = min(T, next_t)
            active_end = s0 + 1
            for k in range(s0, s1):
                if energy[k] >= sil_gate or (k - t_ev) <= 2:
                    active_end = k + 1
                else:
                    break
            span = max(1, active_end - s0)
            for k in range(s0, active_end):
                u = (k - s0) / max(1.0, float(span - 1)) if span > 1 else 0.0
                e_mod = float(np.clip(0.55 + 0.50 * min(1.15, energy[k]), 0.30, 1.15))
                if glide_idx > 0 and span >= 3 and u > 0.45:
                    g_w = float(np.clip((u - 0.45) / 0.45, 0.0, 1.0))
                    weights[k, v_idx] += (1.0 - g_w) * e_mod
                    weights[k, glide_idx] += g_w * e_mod
                else:
                    weights[k, v_idx] += e_mod
        elif v_idx in CONTINUANT_INDICES:
            s0 = max(prev_t + 1, t_ev) if prev_is_mbp else max(0, t_ev - 1)
            max_end = min(T, next_t, t_ev + 5)
            s1 = max(min(T, t_ev + 3), max_end)
            for k in range(s0, s1):
                if k > t_ev + 2 and energy[k] < sil_gate * 0.6:
                    break
                weights[k, v_idx] = max(weights[k, v_idx], 1.0)
        else:
            s0 = max(prev_t + 1, t_ev) if prev_is_mbp else max(0, t_ev - 1)
            s1 = min(T, next_t, t_ev + 2)
            for k in range(s0, max(s0 + 1, s1)):
                if energy[k] >= sil_gate * 0.5:
                    weights[k, v_idx] = max(weights[k, v_idx], 0.85)

    # Pass 2: Stamp bilabial M/B/P stop closures BEFORE & UP TO each acoustic burst,
    # strictly respecting any loud preceding vowel so fast syllables ('bad boi', 'up the pressure')
    # bounce cleanly CLOSED -> OPEN -> CLOSED -> OPEN instead of merging into one long closure!
    for t_ev in mbp_steps:
        # Walk backward up to 4 steps (80ms) while energy is in the stop-closure valley
        s0 = t_ev
        for back in range(1, 5):
            k = t_ev - back
            if k < 0:
                break
            # Stop walking back if we hit a loud open vowel peak
            if energy[k] > max(0.35, sil_gate * 4.5) and float(weights[k, 1:].sum()) > 0.35 and weights[k, mbp_idx] < 0.5:
                break
            s0 = k
        s1 = min(T, t_ev + 1)
        weights[s0:s1, :] = 0.0
        weights[s0:s1, mbp_idx] = 1.0

    # Fill silent/unassigned frames with REST and normalize convexly per step
    for t in range(T):
        tot = float(weights[t, 1:].sum())
        if weights[t, mbp_idx] >= 0.99:
            weights[t, :] = 0.0
            weights[t, mbp_idx] = 1.0
        elif tot < 1e-6 or energy[t] < sil_gate * 0.50:
            weights[t, :] = 0.0
            weights[t, 0] = 1.0
        elif tot < 1.0:
            weights[t, 0] = 1.0 - tot
        else:
            weights[t, 1:] /= tot
            weights[t, 0] = 0.0

    return weights, np.clip(energy, 0.0, 1.0), events_log


def _extract_visemes_wav2vec2_onnx(
    x16k: np.ndarray,
    silence_threshold: float,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, str, str]], float]:
    """Run ONNX wav2vec2 IPA phoneme recognizer and return:
      (viseme_weights [T_50hz, 13], energy [T_50hz], events [(t_s, vis, raw_tok)], step_s)
    """
    probs, vis_probs, blank_mass, energy, id2tok, tok_primary, tok_glide, _, step_s = _run_wav2vec2_50hz(x16k)
    T = vis_probs.shape[0]
    raw_events = _decode_wav2vec2_raw_events(
        probs, vis_probs, blank_mass, energy, id2tok, tok_primary, tok_glide, silence_threshold,
    )
    weights, eng_c, events_log = _reconstruct_wav2vec2_weights(raw_events, energy, T, step_s, silence_threshold)
    return weights, eng_c, events_log, step_s


def _extract_visemes_acoustic_formant(
    x16k: np.ndarray,
    silence_threshold: float,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, str, str]], float]:
    """Zero-download pure-PyTorch/NumPy acoustic formant + fricative + plosive viseme estimator.
    Useful for offline environments, synth/beatbox audio, and plain-Python CPU unit tests."""
    sr = 16000
    hop = 320  # exact 20 ms (50 Hz)
    n_fft = 1024
    if x16k.size < n_fft:
        x16k = np.pad(x16k, (0, n_fft - x16k.size))
    xt = torch.from_numpy(x16k.astype(np.float32))
    win = torch.hann_window(n_fft, dtype=torch.float32)
    spec = torch.stft(xt, n_fft=n_fft, hop_length=hop, win_length=n_fft, window=win, return_complex=True)
    mag = spec.abs().numpy().astype(np.float64)  # [513, T]
    freqs = np.linspace(0.0, sr * 0.5, mag.shape[0], dtype=np.float64)
    T = mag.shape[1]
    step_s = hop / float(sr)

    # Band energies: low-F1 (250..750), mid-F1/F2 (750..1800), high-F2 (1800..3200), sibilance (3500..7500)
    def _be(lo: float, hi: float) -> np.ndarray:
        m = (freqs >= lo) & (freqs < hi)
        return np.sqrt(np.mean(mag[m] ** 2, axis=0)) if np.any(m) else np.zeros(T)

    e_sub = _be(120, 350)
    e_f1_lo = _be(250, 650)
    e_f1_hi = _be(650, 1250)
    e_f2_mid = _be(1250, 2200)
    e_f2_hi = _be(2200, 3400)
    e_sib = _be(3500, 7500)

    rms = _compute_50hz_rms(x16k, T, step_s)
    energy = np.clip(rms, 0.0, 1.0)
    sil_gate = max(0.02, float(silence_threshold))

    weights = np.zeros((T, len(VISEMES)), dtype=np.float64)
    events_log: list[tuple[float, str, str]] = []
    prev_vis = 0

    # Detect sharp energy rises after low dips as plosive MBP candidates
    d_rms = np.zeros(T, dtype=np.float64)
    if T > 2:
        d_rms[1:] = energy[1:] - energy[:-1]

    for t in range(T):
        e = energy[t]
        if e < sil_gate:
            weights[t, 0] = 1.0
            prev_vis = 0
            continue
        tot = e_f1_lo[t] + e_f1_hi[t] + e_f2_mid[t] + e_f2_hi[t] + e_sib[t] + 1e-9
        r_sib = e_sib[t] / tot
        r_hi = e_f2_hi[t] / tot
        r_open = e_f1_hi[t] / tot
        r_round = (e_sub[t] + e_f1_lo[t]) / (tot + e_sub[t])

        # Sharp plosive attack from near-silence
        if t >= 1 and d_rms[t] > 0.38 and energy[t - 1] < sil_gate * 1.4:
            weights[max(0, t - 1), :] = 0.0
            weights[max(0, t - 1), VISEME_TO_IDX["MBP"]] = 1.0

        if r_sib > 0.36:
            vis = VISEME_TO_IDX["SZ"] if r_sib > 0.48 else VISEME_TO_IDX["FV"]
        elif r_hi > 0.24 and r_open < 0.28:
            vis = VISEME_TO_IDX["EE"]
        elif r_round > 0.56 and r_open < 0.30:
            vis = VISEME_TO_IDX["OO"] if r_round > 0.68 else VISEME_TO_IDX["OH"]
        elif r_open > 0.26 and e > 0.35:
            vis = VISEME_TO_IDX["AA"]
        else:
            vis = VISEME_TO_IDX["EH"]

        amp = float(np.clip(0.45 + 0.65 * e, 0.25, 1.0))
        weights[t, vis] = amp
        weights[t, 0] = max(0.0, 1.0 - amp)
        if vis != prev_vis and vis != 0:
            events_log.append((t * step_s, VISEMES[vis], "dsp"))
            prev_vis = vis

    return weights, energy, events_log, step_s


def _enforce_plosive_locks_at_fps(
    vis_f: np.ndarray,
    eng_f: np.ndarray,
    mbp_event_frames: list[int],
    plosive_lock: float,
    fps: float = 16.0,
) -> np.ndarray:
    """Enforce crisp 1-2 frame pre-burst bilabial M/B/P closures AFTER coarticulation smoothing so
    low-fps (16 fps) sampling and Wan 2.2 VACE's 4x temporal VAE never smear away B/P/M lip seals,
    while NEVER erasing an adjacent loud vowel peak!"""
    lock = float(np.clip(plosive_lock, 0.0, 1.0))
    if lock <= 1e-4 or vis_f.shape[0] < 2:
        return vis_f
    out = vis_f.copy()
    mbp_i = VISEME_TO_IDX["MBP"]
    vowel_cols = sorted(VOWEL_INDICES)
    F = out.shape[0]

    # For each detected MBP burst frame `fb`, guarantee a crisp fps-scaled bilabial closure
    # (~125ms = 2f @ 16fps, 3f @ 24fps) so Wan 2.2 VACE's 4x temporal VAE always renders
    # pursed closed lips instead of averaging into an open 'O'!
    hold_frames = max(2, int(round(float(fps) * 0.125)))  # 2f @ 16fps, 3f @ 24fps
    seal_strength = np.zeros((F,), dtype=np.float64)
    mbp_set = set(mbp_event_frames)
    for fb in mbp_event_frames:
        if 0 <= fb < F:
            seal_strength[fb] = max(seal_strength[fb], lock)
        for back in range(1, hold_frames):
            fp = fb - back
            if fp < 0:
                break
            # Never bridge across a brief vowel separating two back-to-back B/P words (e.g. 'bad boi')
            near_prev_mbp = any((fp - g) in mbp_set for g in (1, 2) if (fp - g) >= 0)
            vowel_mass = float(out[fp, vowel_cols].sum())
            if near_prev_mbp and vowel_mass >= 0.45:
                break
            if lock >= 0.85 or vowel_mass < 0.48 or float(eng_f[fp]) < 0.45:
                seal_strength[fp] = max(seal_strength[fp], lock)
            else:
                break

    for t in range(F):
        s = float(seal_strength[t])
        if s <= 1e-4:
            continue
        if s >= 0.99:
            out[t, :] = 0.0
            out[t, mbp_i] = 1.0
        else:
            out[t, :] *= (1.0 - s)
            out[t, mbp_i] += s
    return out


def deform_mouth_viseme(
    base_kps: np.ndarray,
    base_sc: np.ndarray,
    params: np.ndarray,
    exaggeration: float = 1.0,
    articulation_style: str = "animated",
    pupil_mode: str = "derive_from_iris",
) -> tuple[np.ndarray, np.ndarray]:
    """Deform Goliath-308 mouth (188..219) + chin (76, 77) in canonical cranial space using
    animation-grade silhouette sculpting that intentionally breaks out of the resting almond
    mouth shape for extreme sounds (rolled-in MBP, bitten-shelf FV, wide flat teeth-bar SZ/EE,
    boxy trumpet SH, pinhole OO, flat-top bell AA)."""
    ex_mul, brk_mul = _STYLE_SHAPE_SCALE.get(articulation_style, (1.0, 1.0))
    eff_ex = float(exaggeration) * ex_mul
    eff_brk = min(1.65, float(exaggeration) * brk_mul)

    open_y = float(params[0]) * eff_ex
    width_x = float(params[1]) * eff_ex
    seal = float(np.clip(params[2], 0.0, 1.0))
    lo_tuck = float(np.clip(params[3] * eff_brk, 0.0, 1.55))
    up_lift = float(params[4]) * eff_ex
    lip_flare = float(params[5]) * eff_brk
    corner_y = float(params[6]) * eff_ex
    box_flat = float(np.clip(params[9] * eff_brk, 0.0, 1.4)) if len(params) > 9 else 0.0
    roll_in = float(np.clip(params[10] * eff_brk, 0.0, 1.4)) if len(params) > 10 else 0.0
    trmp_sq = float(np.clip(params[11] * eff_brk, 0.0, 1.4)) if len(params) > 11 else 0.0

    if (
        abs(open_y) < 1e-5 and abs(width_x) < 1e-5 and seal < 1e-5
        and lo_tuck < 1e-5 and abs(up_lift) < 1e-5 and abs(lip_flare) < 1e-5
        and abs(corner_y) < 1e-5 and box_flat < 1e-5 and roll_in < 1e-5 and trmp_sq < 1e-5
    ):
        return base_kps.copy(), base_sc.copy()

    o, x_ax, y_ax, s, _ = G.cranial_frame(base_kps, base_sc)
    uv = G.to_canonical(base_kps, o, x_ax, y_ax, s)
    sc = base_sc.copy()

    mc_x = 0.5 * float(uv[188, 0] + uv[189, 0])
    seam_y = 0.5 * float(uv[206, 1] + uv[207, 1])
    mw = max(0.18, float(abs(uv[189, 0] - uv[188, 0])))
    half_w = 0.5 * mw

    all_lips = list(range(188, 220))
    up_outer = G.GROUPS["upper_outer_lip"]
    lo_outer = G.GROUPS["lower_outer_lip"]
    up_inner = G.GROUPS["upper_inner_lip"]
    lo_inner = G.GROUPS["lower_inner_lip"]
    corners = G.GROUPS["mouth_corners"]

    # Superellipse exponent: lower power (0.34) flattens arches into rectangular teeth bars (SZ/EE/SH)!
    arch_pow = max(0.32, 0.80 - 0.46 * min(1.0, box_flat))

    # 1. Bilabial M/B/P seal + extreme inward lip roll (breaks resting pillowy lips into a tight compressed line!)
    if seal > 1e-5:
        for idx in up_inner + lo_inner:
            # Clamp entire inner lip straight onto flat seam line
            uv[idx, 1] = uv[idx, 1] * (1.0 - seal) + seam_y * seal
        # Collapse outer vermilion tightly INWARD toward seam (classic rolled-in B/P/M animation press!)
        roll_amt = min(0.82, seal * (0.48 + 0.30 * min(1.2, roll_in)))
        for idx in up_outer:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (half_w + 1e-6))
            w_r = roll_amt * (0.65 + 0.35 * math.cos(d * math.pi * 0.45))
            uv[idx, 1] = uv[idx, 1] * (1.0 - w_r) + seam_y * w_r
        for idx in lo_outer:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (half_w + 1e-6))
            w_r = min(0.86, roll_amt * 1.08) * (0.65 + 0.35 * math.cos(d * math.pi * 0.45))
            uv[idx, 1] = uv[idx, 1] * (1.0 - w_r) + seam_y * w_r
        # Slight upward push of the entire pressed lip line + chin bunching
        press_up = 0.022 * seal * min(1.2, roll_in)
        uv[all_lips, 1] -= press_up
        uv[76, 1] -= 0.042 * seal * min(1.2, roll_in)
        uv[77, 1] -= 0.018 * seal

    # 2. Horizontal lip width (extreme narrow pinhole OO / trumpet SH / pursed MBP vs wide SZ / EE!)
    if abs(width_x) > 1e-5:
        sx = float(np.clip(1.0 + 0.68 * width_x, 0.32, 1.56))
        # On wide rectangular SZ / EE, pull outer corners EXTRA far so inner cavity becomes a wide slot
        if width_x > 0.0 and box_flat > 0.2:
            for idx in all_lips:
                dx_n = (float(uv[idx, 0]) - mc_x) / (half_w + 1e-6)
                # Slightly non-linear corner pull stretches sides outward cleanly
                uv[idx, 0] = mc_x + (uv[idx, 0] - mc_x) * (sx + 0.08 * box_flat * (abs(dx_n) ** 1.5))
        else:
            uv[all_lips, 0] = mc_x + (uv[all_lips, 0] - mc_x) * sx
        mw_cur = max(0.08, float(abs(uv[189, 0] - uv[188, 0])))
        half_w = 0.5 * mw_cur

    # 3. Lip flare & boxy trumpet/pinhole pout (SH square trumpet & OO thick everted lips!)
    if abs(lip_flare) > 1e-5 or trmp_sq > 1e-5:
        fl_pow = 0.40 if trmp_sq > 0.4 else 0.75
        for idx in up_outer:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (half_w + 1e-6))
            arc = math.cos(d * math.pi * 0.45) ** fl_pow
            uv[idx, 1] -= lip_flare * 0.058 * arc
            # Square trumpet pushes outer lip edges slightly wider horizontally relative to tight inner pinhole
            if trmp_sq > 0.25:
                uv[idx, 0] += math.copysign(1.0, float(uv[idx, 0]) - mc_x) * trmp_sq * 0.022 * (d ** 0.8)
        for idx in lo_outer:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (half_w + 1e-6))
            arc = math.cos(d * math.pi * 0.45) ** fl_pow
            uv[idx, 1] += lip_flare * 0.068 * arc
            if trmp_sq > 0.25:
                uv[idx, 0] += math.copysign(1.0, float(uv[idx, 0]) - mc_x) * trmp_sq * 0.022 * (d ** 0.8)
        # On tight OO / SH, pull inner corners tighter toward center to form a crisp circle/keyhole
        if trmp_sq > 0.3:
            for idx in (204, 205):
                uv[idx, 0] = mc_x + (uv[idx, 0] - mc_x) * max(0.55, 1.0 - 0.24 * min(1.2, trmp_sq))

    # 4. Corner vertical pull (EE grin lift vs OO/SH/MBP rounding drop)
    if abs(corner_y) > 1e-5:
        for idx in all_lips:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (half_w + 1e-6))
            uv[idx, 1] -= corner_y * 0.090 * (d ** 1.35)

    # 5. Upper lip lift (flat teeth-exposing shelf on SZ/EE/AA, high Cupid arch on FV!)
    if abs(up_lift) > 1e-5:
        up_pow = 0.35 if box_flat > 0.5 else 0.72
        for idx in up_outer:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (half_w + 1e-6))
            arc = math.cos(d * math.pi * 0.44) ** up_pow
            uv[idx, 1] -= up_lift * 0.064 * arc
        for idx in up_inner:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (half_w + 1e-6))
            arc = math.cos(d * math.pi * 0.44) ** up_pow
            uv[idx, 1] -= up_lift * 0.085 * arc
        # Subtle nostril flare / cheek lift on strong SZ / EE / FV sneer-lift
        if up_lift > 0.30:
            uv[G.GROUPS["nose_base"], 1] -= (up_lift - 0.30) * 0.028

    # 6. Jaw & lower-lip opening (flat parallel bar on SZ/EE; deep pear/bell drop on AA!)
    if open_y > 1e-5:
        for idx in lo_inner:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (half_w + 1e-6))
            arc = math.cos(d * math.pi * 0.44) ** arch_pow
            uv[idx, 1] += open_y * 0.34 * arc
        for idx in lo_outer:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (half_w + 1e-6))
            arc = math.cos(d * math.pi * 0.44) ** arch_pow
            uv[idx, 1] += open_y * 0.35 * arc
        # On wide flat SZ/EE, flatten corners open slightly too so the mouth forms a clean bar instead of pointed tips
        if box_flat > 0.55 and open_y < 0.45:
            uv[corners, 1] += open_y * 0.03
        else:
            uv[corners, 1] += open_y * 0.062
        # Coordinated jaw/chin hinge drop (always clears lower outer lip + flare cleanly)
        flare_clear = max(0.0, lip_flare) * 0.062
        uv[76, 1] += open_y * 0.395 + flare_clear
        uv[77, 1] += open_y * 0.385 + flare_clear * 0.85

    # 7. Extreme Labiodental F/V bite-shelf: flatten & tuck lower lip UP under upper teeth,
    #    collapse lower lip vermilion thickness, pull corners slightly down/back, and pinch chin UP!
    if lo_tuck > 1e-5:
        tuck_w = min(1.0, lo_tuck)
        up_in_y = float(uv[206, 1])
        # Lower inner lip flattens cleanly right along the bottom edge of the exposed upper teeth!
        teeth_edge_y = up_in_y + 0.030 * (1.0 - 0.25 * min(1.0, lo_tuck))
        for idx in lo_inner:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (half_w + 1e-6))
            arc = math.cos(d * math.pi * 0.42) ** 0.45  # flat shelf across the front teeth!
            w_t = tuck_w * arc
            uv[idx, 1] = uv[idx, 1] * (1.0 - w_t) + teeth_edge_y * w_t
        # Collapse lower outer lip sharply UPWARD (lip rolls inward under upper teeth -> thin tucked shelf!)
        for idx in lo_outer:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (half_w + 1e-6))
            arc = math.cos(d * math.pi * 0.42) ** 0.45
            w_t = min(0.88, tuck_w * 0.82 * arc)
            target_lo_out = teeth_edge_y + 0.042
            uv[idx, 1] = uv[idx, 1] * (1.0 - w_t) + target_lo_out * w_t
        # Slightly widen lower corners & pull corners gently downward into unmistakable asymmetric-arc D-shape
        for idx in corners:
            uv[idx, 1] += 0.025 * tuck_w
        # Strong upward chin bunching (mentalis muscle under bitten lower lip!)
        uv[76, 1] -= 0.068 * tuck_w
        uv[77, 1] -= 0.030 * tuck_w

    out_k = G.from_canonical(uv, o, x_ax, y_ax, s)
    out_k[:70] = base_kps[:70]
    out_k, sc = G.apply_pupil_mode(out_k, sc, mode=pupil_mode)
    G.sync_coarse_head(out_k, sc)
    return out_k, sc


def plot_lipsync_timeline(
    dominant_vis: list[int],
    energy: np.ndarray,
    tongue_out: np.ndarray,
    tongue_up: np.ndarray,
    fps: float,
    header: str,
    width: int = 620,
    height: int = 164,
) -> torch.Tensor:
    """Render a sleek SYSTMS dark lipsync timeline preview showing viseme strip, speech energy,
    and TH/L tongue activity lanes."""
    W, H = int(width), int(height)
    pad = 8
    img = np.full((H, W, 3), 16, dtype=np.uint8)
    if cv2 is not None:
        cv2.putText(img, header[:78], (pad + 2, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (190, 206, 224), 1, cv2.LINE_AA)

    F = max(1, len(dominant_vis))
    x0, x1 = pad + 56, W - pad
    pw = max(8, x1 - x0)

    # Lane 1: Viseme color blocks (y=24..64)
    vy0, vy1 = 24, 64
    img[vy0:vy1, pad:x1] = (24, 27, 34)
    if cv2 is not None:
        cv2.putText(img, "viseme", (pad + 4, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 210, 224), 1, cv2.LINE_AA)

    for px in range(pw):
        fi = min(F - 1, int(px * F / pw))
        vname = VISEMES[dominant_vis[fi]]
        img[vy0 + 2:vy1 - 2, x0 + px] = VISEME_COLORS[vname]

    # Annotate contiguous non-REST viseme blocks if wide enough
    if cv2 is not None:
        run_s = 0
        for fi in range(1, F + 1):
            if fi == F or dominant_vis[fi] != dominant_vis[run_s]:
                v_i = dominant_vis[run_s]
                if v_i != 0:
                    bx0 = x0 + int(run_s * pw / F)
                    bx1 = x0 + int(fi * pw / F)
                    if bx1 - bx0 >= 16:
                        cv2.putText(img, VISEMES[v_i][:3], (bx0 + 2, vy1 - 14),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.31, (14, 16, 20), 1, cv2.LINE_AA)
                run_s = fi

    # Lane 2: Speech energy curve (y=70..108)
    ey0, ey1 = 70, 108
    img[ey0:ey1, pad:x1] = (24, 27, 34)
    if cv2 is not None:
        cv2.putText(img, "voice", (pad + 4, 93), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (146, 200, 46), 1, cv2.LINE_AA)
    xs = np.linspace(0, max(0, F - 1), pw)
    e_s = np.clip(np.interp(xs, np.arange(F, dtype=np.float64), energy), 0.0, 1.0)
    for px in range(pw):
        py = int(round(ey1 - 3 - e_s[px] * (ey1 - ey0 - 6)))
        img[py:ey1 - 2, x0 + px] = (48, 66, 18)
        img[max(ey0, py - 1):min(ey1, py + 1), x0 + px] = (146, 200, 46)

    # Lane 3: Tongue TH (pink) & L (violet) lane (y=114..152)
    ty0, ty1 = 114, 152
    img[ty0:ty1, pad:x1] = (24, 27, 34)
    if cv2 is not None:
        cv2.putText(img, "TH / L", (pad + 4, 137), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (236, 98, 168), 1, cv2.LINE_AA)
    to_s = np.clip(np.interp(xs, np.arange(F, dtype=np.float64), tongue_out), 0.0, 1.0)
    tu_s = np.clip(np.interp(xs, np.arange(F, dtype=np.float64), tongue_up), 0.0, 1.0)
    for px in range(pw):
        if to_s[px] > 0.02:
            py = int(round(ty1 - 3 - to_s[px] * (ty1 - ty0 - 6)))
            img[py:ty1 - 2, x0 + px] = (92, 34, 64)
            img[max(ty0, py - 1):min(ty1, py + 1), x0 + px] = (236, 98, 168)
        if tu_s[px] > 0.02:
            py = int(round(ty1 - 3 - tu_s[px] * (ty1 - ty0 - 6)))
            img[max(ty0, py - 1):min(ty1, py + 1), x0 + px] = (194, 114, 238)

    # 1-second grid markers
    if fps > 0 and F > 1:
        t_tick = float(fps)
        while t_tick < F - 1:
            gx = x0 + int(round((t_tick / max(1, F - 1)) * (pw - 1)))
            if x0 <= gx < x1:
                img[vy0:ty1, gx] = np.clip(img[vy0:ty1, gx].astype(np.int32) + 22, 0, 255).astype(np.uint8)
            t_tick += float(fps)

    return torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)


def _extract_acoustic_formant_probs(
    x16k: np.ndarray,
    silence_threshold: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute 50 Hz soft viseme likelihoods [T, 13] and vocal RMS energy [T] via STFT formants
    (zero-download CPU fallback for forced_align when engine='acoustic_formant')."""
    weights, energy, _, step_s = _extract_visemes_acoustic_formant(x16k, silence_threshold)
    # Soften sharp hard assignments slightly so forced alignment gets smooth gradients
    vis_probs = np.clip(weights * 0.85 + 0.012, 0.0, 1.0)
    vis_probs /= np.maximum(1e-9, vis_probs.sum(axis=1, keepdims=True))
    return vis_probs, energy, step_s


def _audio_to_mono_and_sr(audio: dict[str, Any]) -> tuple[np.ndarray, torch.Tensor, int]:
    """Validate a ComfyUI AUDIO dict and return (mono_np, normalized_3d_waveform_cpu, sample_rate)."""
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("audio must be a ComfyUI AUDIO dict with 'waveform' and 'sample_rate'")
    wf = audio["waveform"]
    sr = max(8000, int(audio["sample_rate"]))
    if not torch.is_tensor(wf):
        wf = torch.as_tensor(wf, dtype=torch.float32)
    wf = wf.detach().cpu().float()
    if wf.ndim == 1:
        wf3 = wf.view(1, 1, -1)
    elif wf.ndim == 2:
        wf3 = wf.unsqueeze(0)
    elif wf.ndim == 3:
        wf3 = wf
    else:
        wf3 = wf.reshape(1, 1, -1)
    mono = wf3[0].mean(dim=0).numpy().astype(np.float32, copy=False)
    return mono, wf3, sr


def slice_comfy_audio(
    audio: dict[str, Any],
    fps: float = 16.0,
    total_frames: int = 0,
    audio_offset_sec: float = 0.0,
) -> tuple[dict[str, Any], np.ndarray, int, int, float, float]:
    """Slice a ComfyUI AUDIO clip to [audio_offset_sec .. audio_offset_sec + F/fps] so 0.00s == Frame 0.
    Returns (audio_clip_dict, mono_clip_np, sr, F, target_dur_s, actual_clip_s)."""
    mono, wf3, sr = _audio_to_mono_and_sr(audio)
    fps_f = max(1.0, float(fps))
    frame_dt = 1.0 / fps_f
    total_dur_s = mono.size / float(sr)
    off_s = max(0.0, float(audio_offset_sec))
    rem_dur_s = max(0.0, total_dur_s - off_s)
    F = int(total_frames) if int(total_frames) > 0 else max(1, int(round(rem_dur_s * fps_f)))
    target_dur_s = F * frame_dt

    n_samples = wf3.shape[-1]
    s0 = min(n_samples, max(0, int(round(off_s * sr))))
    s1 = min(n_samples, max(s0, int(round((off_s + target_dur_s) * sr))))
    if s1 > s0:
        sliced = wf3[:, :, s0:s1].clone()
        mono_clip = mono[s0:s1].copy()
        actual_clip_s = (s1 - s0) / float(sr)
    else:
        pad_n = max(160, int(round(frame_dt * sr)))
        sliced = torch.zeros((wf3.shape[0], wf3.shape[1], pad_n), dtype=torch.float32)
        mono_clip = np.zeros((pad_n,), dtype=np.float32)
        actual_clip_s = pad_n / float(sr)

    audio_clip = {"waveform": sliced, "sample_rate": sr}
    return audio_clip, mono_clip, sr, F, target_dur_s, actual_clip_s


def _detect_speech_bursts(
    energy: np.ndarray,
    step_s: float,
    silence_threshold: float,
    merge_gap_ms: float = 80.0,
) -> list[dict[str, Any]]:
    """Detect waveform-locked speech energy bursts, syllable peaks, and internal stop valleys."""
    T = int(energy.size)
    if T == 0:
        return []
    sil_gate = max(0.015, float(silence_threshold))
    active = energy >= sil_gate
    runs: list[list[int]] = []
    in_run = False
    start = 0
    for i in range(T):
        if active[i] and not in_run:
            start = i
            in_run = True
        elif not active[i] and in_run:
            runs.append([start, i])
            in_run = False
    if in_run:
        runs.append([start, T])

    if not runs:
        return []

    merge_steps = max(1, int(round((float(merge_gap_ms) / 1000.0) / max(1e-6, step_s))))
    merged: list[list[int]] = [runs[0]]
    for a, b in runs[1:]:
        if a - merged[-1][1] <= merge_steps:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    bursts: list[dict[str, Any]] = []
    min_peak_sep = max(3, int(round(0.08 / max(1e-6, step_s))))
    for a, b in merged:
        dur_s = (b - a) * step_s
        if dur_s < 0.03 and len(merged) > 1:
            continue
        seg = energy[a:b]
        peak_e = float(np.max(seg)) if seg.size > 0 else 0.0

        # Local syllable energy peaks inside this burst
        cand_peaks: list[tuple[int, float]] = []
        for k in range(a, b):
            v = float(energy[k])
            if v < max(sil_gate * 1.4, 0.18):
                continue
            left = float(energy[k - 1]) if k > a else -1.0
            right = float(energy[k + 1]) if k + 1 < b else -1.0
            if v >= left and v >= right:
                cand_peaks.append((k, v))
        # Non-maximum suppression within min_peak_sep
        peaks: list[int] = []
        for k, v in sorted(cand_peaks, key=lambda kv: -kv[1]):
            if all(abs(k - pk) >= min_peak_sep for pk in peaks):
                peaks.append(k)
        peaks.sort()
        peaks = peaks[:16]

        # Local stop-closure / syllable valleys between peaks
        valleys: list[int] = []
        for pi in range(len(peaks) - 1):
            p0, p1 = peaks[pi], peaks[pi + 1]
            if p1 - p0 < 3:
                continue
            sub = energy[p0 + 1:p1]
            v_rel = int(np.argmin(sub))
            v_idx = p0 + 1 + v_rel
            ref_hi = min(float(energy[p0]), float(energy[p1]))
            if float(energy[v_idx]) <= ref_hi * 0.55:
                valleys.append(v_idx)

        entry: dict[str, Any] = {
            "t0": round(a * step_s, 3),
            "t1": round(b * step_s, 3),
            "peak_e": round(min(1.0, peak_e), 2),
        }
        if peaks:
            entry["peak_t"] = [round((k + 0.5) * step_s, 3) for k in peaks]
        if valleys:
            entry["valley_t"] = [round((k + 0.5) * step_s, 3) for k in valleys]
        bursts.append(entry)
    return bursts


def build_lipsync_llm_brief(
    audio: dict[str, Any],
    fps: float = 16.0,
    total_frames: int = 0,
    audio_offset_sec: float = 0.0,
    draft_mode: str = "wav2vec_and_energy",
    user_instructions: str = "",
    lyrics: str = "",
    silence_threshold: float = 0.05,
    burst_merge_ms: float = 80.0,
    draft_engine: str = "wav2vec2_ipa_onnx",
) -> tuple[dict[str, Any], str, str, torch.Tensor, dict[str, Any]]:
    """Slice audio to frame-0-aligned clip, optionally extract acoustic anchors / Wav2Vec draft,
    and assemble a self-contained multimodal LLM briefing prompt (for ComfyUI Google Gemini node)."""
    C.check_choice(draft_mode, BRIEF_DRAFT_MODES, "draft_mode")
    C.check_choice(draft_engine, LIPSYNC_ENGINES, "draft_engine")

    audio_clip, mono_clip, sr, F, target_dur_s, actual_clip_s = slice_comfy_audio(
        audio=audio,
        fps=fps,
        total_frames=total_frames,
        audio_offset_sec=audio_offset_sec,
    )
    fps_f = max(1.0, float(fps))
    clip_dur_s = min(target_dur_s, actual_clip_s) if actual_clip_s > 0 else target_dur_s
    x16k = _resample_to_16k(mono_clip, sr)

    bursts: list[dict[str, Any]] = []
    draft_events: list[dict[str, Any]] = []
    dominant_vis = [0] * F
    eng_f = np.zeros((F,), dtype=np.float64)
    th_f = np.zeros((F,), dtype=np.float64)
    l_f = np.zeros((F,), dtype=np.float64)

    if draft_mode == "wav2vec_and_energy":
        if draft_engine == "wav2vec2_ipa_onnx":
            probs, vis_probs, blank_mass, energy_50, id2tok, tok_primary, tok_glide, _, step_s = _run_wav2vec2_50hz(x16k)
            raw_ev = _decode_wav2vec2_raw_events(
                probs, vis_probs, blank_mass, energy_50, id2tok, tok_primary, tok_glide, silence_threshold,
            )
            for step_i, v_idx, _, conf, raw_tok in raw_ev:
                t_s = (step_i + 0.5) * step_s
                if t_s <= clip_dur_s + 0.05:
                    draft_events.append({
                        "t": round(t_s, 3),
                        "v": VISEMES[v_idx],
                        "ipa": str(raw_tok),
                        "conf": round(float(conf), 2),
                    })
            vis_50, eng_50_c, _ = _reconstruct_wav2vec2_weights(
                raw_ev, energy_50, vis_probs.shape[0], step_s, silence_threshold,
            )
            energy_for_bursts = energy_50
        else:
            vis_50, eng_50_c, ev_log, step_s = _extract_visemes_acoustic_formant(x16k, silence_threshold)
            energy_for_bursts = eng_50_c
            for t_s, vname, raw_tok in ev_log:
                if t_s <= clip_dur_s + 0.05:
                    draft_events.append({"t": round(float(t_s), 3), "v": vname, "ipa": raw_tok, "conf": 0.5})
        bursts = _detect_speech_bursts(energy_for_bursts, step_s, silence_threshold, merge_gap_ms=burst_merge_ms)
        # Render draft preview onto video frame grid
        n_steps = vis_50.shape[0]
        if n_steps > 0:
            t_steps = (np.arange(n_steps, dtype=np.float64) + 0.5) * step_s
            th_i, l_i = VISEME_TO_IDX["TH"], VISEME_TO_IDX["L"]
            for fi in range(F):
                tq = (fi + 0.5) / fps_f
                idx = int(np.clip(np.searchsorted(t_steps, tq), 0, n_steps - 1))
                dominant_vis[fi] = int(np.argmax(vis_50[idx]))
                eng_f[fi] = float(np.clip(eng_50_c[idx], 0.0, 1.0))
                th_f[fi] = float(vis_50[idx, th_i])
                l_f[fi] = float(vis_50[idx, l_i])

    elif draft_mode == "energy_anchors_only":
        step_s = 0.02
        n_steps = max(1, int(round(max(0.02, actual_clip_s) / step_s)))
        energy_50 = _compute_50hz_rms(x16k, n_steps, step_s)
        bursts = _detect_speech_bursts(energy_50, step_s, silence_threshold, merge_gap_ms=burst_merge_ms)
        aa_i = VISEME_TO_IDX["AA"]
        sil_gate = max(0.015, float(silence_threshold))
        for fi in range(F):
            idx = min(n_steps - 1, int(round(((fi + 0.5) / fps_f) / step_s)))
            e_val = float(np.clip(energy_50[idx], 0.0, 1.0))
            eng_f[fi] = e_val
            dominant_vis[fi] = aa_i if energy_50[idx] >= sil_gate else 0

    draft_payload: dict[str, Any] = {
        "clip_duration_s": round(clip_dur_s, 3),
        "fps": round(fps_f, 3),
        "total_frames": F,
        "draft_mode": draft_mode,
    }
    if draft_mode != "audio_only":
        draft_payload["speech_bursts"] = bursts
    if draft_mode == "wav2vec_and_energy":
        draft_payload["wav2vec_draft"] = draft_events
    draft_json = json.dumps(draft_payload, ensure_ascii=False, separators=(",", ":"))

    legend_lines = "\n".join(f"- {code}: {desc}" for code, desc in VISEME_LEGEND)
    user_dir = str(user_instructions or "").strip()
    lyrics_clean = str(lyrics or "").strip()

    prompt_parts = [
        (
            f"You are a senior facial lipsync animator producing a frame-accurate viseme script "
            f"for the attached {clip_dur_s:.3f}-second audio clip ({F} frames at {fps_f:g} fps). "
            f"All timestamps MUST be in seconds from 0.000 to {clip_dur_s:.3f}, measured from the exact "
            f"start of the attached audio clip."
        ),
        "ALLOWED VISEME CODES (use ONLY these exact uppercase codes):\n" + legend_lines,
        (
            "ANIMATION & ARTICULATION RULES:\n"
            "- Listen carefully to the actual spoken/rapped/sung words and generate the mouth shapes "
            "an animator would draw for what is truly pronounced (including slang, fast cadences, and accents).\n"
            "- Always include a crisp 0.05-0.10s MBP closure right at/before every audible M, B, or P.\n"
            "- Split audible diphthongs into two entries: e.g. 'my/eye' -> AA then EE; 'boy' -> OH then EE; "
            "'now/out' -> AA then OO; 'go/no' -> OH then OO; 'say/day' -> EH then EE.\n"
            "- Use L strictly for true L sounds (tongue up); use OH for R sounds.\n"
            "- Use TH whenever the tongue visibly meets the teeth ('the', 'this', 'that', 'think').\n"
            "- Do not over-stuff silent/swallowed letters on rapid delivery; animate clear, readable shapes.\n"
            "- Keep all entries chronologically ordered, non-overlapping (t0 < t1), and within [0.000, "
            f"{clip_dur_s:.3f}]. Any gap between entries automatically settles to closed REST."
        ),
    ]

    if user_dir:
        prompt_parts.append(
            "USER DIRECTION (STRICT — MUST FOLLOW):\n"
            f"{user_dir}\n"
            "Any voices, ad-libs, backing vocals, hype shouts, or sounds excluded by this instruction "
            "MUST be omitted from \"words\" and listed in \"ignored\" instead so the mouth stays completely shut."
        )
    else:
        prompt_parts.append(
            "SPEAKER FOCUS:\n"
            "Animate only the primary lead voice. Put any background noise, instrument bleed, or "
            "secondary ad-libs into \"ignored\" and omit them from \"words\"."
        )

    if lyrics_clean:
        prompt_parts.append(
            "REFERENCE LYRICS / TRANSCRIPT (use to clarify hard-to-hear words, but animate ONLY what "
            "is actually spoken inside this clip window and follow the real audio timing):\n"
            f"{lyrics_clean}"
        )

    if draft_mode == "wav2vec_and_energy":
        prompt_parts.append(
            "ACOUSTIC TIMING SCAFFOLD (measured directly from the waveform at 20 ms resolution):\n"
            "- `speech_bursts` gives physically exact start/end (`t0`/`t1`), syllable energy peaks (`peak_t`), "
            "and stop-closure dips (`valley_t`). Trust these timestamps for WHEN sound occurs!\n"
            "- `wav2vec_draft` gives a rough automatic phoneme guess that frequently mishears rap, accents, "
            "and fast consonants, and cannot separate lead vocals from ad-libs. Use the audio to identify "
            "the real words, fix wrong viseme labels, and DELETE any bursts/events from ignored voices.\n"
            f"ACOUSTIC_DRAFT_JSON:\n{draft_json}"
        )
    elif draft_mode == "energy_anchors_only":
        prompt_parts.append(
            "ACOUSTIC ENERGY ANCHORS (measured directly from the waveform at 20 ms resolution):\n"
            "- `speech_bursts` gives physically exact start/end (`t0`/`t1`), syllable energy peaks (`peak_t`), "
            "and stop-closure dips (`valley_t`). Snap your heard words and visemes onto these real timestamps, "
            "and move any bursts belonging to ignored voices/ad-libs into \"ignored\".\n"
            f"ACOUSTIC_ANCHORS_JSON:\n{draft_json}"
        )

    prompt_parts.append(
        "OUTPUT FORMAT — return ONLY valid JSON (no markdown code fences, no commentary before or after):\n"
        "{\n"
        '  "words": [\n'
        '    {"w": "bad", "t0": 0.12, "t1": 0.36, "e": 0.95, "seq": [["MBP", 0.12, 0.18], ["AA", 0.18, 0.30], ["TDN", 0.30, 0.36]]},\n'
        '    {"w": "boi", "t0": 0.36, "t1": 0.64, "e": 1.00, "seq": [["MBP", 0.36, 0.43], ["OH", 0.43, 0.54], ["EE", 0.54, 0.64]]}\n'
        "  ],\n"
        '  "ignored": [\n'
        '    {"w": "yeah (ad-lib)", "t0": 1.82, "t1": 2.15}\n'
        "  ]\n"
        "}\n"
        'Field notes: "e" is vocal loudness/emphasis (0.25 quiet/whisper .. 1.0 full voice). '
        'If there is no speech to animate, return {"words": [], "ignored": []}.'
    )

    prompt = "\n\n".join(prompt_parts)
    hdr = f"brief:{draft_mode} | {clip_dur_s:.2f}s ({F}f @ {fps_f:g}fps) | {len(bursts)} bursts | {len(draft_events)} draft"
    preview = plot_lipsync_timeline(dominant_vis, eng_f, th_f, l_f, fps_f, hdr)
    stats = {
        "clip_s": round(clip_dur_s, 3),
        "frames": F,
        "fps": fps_f,
        "mode": draft_mode,
        "bursts": len(bursts),
        "draft_events": len(draft_events),
        "prompt_chars": len(prompt),
        "has_instructions": bool(user_dir),
        "has_lyrics": bool(lyrics_clean),
    }
    return audio_clip, prompt, draft_json, preview, stats


def normalize_viseme_label(raw: Any) -> str:
    """Normalize an LLM-provided viseme string (or ARPAbet/IPA slip) into one of the 13 VISEMES."""
    if raw is None:
        return "REST"
    s = str(raw).strip()
    if not s:
        return "REST"
    up = re.sub(r"[^A-Za-z_]", "", s).upper()
    if up in VISEME_TO_IDX:
        return up
    if up in _VISEME_ALIASES:
        return _VISEME_ALIASES[up]
    # Fallback to IPA mapper (handles e.g. 'θ', 'ʃ', 'aɪ')
    p_vis, _ = ipa_to_viseme(s)
    return p_vis


def _extract_json_blob(text: str) -> Any:
    """Tolerantly extract and parse a JSON object or array from raw LLM text (strips fences/prose)."""
    s = str(text or "").strip()
    if not s:
        raise ValueError("viseme_json is empty")

    # Strip markdown ```json ... ``` code fences if present
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", s, flags=re.IGNORECASE)
    candidates: list[str] = []
    if fence:
        candidates.append(fence.group(1).strip())
    candidates.append(s)

    # Also locate outermost balanced {...} or [...] inside prose
    for start_ch, end_ch in (("{", "}"), ("[", "]")):
        idx0 = s.find(start_ch)
        if idx0 >= 0:
            depth = 0
            in_str = False
            esc = False
            for idx in range(idx0, len(s)):
                ch = s[idx]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == start_ch:
                        depth += 1
                    elif ch == end_ch:
                        depth -= 1
                        if depth == 0:
                            candidates.append(s[idx0:idx + 1])
                            break

    last_err: Exception | None = None
    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        try:
            return json.loads(cand)
        except json.JSONDecodeError as exc:
            last_err = exc
            # Retry after removing minor trailing commas before } or ]
            cleaned = re.sub(r",\s*([}\]])", r"\1", cand)
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError as exc2:
                last_err = exc2
    raise ValueError(f"Could not parse viseme_json as valid JSON ({last_err})")


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        v = float(val)
        return v if math.isfinite(v) else default
    s = str(val).strip().lower().rstrip("s")
    if ":" in s:
        parts = s.split(":")
        try:
            if len(parts) == 2:
                return float(parts[0]) * 60.0 + float(parts[1])
            if len(parts) == 3:
                return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        except ValueError:
            return default
    try:
        v = float(s)
        return v if math.isfinite(v) else default
    except ValueError:
        return default


def parse_viseme_json(raw_text: str, clip_dur_s: float) -> dict[str, Any]:
    """Parse LLM viseme JSON into normalized, sorted, non-overlapping clip-relative viseme events
    plus optional ignored (ad-lib) regions."""
    data = _extract_json_blob(raw_text)
    max_t = max(0.05, float(clip_dur_s) + 0.50)
    warnings: list[str] = []
    raw_events: list[dict[str, Any]] = []
    ignored: list[tuple[float, float, str]] = []

    def _add_ev(v_raw: Any, t0: float | None, t1: float | None, energy: float, word: str) -> None:
        vname = normalize_viseme_label(v_raw)
        v_idx = VISEME_TO_IDX.get(vname, 0)
        if v_idx == 0:
            return
        if t0 is None:
            return
        a = max(0.0, min(max_t, float(t0)))
        default_dur = 0.10 if v_idx in VOWEL_INDICES else 0.06
        b = max(0.0, min(max_t, float(t1))) if t1 is not None else min(max_t, a + default_dur)
        if b <= a + 1e-4:
            b = min(max_t, a + default_dur)
        raw_events.append({
            "vis_idx": v_idx,
            "vis": vname,
            "t0": a,
            "t1": b,
            "energy": float(np.clip(energy, 0.15, 1.25)),
            "word": word,
        })

    def _parse_seq_item(item: Any, word: str, word_e: float) -> tuple[bool, tuple[str, float | None, float | None, float] | None]:
        if isinstance(item, str):
            return False, (item, None, None, word_e)
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            # Support ["MBP", t0, t1, (e)] OR [t0, t1, "MBP"]
            if isinstance(item[0], str):
                v_raw = item[0]
                t0 = _safe_float(item[1])
                t1 = _safe_float(item[2]) if len(item) >= 3 else None
                ev_e = _safe_float(item[3], word_e) if len(item) >= 4 else word_e
            elif len(item) >= 3 and isinstance(item[2], str):
                t0 = _safe_float(item[0])
                t1 = _safe_float(item[1])
                v_raw = item[2]
                ev_e = _safe_float(item[3], word_e) if len(item) >= 4 else word_e
            else:
                return True, None
            return True, (v_raw, t0, t1, float(ev_e if ev_e is not None else word_e))
        if isinstance(item, dict):
            v_raw = item.get("v", item.get("viseme", item.get("vis", item.get("code", item.get("label")))))
            t0 = _safe_float(item.get("t0", item.get("start", item.get("t_start", item.get("t")))))
            t1 = _safe_float(item.get("t1", item.get("end", item.get("t_end"))))
            if t1 is None and t0 is not None:
                dur = _safe_float(item.get("dur", item.get("duration")))
                if dur is not None and dur > 0:
                    t1 = t0 + dur
            ev_e = _safe_float(item.get("e", item.get("energy", item.get("intensity"))), word_e)
            return (t0 is not None), (str(v_raw or ""), t0, t1, float(ev_e if ev_e is not None else word_e))
        return True, None

    if isinstance(data, dict):
        # Parse ignored regions (ad-libs / backing vocals)
        ign_list = data.get("ignored", data.get("excluded", []))
        if isinstance(ign_list, list):
            for ig in ign_list:
                if isinstance(ig, dict):
                    it0 = _safe_float(ig.get("t0", ig.get("start", ig.get("t_start", ig.get("t")))))
                    it1 = _safe_float(ig.get("t1", ig.get("end", ig.get("t_end"))))
                    lbl = str(ig.get("w", ig.get("word", ig.get("label", "ignored")))).strip() or "ignored"
                    if it0 is not None:
                        ia = max(0.0, min(max_t, it0))
                        ib = max(ia + 0.04, min(max_t, it1 if it1 is not None else ia + 0.15))
                        ignored.append((ia, ib, lbl))

        words_list = data.get("words", data.get("segments", data.get("lines")))
        if isinstance(words_list, list):
            for w_obj in words_list:
                if not isinstance(w_obj, dict):
                    continue
                word = str(w_obj.get("w", w_obj.get("word", w_obj.get("text", "")))).strip()
                wt0 = _safe_float(w_obj.get("t0", w_obj.get("start", w_obj.get("t_start"))))
                wt1 = _safe_float(w_obj.get("t1", w_obj.get("end", w_obj.get("t_end"))))
                we = float(_safe_float(w_obj.get("e", w_obj.get("energy", w_obj.get("intensity"))), 1.0) or 1.0)
                seq_list = w_obj.get("seq", w_obj.get("visemes", w_obj.get("phonemes")))
                if isinstance(seq_list, list) and seq_list:
                    # Check if items carry explicit timestamps or are bare viseme names
                    parsed_items = [_parse_seq_item(it, word, we) for it in seq_list]
                    has_any_ts = any(has_t for has_t, val in parsed_items if val is not None)
                    if has_any_ts:
                        for _, val in parsed_items:
                            if val is None:
                                continue
                            _add_ev(val[0], val[1], val[2], val[3], word)
                    elif wt0 is not None and wt1 is not None and wt1 > wt0:
                        # Proportionally allocate bare viseme sequence across word [wt0, wt1]
                        codes = [normalize_viseme_label(val[0]) for _, val in parsed_items if val is not None]
                        codes = [c for c in codes if c != "REST"]
                        if codes:
                            wts = [2.2 if VISEME_TO_IDX[c] in VOWEL_INDICES else 1.0 for c in codes]
                            tot_w = sum(wts)
                            cur = wt0
                            for c, ww in zip(codes, wts):
                                nxt = cur + (wt1 - wt0) * (ww / tot_w)
                                _add_ev(c, cur, nxt, we, word)
                                cur = nxt
                elif "v" in w_obj or "viseme" in w_obj:
                    _add_ev(w_obj.get("v", w_obj.get("viseme")), wt0, wt1, we, word)

        # Flat events fallback inside dict
        if not raw_events:
            flat = data.get("events", data.get("visemes", data.get("phonemes")))
            if isinstance(flat, list):
                for it in flat:
                    _, val = _parse_seq_item(it, "", 1.0)
                    if val is not None:
                        w_lbl = str(it.get("w", it.get("word", ""))) if isinstance(it, dict) else ""
                        _add_ev(val[0], val[1], val[2], val[3], w_lbl)
    elif isinstance(data, list):
        for it in data:
            _, val = _parse_seq_item(it, "", 1.0)
            if val is not None:
                w_lbl = str(it.get("w", it.get("word", ""))) if isinstance(it, dict) else ""
                _add_ev(val[0], val[1], val[2], val[3], w_lbl)
    else:
        raise ValueError("viseme_json root must be a JSON object or array")

    # Sort chronologically and resolve minor overlaps cleanly
    raw_events.sort(key=lambda e: (e["t0"], e["t1"]))
    cleaned: list[dict[str, Any]] = []
    for ev in raw_events:
        if cleaned:
            prev = cleaned[-1]
            if ev["t0"] < prev["t1"]:
                if ev["t0"] > prev["t0"] + 0.015:
                    prev["t1"] = ev["t0"]
                else:
                    ev["t0"] = prev["t1"]
                    if ev["t1"] <= ev["t0"] + 0.01:
                        ev["t1"] = min(max_t, ev["t0"] + 0.04)
        if ev["t1"] > ev["t0"] + 1e-4:
            cleaned.append(ev)

    return {
        "events": cleaned,
        "ignored": ignored,
        "warnings": warnings,
    }


def _align_llm_events_viterbi(
    parsed: dict[str, Any],
    vis_probs: np.ndarray,
    energy: np.ndarray,
    step_s: float,
    actual_buf_start_s: float,
    off_s: float,
    silence_threshold: float,
    align_window_ms: float = 160.0,
) -> list[dict[str, Any]]:
    """Constrained monotonic Viterbi forced alignment: preserves 100% of Gemini's viseme sequence
    and ignored ad-lib exclusions while locking every boundary to the 50 Hz acoustic probabilities
    and RMS energy valleys within +/- align_window_ms."""
    events_in = parsed.get("events", [])
    if not events_in:
        return []
    T = int(vis_probs.shape[0])
    if T < 3:
        return [
            {**ev, "t0_abs": off_s + ev["t0"], "t1_abs": off_s + ev["t1"]}
            for ev in events_in
        ]

    max_shift_s = max(0.03, float(align_window_ms) / 1000.0)
    sil_gate = max(0.015, float(silence_threshold))
    t_steps = actual_buf_start_s + (np.arange(T, dtype=np.float64) + 0.5) * step_s
    buf_end_s = actual_buf_start_s + T * step_s

    # Convert to absolute audio timestamps
    abs_events = [
        {**ev, "t0_abs": off_s + ev["t0"], "t1_abs": off_s + ev["t1"]}
        for ev in events_in
    ]

    # Mark ignored (ad-lib) steps so aligned phrases never drift into excluded voices
    ignored_mask = np.zeros((T,), dtype=bool)
    for it0, it1, _ in parsed.get("ignored", []):
        ia, ib = off_s + it0, off_s + it1
        ignored_mask |= (t_steps >= ia) & (t_steps <= ib)

    # Precompute 50 Hz acoustic log-affinity [T, 13]
    burst_rise = np.zeros((T,), dtype=np.float64)
    for t in range(T - 1):
        hi_next = float(np.max(energy[t + 1:min(T, t + 4)]))
        burst_rise[t] = max(0.0, hi_next - float(energy[t]))
    valley_score = np.clip(burst_rise * 1.4, 0.0, 0.85) * np.clip(1.2 - energy, 0.15, 1.0)

    vowel_cols = sorted(VOWEL_INDICES)
    fric_cols = [VISEME_TO_IDX[v] for v in ("FV", "TH", "SH", "SZ")]
    vowel_mass = vis_probs[:, vowel_cols].sum(axis=1)
    fric_mass = vis_probs[:, fric_cols].sum(axis=1)
    e_voice = np.clip((energy - sil_gate * 0.50) / max(0.08, sil_gate * 3.5), 0.02, 1.0)
    e_act = np.clip((energy - sil_gate * 0.35) / max(0.06, sil_gate * 2.5), 0.05, 1.0)

    ac = np.full((T, len(VISEMES)), 0.05, dtype=np.float64)
    ac[:, 0] = np.clip(1.0 - energy / max(0.06, sil_gate * 2.5), 0.01, 1.0) * (0.45 + 0.55 * vis_probs[:, 0])
    mbp_i = VISEME_TO_IDX["MBP"]
    tdn_i = VISEME_TO_IDX["TDN"]
    ac[:, mbp_i] = 0.04 + 0.85 * vis_probs[:, mbp_i] + 0.45 * valley_score + 0.20 * vis_probs[:, tdn_i]
    for vi in vowel_cols:
        ac[:, vi] = 0.02 + e_voice * (0.35 + 0.65 * vis_probs[:, vi] + 0.25 * vowel_mass)
    for vi in CONTINUANT_INDICES:
        ac[:, vi] = 0.03 + e_act * (0.25 + 0.70 * vis_probs[:, vi] + 0.20 * fric_mass)
    ac[:, tdn_i] = 0.04 + e_act * (0.25 + 0.65 * vis_probs[:, tdn_i] + 0.20 * valley_score)
    log_ac = np.log(np.clip(ac, 1e-4, 10.0))

    # Group events into contiguous speech phrases (gap <= 0.18s)
    phrases: list[list[dict[str, Any]]] = [[abs_events[0]]]
    for ev in abs_events[1:]:
        if ev["t0_abs"] - phrases[-1][-1]["t1_abs"] <= 0.18:
            phrases[-1].append(ev)
        else:
            phrases.append([ev])

    aligned_out: list[dict[str, Any]] = []
    n_ph = len(phrases)
    for pi, ph in enumerate(phrases):
        p_t0 = ph[0]["t0_abs"]
        p_t1 = ph[-1]["t1_abs"]
        win_t0 = max(actual_buf_start_s, p_t0 - max_shift_s)
        win_t1 = min(buf_end_s, p_t1 + max_shift_s)
        if pi > 0:
            prev_end = phrases[pi - 1][-1]["t1_abs"]
            win_t0 = max(win_t0, 0.5 * (prev_end + p_t0))
        if pi + 1 < n_ph:
            next_start = phrases[pi + 1][0]["t0_abs"]
            win_t1 = min(win_t1, 0.5 * (p_t1 + next_start))

        i0 = int(np.searchsorted(t_steps, win_t0, side="left"))
        i1 = int(np.searchsorted(t_steps, win_t1, side="right"))
        i0 = max(0, min(T - 1, i0))
        i1 = max(i0, min(T, i1))
        Tw = i1 - i0
        if Tw < len(ph) + 1:
            aligned_out.extend(ph)
            continue

        # Build monotonic HMM states: [REST_pre, ev_0, (opt REST), ev_1, ..., REST_post]
        states: list[dict[str, Any]] = [{"vis_idx": 0, "optional": False, "ev_idx": -1, "t0": win_t0, "t1": p_t0}]
        for ei, ev in enumerate(ph):
            if ei > 0 and (ev["t0_abs"] - ph[ei - 1]["t1_abs"]) >= 0.06:
                states.append({
                    "vis_idx": 0, "optional": True, "ev_idx": -1,
                    "t0": ph[ei - 1]["t1_abs"], "t1": ev["t0_abs"],
                })
            states.append({
                "vis_idx": ev["vis_idx"], "optional": False, "ev_idx": ei,
                "t0": ev["t0_abs"], "t1": ev["t1_abs"],
            })
        states.append({"vis_idx": 0, "optional": False, "ev_idx": -1, "t0": p_t1, "t1": win_t1})
        S = len(states)

        # Build emission score matrix [Tw, S]
        t_win = t_steps[i0:i1]
        ign_win = ignored_mask[i0:i1]
        sigma = max(0.05, 0.45 * max_shift_s)
        emit = np.full((Tw, S), -1e9, dtype=np.float64)
        for s_i, st in enumerate(states):
            vi = st["vis_idx"]
            sc_col = log_ac[i0:i1, vi].copy()
            if st["ev_idx"] >= 0:
                # Distance outside Gemini's [t0, t1] span (0 inside span)
                dist = np.maximum(0.0, np.maximum(st["t0"] - t_win, t_win - st["t1"]))
                sc_col -= 0.5 * ((dist / sigma) ** 2)
                sc_col[dist > max_shift_s] -= 20.0
                sc_col[ign_win] -= 12.0
            else:
                sc_col += 0.15
            emit[:, s_i] = sc_col

        # Monotonic Viterbi DP
        NEG_INF = -1e15
        dp = np.full((Tw, S), NEG_INF, dtype=np.float64)
        back = np.full((Tw, S), -1, dtype=np.int32)
        dp[0, 0] = emit[0, 0]
        if S > 1:
            dp[0, 1] = emit[0, 1]

        for t in range(1, Tw):
            prev_dp = dp[t - 1]
            for s_i in range(S):
                best_val = prev_dp[s_i]
                best_p = s_i
                if s_i >= 1 and prev_dp[s_i - 1] > best_val:
                    best_val = prev_dp[s_i - 1]
                    best_p = s_i - 1
                # Allow skipping optional inter-word REST state
                if s_i >= 2 and states[s_i - 1]["optional"]:
                    skip_val = prev_dp[s_i - 2] - 0.05
                    if skip_val > best_val:
                        best_val = skip_val
                        best_p = s_i - 2
                if best_val > NEG_INF * 0.5:
                    dp[t, s_i] = best_val + emit[t, s_i]
                    back[t, s_i] = best_p

        end_s = S - 1
        if S >= 2 and dp[Tw - 1, S - 2] > dp[Tw - 1, S - 1]:
            end_s = S - 2
        if dp[Tw - 1, end_s] <= NEG_INF * 0.5:
            aligned_out.extend(ph)
            continue

        # Backtrack state path
        path = np.zeros((Tw,), dtype=np.int32)
        cur = end_s
        for t in range(Tw - 1, -1, -1):
            path[t] = cur
            if t > 0:
                cur = int(back[t, cur])
                if cur < 0:
                    cur = 0

        # Extract aligned [t0_abs, t1_abs] per event
        ev_spans: dict[int, tuple[int, int]] = {}
        for t in range(Tw):
            ei = states[int(path[t])]["ev_idx"]
            if ei >= 0:
                if ei not in ev_spans:
                    ev_spans[ei] = (t, t)
                else:
                    ev_spans[ei] = (ev_spans[ei][0], t)

        for ei, ev in enumerate(ph):
            if ei in ev_spans:
                a_loc, b_loc = ev_spans[ei]
                a_abs = actual_buf_start_s + (i0 + a_loc) * step_s
                b_abs = actual_buf_start_s + (i0 + b_loc + 1) * step_s
                aligned_out.append({**ev, "t0_abs": a_abs, "t1_abs": max(a_abs + step_s, b_abs)})
            else:
                aligned_out.append(ev)

    return aligned_out


def _rasterize_llm_visemes_50hz(
    aligned_events: list[dict[str, Any]],
    audio_energy_50: np.ndarray,
    step_s: float,
    actual_buf_start_s: float,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, str, str]], list[float]]:
    """Rasterize aligned LLM viseme spans onto a 50 Hz weight + energy grid.
    Silence gaps and ignored ad-libs remain strictly REST with zero speech_energy."""
    T = int(audio_energy_50.size)
    weights = np.zeros((T, len(VISEMES)), dtype=np.float64)
    eng_out = np.zeros((T,), dtype=np.float64)
    events_log: list[tuple[float, str, str]] = []
    mbp_burst_times_abs: list[float] = []
    mbp_i = VISEME_TO_IDX["MBP"]

    for ev in aligned_events:
        vi = int(ev["vis_idx"])
        t0_abs = float(ev["t0_abs"])
        t1_abs = float(ev["t1_abs"])
        ev_e = float(ev.get("energy", 1.0))
        word = str(ev.get("word", "") or VISEMES[vi])

        k0 = max(0, min(T - 1, int(math.ceil((t0_abs - actual_buf_start_s) / max(1e-6, step_s) - 0.5 - 1e-9))))
        k1 = max(k0 + 1, min(T, int(math.ceil((t1_abs - actual_buf_start_s) / max(1e-6, step_s) - 0.5 - 1e-9))))
        if k0 >= T or k1 <= 0:
            continue

        # Modulate amplitude inside active span with real waveform RMS (floored so quiet lines still articulate)
        is_vowel = vi in VOWEL_INDICES
        for k in range(k0, k1):
            a_rms = float(np.clip(audio_energy_50[k], 0.0, 1.15)) if k < audio_energy_50.size else 0.7
            e_val = float(np.clip(max(0.32 * ev_e, a_rms * ev_e), 0.12, 1.0))
            weights[k, :] = 0.0
            if is_vowel:
                vw = float(np.clip(0.45 + 0.65 * e_val, 0.35, 1.0))
                weights[k, vi] = vw
                weights[k, 0] = max(0.0, 1.0 - vw)
            else:
                weights[k, vi] = 1.0
            eng_out[k] = max(eng_out[k], e_val)

        events_log.append((max(0.0, t0_abs - actual_buf_start_s), VISEMES[vi], word))
        if vi == mbp_i:
            # Anchor plosive lock right at the end of the MBP closure span (never bleeds into following vowel)
            mbp_burst_times_abs.append(max(t0_abs, t1_abs - 0.5 * step_s))

    # Fill all unassigned / silent / ignored ad-lib steps with strict REST
    for t in range(T):
        if float(weights[t, 1:].sum()) < 1e-6:
            weights[t, :] = 0.0
            weights[t, 0] = 1.0
            eng_out[t] = 0.0

    return weights, eng_out, events_log, mbp_burst_times_abs


def run_voice_lipsync(
    base_pose: Any,
    audio: dict[str, Any],
    fps: float = 16.0,
    total_frames: int = 0,
    engine: str = "wav2vec2_ipa_onnx",
    articulation_style: str = "animated",
    mouth_exaggeration: Any = 0.95,
    lead_frames: float = 1.0,
    coarticulation: float = 0.10,
    plosive_lock: float = 1.0,
    step_frames: int = 1,
    silence_threshold: float = 0.05,
    audio_offset_sec: float = 0.0,
    envelope_f0_lock: bool = True,
    mix: Any = 1.0,
    start_frame: int = 0,
    pupil_mode: str = "derive_from_iris",
    viseme_json: str = "",
    llm_timing_mode: str = "forced_align",
    llm_align_window_ms: float = 160.0,
) -> tuple[
    list[dict[str, Any]],
    list[float],
    list[float],
    list[float],
    list[float],
    str,
    torch.Tensor,
    dict[str, Any],
]:
    """Generate phoneme-accurate Sapiens2 raw_308 lipsync POSE_KEYPOINT stream + companion curves.
    Optionally consumes an LLM-corrected JSON viseme script (viseme_json) with constrained acoustic alignment."""
    C.check_choice(engine, LIPSYNC_ENGINES, "engine")
    C.check_choice(articulation_style, ARTICULATION_STYLES, "articulation_style")
    C.check_choice(pupil_mode, G.PUPIL_MODES, "pupil_mode")
    C.check_choice(llm_timing_mode, LLM_TIMING_MODES, "llm_timing_mode")
    mono, _, sr = _audio_to_mono_and_sr(audio)

    kps_in, sc_in, cw, ch, fmt = G.parse_pose_keypoints(base_pose)
    if fmt != "raw_308":
        raise ValueError(f"Voice Lipsync requires Sapiens2 raw_308 POSE_KEYPOINT input (got {fmt})")

    fps_f = max(1.0, float(fps))
    frame_dt = 1.0 / fps_f
    total_dur_s = mono.size / float(sr)
    off_s = max(0.0, float(audio_offset_sec))
    rem_dur_s = max(0.0, total_dur_s - off_s)
    auto_F = max(1, int(round(rem_dur_s * fps_f)))
    if int(total_frames) > 0:
        F = int(total_frames)
    elif kps_in.shape[0] > 1:
        F = int(kps_in.shape[0])
    else:
        F = auto_F

    sf = max(0, int(start_frame))
    lead_f = float(lead_frames)
    warnings: list[str] = []

    c_mix = C.resolve(mix, sf, F, lo=0.0, hi=1.0, what="mix", warnings=warnings)
    c_exag = C.resolve(mouth_exaggeration, sf, F, lo=0.0, hi=3.0, what="mouth_exaggeration", warnings=warnings)

    # Exact bypass at mix=0
    if c_mix.is_zero():
        idx_map = np.minimum(np.arange(F), kps_in.shape[0] - 1)
        seq = base_pose if (F == kps_in.shape[0] and isinstance(base_pose, list)) else G.build_raw308_sequence(kps_in[idx_map], sc_in[idx_map], cw, ch)
        zeros = [0.0] * (sf + F)
        prev = plot_lipsync_timeline([0] * F, np.zeros(F), np.zeros(F), np.zeros(F), fps_f, f"bypass | {F}f")
        return seq, zeros, zeros, zeros, zeros, "(bypass)", prev, {
            "frames": F, "canvas": f"{cw}x{ch}", "engine": engine, "events": 0,
            "th_frames": 0, "l_frames": 0, "lead": f"{lead_f:+.2f}f", "mix": "0 (bypass)", "warnings": warnings,
        }

    # Slice relevant audio window with generous margin for lead & lookahead
    clip_start_s = off_s
    clip_end_s = off_s + max(frame_dt, F * frame_dt)
    margin_s = max(0.75, (abs(lead_f) + 6.0) * frame_dt)
    buf_start_s = max(0.0, clip_start_s - margin_s)
    buf_end_s = min(total_dur_s, clip_end_s + margin_s)
    s0 = min(mono.size, max(0, int(math.floor(buf_start_s * sr))))
    s1 = min(mono.size, max(s0, int(math.ceil(buf_end_s * sr))))
    seg = mono[s0:s1]
    actual_buf_start_s = s0 / float(sr)

    x16k = _resample_to_16k(seg, sr)

    use_llm = bool(viseme_json and str(viseme_json).strip())
    ignored_count = 0
    mbp_burst_times_abs: list[float] | None = None
    active_engine_label = engine

    if use_llm:
        parsed = parse_viseme_json(str(viseme_json), clip_dur_s=F * frame_dt)
        warnings.extend(parsed.get("warnings", []))
        ignored_count = len(parsed.get("ignored", []))

        if llm_timing_mode == "forced_align":
            if engine == "wav2vec2_ipa_onnx":
                _, vis_probs_50, _, raw_eng_50, _, _, _, _, step_s = _run_wav2vec2_50hz(x16k)
            else:
                vis_probs_50, raw_eng_50, step_s = _extract_acoustic_formant_probs(x16k, silence_threshold)
            aligned_ev = _align_llm_events_viterbi(
                parsed=parsed,
                vis_probs=vis_probs_50,
                energy=raw_eng_50,
                step_s=step_s,
                actual_buf_start_s=actual_buf_start_s,
                off_s=off_s,
                silence_threshold=silence_threshold,
                align_window_ms=llm_align_window_ms,
            )
            active_engine_label = f"llm+{llm_timing_mode}"
        else:
            # 200 Hz (5 ms) high-precision grid anchored strictly to off_s for exact offset invariance
            step_s = 0.005
            pre_steps = int(math.floor(max(0.0, off_s - actual_buf_start_s) / step_s))
            grid_start_s = off_s - pre_steps * step_s
            span_end_s = max(buf_end_s, clip_end_s + 0.5)
            n_steps_buf = max(1, int(math.ceil(max(step_s, span_end_s - grid_start_s) / step_s)))
            # Compute RMS directly aligned to grid_start_s
            x16k_off = int(round(max(0.0, grid_start_s - actual_buf_start_s) * 16000.0))
            raw_eng_50 = _compute_50hz_rms(x16k[x16k_off:], n_steps_buf, step_s)
            actual_buf_start_s = grid_start_s
            aligned_ev = [
                {**ev, "t0_abs": off_s + ev["t0"], "t1_abs": off_s + ev["t1"]}
                for ev in parsed.get("events", [])
            ]
            active_engine_label = "llm+trust_llm"

        vis_50, eng_50, events_log, mbp_burst_times_abs = _rasterize_llm_visemes_50hz(
            aligned_events=aligned_ev,
            audio_energy_50=raw_eng_50,
            step_s=step_s,
            actual_buf_start_s=actual_buf_start_s,
        )
    elif engine == "wav2vec2_ipa_onnx":
        vis_50, eng_50, events_log, step_s = _extract_visemes_wav2vec2_onnx(x16k, silence_threshold)
    else:
        vis_50, eng_50, events_log, step_s = _extract_visemes_acoustic_formant(x16k, silence_threshold)

    n_steps = vis_50.shape[0]
    t_steps = actual_buf_start_s + (np.arange(n_steps, dtype=np.float64) + 0.5) * step_s
    # +lead_frames reads ahead in audio so mouth reaches peak slightly BEFORE sound arrives
    t_query = off_s + (np.arange(F, dtype=np.float64) + lead_f) * frame_dt

    # Sample 50 Hz viseme weights and vocal energy onto exact video frames
    # Peak-preserve high-impact visual shapes (MBP, FV, TH, L, OO, OH, SH) so brief puckers/seals
    # never get averaged away by adjacent wide-open AA vowels!
    vis_f = np.zeros((F, len(VISEMES)), dtype=np.float64)
    eng_f = np.zeros((F,), dtype=np.float64)
    half_win = 0.42 * frame_dt
    mbp_i = VISEME_TO_IDX["MBP"]
    th_i = VISEME_TO_IDX["TH"]
    l_i = VISEME_TO_IDX["L"]
    fv_i = VISEME_TO_IDX["FV"]
    oo_i = VISEME_TO_IDX["OO"]
    oh_i = VISEME_TO_IDX["OH"]
    sh_i = VISEME_TO_IDX["SH"]

    for fi in range(F):
        tq = float(t_query[fi])
        if n_steps == 0 or tq + half_win < t_steps[0] or tq - half_win > t_steps[-1]:
            vis_f[fi, 0] = 1.0
            eng_f[fi] = 0.0
            continue
        i0 = int(np.searchsorted(t_steps, tq - half_win, side="left"))
        i1 = int(np.searchsorted(t_steps, tq + half_win, side="right"))
        i0 = max(0, min(n_steps - 1, i0))
        i1 = max(i0 + 1, min(n_steps, i1))
        w_slice = vis_50[i0:i1]
        w_mean = w_slice.mean(axis=0)
        for ci in (mbp_i, fv_i, th_i, l_i, oo_i, oh_i, sh_i):
            pk = float(w_slice[:, ci].max())
            if pk > w_mean[ci]:
                w_mean[ci] = 0.25 * w_mean[ci] + 0.75 * pk
        s_tot = float(w_mean.sum())
        if s_tot > 1e-6:
            vis_f[fi] = w_mean / s_tot
        else:
            vis_f[fi, 0] = 1.0
        eng_f[fi] = float(np.max(eng_50[i0:i1]))

    # Capture raw pre-smoothing TH/L consonant peaks so coarticulation doesn't dilute tongue cues!
    raw_th_peak = vis_f[:, th_i].copy()
    raw_l_peak = vis_f[:, l_i].copy()

    # Contrast-preserving coarticulation: blends smoothly without overriding crisp target shapes
    # (low coarticulation sharpens winners so narrow O/SH/P shapes hit their full silhouettes!).
    coart = float(np.clip(coarticulation, 0.0, 0.90))
    if coart > 1e-4 and F >= 3:
        for vi in range(len(VISEMES)):
            vis_f[:, vi] = C.smooth_1d(vis_f[:, vi], coart * 0.45)
        row_s = np.maximum(1e-6, vis_f.sum(axis=1, keepdims=True))
        vis_f /= row_s
    # Shape contrast sharpening (stronger at low coarticulation -> crisp O/SH/EE/AA silhouettes!)
    sharp_gamma = 1.0 + 0.85 * max(0.0, 1.0 - coart * 1.4)
    if sharp_gamma > 1.02:
        vis_f = np.power(np.clip(vis_f, 0.0, 1.0), sharp_gamma)
        vis_f /= np.maximum(1e-6, vis_f.sum(axis=1, keepdims=True))

    # Compute exact video frame indices of every detected MBP burst (accounting for audio_offset & lead!)
    mbp_event_frames: list[int] = []
    if mbp_burst_times_abs is not None:
        for t_abs in mbp_burst_times_abs:
            fi_ev = int(round((t_abs - off_s) * fps_f - lead_f))
            if 0 <= fi_ev < F:
                mbp_event_frames.append(fi_ev)
    else:
        for t_rel, vname, _ in events_log:
            if vname == "MBP":
                t_abs = actual_buf_start_s + float(t_rel)
                fi_ev = int(round((t_abs - off_s) * fps_f - lead_f))
                if 0 <= fi_ev < F:
                    mbp_event_frames.append(fi_ev)

    # Re-enforce crisp 1-2 frame M/B/P plosive closures AFTER coarticulation smoothing
    vis_f = _enforce_plosive_locks_at_fps(vis_f, eng_f, mbp_event_frames, plosive_lock, fps=fps_f)

    # Preserve crisp tongue_out (TH) & tongue_up (L) amplitudes from pre-smoothed peaks (gentle ramp)
    th_sig = np.clip(np.maximum(vis_f[:, th_i] * 1.6, raw_th_peak * 1.15), 0.0, 1.0)
    l_sig = np.clip(np.maximum(vis_f[:, l_i] * 1.6, raw_l_peak * 1.15), 0.0, 1.0)
    if coart > 1e-4 and F >= 3:
        th_sig = np.maximum(th_sig * 0.85, C.smooth_1d(th_sig, min(0.25, coart * 0.45)))
        l_sig = np.maximum(l_sig * 0.85, C.smooth_1d(l_sig, min(0.25, coart * 0.45)))
    # Hard-zero tongue on ANY frame sealed by MBP (or its immediate neighbors when MBP >= 0.45)!
    mbp_shut = np.where(vis_f[:, mbp_i] >= 0.45, 0.0, np.clip(1.0 - vis_f[:, mbp_i] * 2.2, 0.0, 1.0))
    th_sig = np.clip(th_sig * mbp_shut, 0.0, 1.0)
    l_sig = np.clip(l_sig * mbp_shut, 0.0, 1.0)

    # Optional animate-on-2s / stepped cartoon holds
    step_n = max(1, int(step_frames))
    if step_n > 1:
        for fi in range(F):
            anchor = (fi // step_n) * step_n
            vis_f[fi] = vis_f[anchor]
            eng_f[fi] = eng_f[anchor]
            th_sig[fi] = th_sig[anchor]
            l_sig[fi] = l_sig[anchor]

    # Map viseme weights -> 12 biomechanical mouth parameters [F, 12]
    params_f = vis_f @ VISEME_PARAMS  # [F, 12]
    params_f[:, 7] = th_sig
    params_f[:, 8] = l_sig

    # Frame-0 gentle lock so Wan 2.2 VACE start_image doesn't pop if speech starts right at t=0
    if envelope_f0_lock and F >= 3:
        for fi in range(min(3, F)):
            ramp = fi / 2.0  # f0=0.0, f1=0.5, f2=1.0
            params_f[fi] *= ramp

    out_k = np.zeros((F, G.NUM_KEYPOINTS, 2), dtype=np.float32)
    out_s = np.zeros((F, G.NUM_KEYPOINTS), dtype=np.float32)
    tongue_out_arr = np.zeros((F,), dtype=np.float64)
    tongue_up_arr = np.zeros((F,), dtype=np.float64)
    jaw_open_arr = np.zeros((F,), dtype=np.float64)
    dominant_vis: list[int] = []

    for fi in range(F):
        Wg.check_interrupt()
        src_t = min(kps_in.shape[0] - 1, fi)
        bk, bs = kps_in[src_t], sc_in[src_t]
        m = float(c_mix[fi])
        ex = float(c_exag[fi])

        dom_v = int(np.argmax(vis_f[fi]))
        dominant_vis.append(dom_v)

        t_out = float(np.clip(params_f[fi, 7] * m, 0.0, 1.0))
        t_up = float(np.clip(params_f[fi, 8] * m, 0.0, 1.0))
        tongue_out_arr[fi] = t_out
        tongue_up_arr[fi] = t_up
        jaw_open_arr[fi] = float(np.clip(params_f[fi, 0] * ex * m, 0.0, 2.0))

        if m <= 1e-6:
            out_k[fi] = bk
            out_s[fi] = bs
            continue
        dk, ds = deform_mouth_viseme(
            bk, bs, params_f[fi], exaggeration=ex,
            articulation_style=articulation_style, pupil_mode=pupil_mode,
        )
        if m >= 1.0 - 1e-6:
            out_k[fi] = dk
            out_s[fi] = ds
        else:
            out_k[fi] = bk * (1.0 - m) + dk * m
            out_s[fi] = bs * (1.0 - m) + ds * m

    seq = G.build_raw308_sequence(out_k, out_s, cw, ch)
    # Attach non-breaking optional SYSTMS tongue metadata onto each frame dict for Draw Sapiens2 Pose
    for fi in range(F):
        seq[fi]["systms_tongue"] = {
            "out": round(float(tongue_out_arr[fi]), 4),
            "up": round(float(tongue_up_arr[fi]), 4),
            "viseme": VISEMES[dominant_vis[fi]],
        }

    # Build human-readable viseme script for inspection
    if use_llm:
        script_parts = [f"{max(0.0, t + actual_buf_start_s - off_s):.2f}s:{v}({raw})" for t, v, raw in events_log]
        viseme_script = " | ".join(script_parts) if script_parts else "(silence)"
        if ignored_count > 0:
            viseme_script += f"  [ignored: {ignored_count}]"
    else:
        script_parts = [f"{t + actual_buf_start_s:.2f}s:{v}({raw})" for t, v, raw in events_log]
        viseme_script = " | ".join(script_parts) if script_parts else "(silence)"

    pad = [0.0] * sf
    speech_curve = pad + [float(v) for v in eng_f]
    jaw_curve = pad + [float(v) for v in jaw_open_arr]
    t_out_curve = pad + [float(v) for v in tongue_out_arr]
    t_up_curve = pad + [float(v) for v in tongue_up_arr]

    th_frames = int(np.sum(tongue_out_arr > 0.25))
    l_frames = int(np.sum(tongue_up_arr > 0.25))
    ign_tag = f" | ign:{ignored_count}" if ignored_count > 0 else ""
    hdr = f"lipsync:{active_engine_label} | {F}f @ {fps_f:g}fps | lead {lead_f:+.1f}f | {len(events_log)} ph{ign_tag} | TH:{th_frames}f L:{l_frames}f"
    preview = plot_lipsync_timeline(dominant_vis, eng_f, tongue_out_arr, tongue_up_arr, fps_f, hdr)

    stats = {
        "frames": F,
        "canvas": f"{cw}x{ch}",
        "engine": active_engine_label,
        "events": len(events_log),
        "ignored": ignored_count if ignored_count > 0 else None,
        "th_frames": th_frames,
        "l_frames": l_frames,
        "lead": f"{lead_f:+.2f}f",
        "step": step_n if step_n > 1 else None,
        "mix": c_mix.describe(),
        "warnings": warnings,
    }
    return seq, speech_curve, jaw_curve, t_out_curve, t_up_curve, viseme_script, preview, stats
