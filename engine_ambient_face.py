"""SYSTMS-POSE engine_ambient_face -- Probability-driven ambient facial life engine.

Generates natural, non-robotic living micro-movements on Sapiens2 Goliath-308 poses:
  - Asymmetric blinks, occasional double-blinks, slow heavy blinks, and gaze-coupled blinks
  - Ballistic eye saccades with steady fixations, camera-return bias, and lid-gaze tracking
  - Subtle eyebrow micro-raises, furrows, worry tilts, and asymmetrical cocks
  - Subtle lip/mouth life (lip presses, soft exhale partings, micro-smirks/downturns,
    lateral jaw shifts, lip quivers) with automatic open-mouth speech respect
  - Involuntary micro-tics (eyelid flutters, cheek/corner twitches, nose twitches, micro-flinches)
  - Asymmetric living breathing rhythm with subtle nostril flare and spontaneous sighs
  - Minimum-jerk settle-and-hold 3D skull-pivot head yaw, pitch, and roll (reusing
    engine_head_motion's calibrated 3D depth rig & hidden-ear reveal) with eye-lead coupling
  - 12 emotion/character acting presets + direct 'custom' mode

All stochastic events use slotted global-time deterministic integer hashing (core.hashing),
guaranteeing bit-exact chunk parity across arbitrary start_frame splits.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from . import engine_head_motion as EHead
from .core import curves as C
from .core import goliath308 as G
from .core import hashing as H
from .core import plot as P

AMBIENT_PRESETS: tuple[str, ...] = (
    "natural_calm",
    "attentive_listening",
    "happy",
    "nervous",
    "fear",
    "twitchy",
    "angry_tense",
    "sad_melancholic",
    "suspicious",
    "sleepy_bored",
    "confident_smirk",
    "custom",
)

# Salts for independent deterministic streams
_SALT_BLINK = 101
_SALT_GAZE = 202
_SALT_BROW = 303
_SALT_LIP = 404
_SALT_TWITCH = 505
_SALT_YAW = 606
_SALT_PITCH = 707
_SALT_ROLL = 808
_SALT_SIGH = 909
_SALT_NOISE_A = 1101
_SALT_NOISE_B = 1202
_SALT_NOISE_C = 1303
_SALT_TREMOR = 1404

_ALL_LIPS = list(range(188, 220))
_UPPER_LIPS = G.GROUPS["upper_outer_lip"] + G.GROUPS["upper_inner_lip"]
_LOWER_LIPS = G.GROUPS["lower_outer_lip"] + G.GROUPS["lower_inner_lip"]
_CORNERS = G.GROUPS["mouth_corners"]


# Each preset defines:
#   probs: nominal channel probabilities at default slider=0.5 (all 0.5 in 'custom' -> exact identity)
#   pace: internal cadence multiplier
#   blink_dur: typical blink duration (seconds); double_blink: chance of double-blink; blink_cheek: cheek lift
#   gaze_cam: probability of returning to camera; gaze_x_amp, gaze_y_amp, gaze_y_bias (-up/+down), saccade_dur
#   brow_amp, brow_weights: (lift, furrow, cock, worry)
#   lip_amp, lip_weights: (press, part, smirk, downturn, shift, quiver)
#   twitch_amp, flinch_share, tremor_amp
#   head_scale: (yaw_mul, pitch_mul, roll_mul), head_sharpness (0=drifty, 1=snappy), pitch_bias_deg
#   breath_bpm, sigh_prob
#   bias: subtle emotional resting posture (modulated by mood_bias, ramps in smoothly after frame 0)
#   prompt_hint: natural-language prompt cue for video diffusion models
PRESET_CONFIGS: dict[str, dict[str, Any]] = {
    "natural_calm": {
        "probs": {
            "blink": 0.52, "gaze": 0.48, "brow": 0.40, "lip": 0.36,
            "yaw": 0.52, "pitch": 0.48, "roll": 0.46, "twitch": 0.04, "breathing": 0.55,
        },
        "pace": 0.92,
        "blink_dur": 0.23, "double_blink": 0.08, "blink_cheek": 0.16,
        "gaze_cam": 0.58, "gaze_x_amp": 0.44, "gaze_y_amp": 0.26, "gaze_y_bias": 0.02, "saccade_dur": 0.085,
        "brow_amp": 0.24, "brow_weights": (0.48, 0.22, 0.22, 0.08),
        "lip_amp": 0.24, "lip_weights": (0.38, 0.24, 0.18, 0.05, 0.15, 0.00),
        "twitch_amp": 0.18, "flinch_share": 0.0, "tremor_amp": 0.0,
        "head_scale": (0.72, 0.62, 0.62), "head_sharpness": 0.24, "pitch_bias_deg": 0.0,
        "breath_bpm": 14.0, "sigh_prob": 0.22,
        "bias": {},
        "prompt_hint": (
            "subtle natural living portrait presence, relaxed occasional blinks, gentle breathing, "
            "soft organic head micro-movements, and calm micro-glances"
        ),
    },
    "attentive_listening": {
        "probs": {
            "blink": 0.54, "gaze": 0.54, "brow": 0.62, "lip": 0.44,
            "yaw": 0.46, "pitch": 0.72, "roll": 0.58, "twitch": 0.05, "breathing": 0.48,
        },
        "pace": 1.05,
        "blink_dur": 0.21, "double_blink": 0.10, "blink_cheek": 0.22,
        "gaze_cam": 0.68, "gaze_x_amp": 0.34, "gaze_y_amp": 0.24, "gaze_y_bias": -0.02, "saccade_dur": 0.08,
        "brow_amp": 0.32, "brow_weights": (0.58, 0.18, 0.20, 0.04),
        "lip_amp": 0.26, "lip_weights": (0.42, 0.14, 0.28, 0.02, 0.14, 0.00),
        "twitch_amp": 0.18, "flinch_share": 0.0, "tremor_amp": 0.0,
        "head_scale": (0.58, 0.86, 0.76), "head_sharpness": 0.36, "pitch_bias_deg": -1.2,
        "breath_bpm": 15.5, "sigh_prob": 0.14,
        "bias": {"brow_lift": 0.10, "smile": 0.10},
        "prompt_hint": (
            "engaged attentive listener reacting silently with gentle micro-nods, inquisitive subtle head tilts, "
            "responsive eyebrow lifts, steady eye contact, and relaxed lip presses"
        ),
    },
    "happy": {
        "probs": {
            "blink": 0.56, "gaze": 0.56, "brow": 0.64, "lip": 0.68,
            "yaw": 0.62, "pitch": 0.60, "roll": 0.66, "twitch": 0.08, "breathing": 0.56,
        },
        "pace": 1.12,
        "blink_dur": 0.20, "double_blink": 0.12, "blink_cheek": 0.48,
        "gaze_cam": 0.56, "gaze_x_amp": 0.48, "gaze_y_amp": 0.28, "gaze_y_bias": -0.06, "saccade_dur": 0.075,
        "brow_amp": 0.38, "brow_weights": (0.68, 0.04, 0.26, 0.02),
        "lip_amp": 0.42, "lip_weights": (0.14, 0.20, 0.54, 0.00, 0.12, 0.00),
        "twitch_amp": 0.22, "flinch_share": 0.0, "tremor_amp": 0.0,
        "head_scale": (0.82, 0.72, 0.88), "head_sharpness": 0.34, "pitch_bias_deg": 1.2,
        "breath_bpm": 16.5, "sigh_prob": 0.15,
        "bias": {"smile": 0.36, "squint": 0.22, "brow_lift": 0.16},
        "prompt_hint": (
            "warm happy living expression with subtle spontaneous micro-smiles, soft crinkled eyes, "
            "buoyant eyebrow lifts, bright blinks, and easy playful head tilts"
        ),
    },
    "nervous": {
        "probs": {
            "blink": 0.76, "gaze": 0.84, "brow": 0.66, "lip": 0.72,
            "yaw": 0.64, "pitch": 0.54, "roll": 0.54, "twitch": 0.48, "breathing": 0.75,
        },
        "pace": 1.38,
        "blink_dur": 0.16, "double_blink": 0.36, "blink_cheek": 0.20,
        "gaze_cam": 0.26, "gaze_x_amp": 0.78, "gaze_y_amp": 0.42, "gaze_y_bias": 0.20, "saccade_dur": 0.055,
        "brow_amp": 0.34, "brow_weights": (0.16, 0.34, 0.14, 0.36),
        "lip_amp": 0.36, "lip_weights": (0.34, 0.14, 0.04, 0.14, 0.18, 0.16),
        "twitch_amp": 0.38, "flinch_share": 0.18, "tremor_amp": 0.18,
        "head_scale": (0.76, 0.60, 0.66), "head_sharpness": 0.62, "pitch_bias_deg": -2.0,
        "breath_bpm": 22.0, "sigh_prob": 0.22,
        "bias": {"brow_worry": 0.18, "brow_furrow": 0.14, "lip_press": 0.14, "eye_open": 0.08},
        "prompt_hint": (
            "anxious nervous expression with frequent rapid blinks and double-blinks, darting averted glances, "
            "tense knitted inner eyebrows, tight pressed or subtly quivering lips, and quick shallow breathing"
        ),
    },
    "fear": {
        "probs": {
            "blink": 0.38, "gaze": 0.88, "brow": 0.76, "lip": 0.70,
            "yaw": 0.72, "pitch": 0.58, "roll": 0.42, "twitch": 0.60, "breathing": 0.88,
        },
        "pace": 1.52,
        "blink_dur": 0.14, "double_blink": 0.24, "blink_cheek": 0.10,
        "gaze_cam": 0.20, "gaze_x_amp": 0.92, "gaze_y_amp": 0.46, "gaze_y_bias": -0.05, "saccade_dur": 0.045,
        "brow_amp": 0.44, "brow_weights": (0.28, 0.16, 0.06, 0.50),
        "lip_amp": 0.38, "lip_weights": (0.08, 0.32, 0.00, 0.24, 0.06, 0.30),
        "twitch_amp": 0.48, "flinch_share": 0.42, "tremor_amp": 0.36,
        "head_scale": (0.86, 0.64, 0.50), "head_sharpness": 0.78, "pitch_bias_deg": 2.0,
        "breath_bpm": 26.0, "sigh_prob": 0.10,
        "bias": {"eye_open": 0.38, "brow_worry": 0.34, "brow_lift": 0.16, "mouth_open": 0.09, "smile": -0.14},
        "prompt_hint": (
            "frightened wide-eyed fearful expression with raised knitted inner eyebrows, rapid scanning eye darts, "
            "slightly parted trembling lips, fast shallow breathing, and tense startle micro-flinches"
        ),
    },
    "twitchy": {
        "probs": {
            "blink": 0.82, "gaze": 0.88, "brow": 0.78, "lip": 0.76,
            "yaw": 0.74, "pitch": 0.64, "roll": 0.72, "twitch": 0.90, "breathing": 0.68,
        },
        "pace": 1.80,
        "blink_dur": 0.13, "double_blink": 0.48, "blink_cheek": 0.34,
        "gaze_cam": 0.22, "gaze_x_amp": 0.95, "gaze_y_amp": 0.58, "gaze_y_bias": 0.0, "saccade_dur": 0.04,
        "brow_amp": 0.46, "brow_weights": (0.20, 0.22, 0.46, 0.12),
        "lip_amp": 0.44, "lip_weights": (0.16, 0.12, 0.12, 0.10, 0.24, 0.26),
        "twitch_amp": 0.68, "flinch_share": 0.32, "tremor_amp": 0.42,
        "head_scale": (0.88, 0.72, 0.92), "head_sharpness": 0.90, "pitch_bias_deg": 0.0,
        "breath_bpm": 24.0, "sigh_prob": 0.08,
        "bias": {"eye_open": 0.16, "brow_cock": 0.12},
        "prompt_hint": (
            "unsettled twitchy hyper-caffeinated micro-expressions with rapid erratic blinks, darting eyes, "
            "involuntary unilateral eyelid flutters, cheek and mouth-corner tics, and staccato head jerks"
        ),
    },
    "angry_tense": {
        "probs": {
            "blink": 0.32, "gaze": 0.48, "brow": 0.60, "lip": 0.58,
            "yaw": 0.48, "pitch": 0.42, "roll": 0.34, "twitch": 0.38, "breathing": 0.72,
        },
        "pace": 1.05,
        "blink_dur": 0.17, "double_blink": 0.06, "blink_cheek": 0.32,
        "gaze_cam": 0.72, "gaze_x_amp": 0.52, "gaze_y_amp": 0.20, "gaze_y_bias": -0.08, "saccade_dur": 0.055,
        "brow_amp": 0.40, "brow_weights": (0.04, 0.78, 0.18, 0.00),
        "lip_amp": 0.34, "lip_weights": (0.44, 0.06, 0.00, 0.22, 0.16, 0.12),
        "twitch_amp": 0.34, "flinch_share": 0.08, "tremor_amp": 0.14,
        "head_scale": (0.62, 0.52, 0.44), "head_sharpness": 0.70, "pitch_bias_deg": -3.0,
        "breath_bpm": 19.0, "sigh_prob": 0.18,
        "bias": {"brow_furrow": 0.40, "brow_lift": -0.18, "squint": 0.22, "lip_press": 0.24, "nose_scrunch": 0.12},
        "prompt_hint": (
            "intense simmering angry expression with heavy furrowed brows, hard locked stare, "
            "tightly pressed lips with subtle jaw clenches, flared nostrils, and rigid restrained head tension"
        ),
    },
    "sad_melancholic": {
        "probs": {
            "blink": 0.60, "gaze": 0.52, "brow": 0.54, "lip": 0.48,
            "yaw": 0.42, "pitch": 0.58, "roll": 0.50, "twitch": 0.08, "breathing": 0.66,
        },
        "pace": 0.66,
        "blink_dur": 0.34, "double_blink": 0.05, "blink_cheek": 0.08,
        "gaze_cam": 0.32, "gaze_x_amp": 0.48, "gaze_y_amp": 0.48, "gaze_y_bias": 0.32, "saccade_dur": 0.13,
        "brow_amp": 0.30, "brow_weights": (0.10, 0.18, 0.08, 0.64),
        "lip_amp": 0.28, "lip_weights": (0.24, 0.28, 0.00, 0.36, 0.04, 0.08),
        "twitch_amp": 0.16, "flinch_share": 0.0, "tremor_amp": 0.08,
        "head_scale": (0.56, 0.72, 0.64), "head_sharpness": 0.16, "pitch_bias_deg": -3.6,
        "breath_bpm": 11.5, "sigh_prob": 0.52,
        "bias": {"brow_worry": 0.30, "smile": -0.24, "eye_open": -0.14},
        "prompt_hint": (
            "quiet melancholic sad expression with slow heavy blinks, soft downward averted gaze, "
            "gently raised inner eyebrows, subtle lip downturn, and slow deep sighs"
        ),
    },
    "suspicious": {
        "probs": {
            "blink": 0.34, "gaze": 0.74, "brow": 0.68, "lip": 0.52,
            "yaw": 0.58, "pitch": 0.44, "roll": 0.62, "twitch": 0.18, "breathing": 0.42,
        },
        "pace": 0.90,
        "blink_dur": 0.22, "double_blink": 0.06, "blink_cheek": 0.28,
        "gaze_cam": 0.36, "gaze_x_amp": 0.85, "gaze_y_amp": 0.18, "gaze_y_bias": 0.0, "saccade_dur": 0.07,
        "brow_amp": 0.40, "brow_weights": (0.06, 0.34, 0.56, 0.04),
        "lip_amp": 0.30, "lip_weights": (0.42, 0.04, 0.12, 0.10, 0.32, 0.00),
        "twitch_amp": 0.26, "flinch_share": 0.04, "tremor_amp": 0.0,
        "head_scale": (0.74, 0.48, 0.76), "head_sharpness": 0.42, "pitch_bias_deg": -1.6,
        "breath_bpm": 13.5, "sigh_prob": 0.14,
        "bias": {"squint": 0.32, "eye_open": -0.14, "brow_cock": 0.28, "brow_furrow": 0.16, "lip_press": 0.14},
        "prompt_hint": (
            "skeptical suspicious expression with narrowed squinting eyes, asymmetrical cocked eyebrow, "
            "deliberate side-eye glances, tightened pursed lips, and cautious head tilts"
        ),
    },
    "sleepy_bored": {
        "probs": {
            "blink": 0.78, "gaze": 0.34, "brow": 0.28, "lip": 0.50,
            "yaw": 0.44, "pitch": 0.70, "roll": 0.56, "twitch": 0.04, "breathing": 0.76,
        },
        "pace": 0.58,
        "blink_dur": 0.44, "double_blink": 0.04, "blink_cheek": 0.05,
        "gaze_cam": 0.34, "gaze_x_amp": 0.52, "gaze_y_amp": 0.42, "gaze_y_bias": 0.18, "saccade_dur": 0.18,
        "brow_amp": 0.22, "brow_weights": (0.52, 0.16, 0.20, 0.12),
        "lip_amp": 0.34, "lip_weights": (0.18, 0.54, 0.04, 0.12, 0.12, 0.00),
        "twitch_amp": 0.12, "flinch_share": 0.0, "tremor_amp": 0.0,
        "head_scale": (0.58, 0.88, 0.78), "head_sharpness": 0.12, "pitch_bias_deg": -3.4,
        "breath_bpm": 10.0, "sigh_prob": 0.62,
        "bias": {"eye_open": -0.34, "mouth_open": 0.06, "brow_lift": -0.10},
        "prompt_hint": (
            "drowsy bored heavy-lidded expression with slow languid blinks, unfocused drifting gaze, "
            "lazy drooping head nods, deep slow breathing, and soft relaxed sighs"
        ),
    },
    "confident_smirk": {
        "probs": {
            "blink": 0.46, "gaze": 0.50, "brow": 0.54, "lip": 0.56,
            "yaw": 0.62, "pitch": 0.48, "roll": 0.62, "twitch": 0.05, "breathing": 0.48,
        },
        "pace": 0.86,
        "blink_dur": 0.26, "double_blink": 0.05, "blink_cheek": 0.24,
        "gaze_cam": 0.64, "gaze_x_amp": 0.46, "gaze_y_amp": 0.22, "gaze_y_bias": -0.05, "saccade_dur": 0.095,
        "brow_amp": 0.34, "brow_weights": (0.28, 0.08, 0.60, 0.04),
        "lip_amp": 0.36, "lip_weights": (0.22, 0.10, 0.56, 0.00, 0.12, 0.00),
        "twitch_amp": 0.18, "flinch_share": 0.0, "tremor_amp": 0.0,
        "head_scale": (0.80, 0.58, 0.80), "head_sharpness": 0.26, "pitch_bias_deg": 2.2,
        "breath_bpm": 13.0, "sigh_prob": 0.16,
        "bias": {"smile": 0.22, "brow_cock": 0.18, "eye_open": -0.08},
        "prompt_hint": (
            "cool poised confident expression with slow deliberate blinks, steady editorial camera gaze, "
            "subtle asymmetrical smirk, relaxed chin lift, and smooth controlled head tilts"
        ),
    },
    "custom": {
        "probs": {
            "blink": 0.50, "gaze": 0.50, "brow": 0.50, "lip": 0.50,
            "yaw": 0.50, "pitch": 0.50, "roll": 0.50, "twitch": 0.50, "breathing": 0.50,
        },
        "pace": 1.00,
        "blink_dur": 0.22, "double_blink": 0.12, "blink_cheek": 0.18,
        "gaze_cam": 0.52, "gaze_x_amp": 0.55, "gaze_y_amp": 0.32, "gaze_y_bias": 0.0, "saccade_dur": 0.08,
        "brow_amp": 0.30, "brow_weights": (0.40, 0.25, 0.25, 0.10),
        "lip_amp": 0.30, "lip_weights": (0.30, 0.22, 0.20, 0.08, 0.15, 0.05),
        "twitch_amp": 0.38, "flinch_share": 0.15, "tremor_amp": 0.12,
        "head_scale": (0.75, 0.65, 0.70), "head_sharpness": 0.35, "pitch_bias_deg": 0.0,
        "breath_bpm": 15.0, "sigh_prob": 0.20,
        "bias": {},
        "prompt_hint": (
            "subtle organic ambient facial life with natural blinks, micro-glances, gentle breathing, "
            "subtle lip and brow micro-expressions, and soft 3D head movement"
        ),
    },
}


# ============================================================================ Math & Determinism Helpers

def _smootherstep(u: float) -> float:
    """Minimum-jerk 5th-order smoothstep (zero velocity and acceleration at ends)."""
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def _smoothstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * (3.0 - 2.0 * u)


def _effective_prob(p_raw: float, p_preset: float, activity: float = 1.0) -> float:
    """Map user slider p_raw in [0,1] through preset nominal probability p_preset:
      - p_raw == 0.0 -> 0.0 (always cleanly off)
      - p_raw == 0.5 -> p_preset (at activity=1.0)
      - p_raw == 1.0 -> 1.0 (at activity=1.0)
    In 'custom' preset, p_preset == 0.5 everywhere so output == p_raw * activity linearly."""
    p = max(0.0, min(1.0, float(p_raw)))
    if p <= 1e-9 or activity <= 1e-9:
        return 0.0
    pp = max(0.0, min(1.0, float(p_preset)))
    if p <= 0.5:
        base = (p * 2.0) * pp
    else:
        base = pp + ((p - 0.5) * 2.0) * (1.0 - pp)
    return max(0.0, min(1.0, base * float(activity)))


def _quasi_u(seed: int, salt: int, k: int, jitter: float = 0.16) -> float:
    """Chunk-exact golden-ratio quasi-random uniform value in [0, 1).
    Prevents unnatural multi-second 'bad seed' event droughts on 3-5s video clips while
    staying non-periodic, organic, and O(1) stateless across start_frame chunks."""
    base = H.hash_float(seed, salt, 0, 9991)
    jit = (H.hash_float(seed, salt, k, 1) - 0.5) * float(jitter)
    return (base + float(k) * 0.6180339887498949 + jit) % 1.0


def _smooth_noise_1d(x: float, seed: int, salt: int) -> float:
    """Chunk-exact C1 cubic Hermite deterministic 1D value noise in [-1, 1]."""
    i0 = int(math.floor(x))
    f = x - i0
    u = _smootherstep(f)
    v0 = H.hash_float(seed, salt, i0, 0) * 2.0 - 1.0
    v1 = H.hash_float(seed, salt, i0 + 1, 0) * 2.0 - 1.0
    return v0 * (1.0 - u) + v1 * u


def _fbm_1d(x: float, seed: int, salt: int) -> float:
    """Two-octave smooth organic deterministic drift in [-1, 1]."""
    n1 = _smooth_noise_1d(x, seed, salt)
    n2 = _smooth_noise_1d(x * 2.17 + 13.7, seed, salt + 37)
    return 0.72 * n1 + 0.28 * n2


class _GlobalCurveSampler:
    """Chunk-exact global-frame sampler: evaluates any scalar or FLOAT curve at arbitrary global frame g."""

    __slots__ = ("arr", "lo", "hi", "const")

    def __init__(self, value: Any, lo: float, hi: float, what: str, warnings: list[str]):
        self.lo = float(lo)
        self.hi = float(hi)
        if value is None:
            self.arr = None
            self.const = 1.0
            return
        raw = C.to_array(value, what=what, warnings=warnings)
        raw = np.clip(raw, self.lo, self.hi)
        if raw.size == 1:
            self.arr = None
            self.const = float(raw[0])
        else:
            self.arr = raw
            self.const = None

    def at_frame(self, g: float) -> float:
        if self.const is not None:
            return self.const
        idx = int(max(0, min(self.arr.size - 1, int(round(g)))))
        return float(self.arr[idx])


def _choose_weighted(u: float, weights: tuple[float, ...]) -> int:
    tot = sum(max(0.0, w) for w in weights)
    if tot <= 1e-9:
        return 0
    acc = 0.0
    target = max(0.0, min(0.999999, float(u))) * tot
    for i, w in enumerate(weights):
        acc += max(0.0, w)
        if target < acc:
            return i
    return len(weights) - 1


def _asym_pulse(dt: float, attack: float, hold: float, release: float) -> float:
    """Smooth asymmetric bell pulse: fast attack, optional flat plateau hold, smooth release."""
    if dt < 0.0:
        return 0.0
    a = max(1e-4, float(attack))
    h = max(0.0, float(hold))
    r = max(1e-4, float(release))
    if dt < a:
        return _smoothstep(dt / a)
    if dt < a + h:
        return 1.0
    if dt < a + h + r:
        return 1.0 - _smootherstep((dt - a - h) / r)
    return 0.0


# ============================================================================ Slotted Global-Time Event Evaluators

def _eval_gaze_at(
    t_sec: float,
    fps: float,
    seed: int,
    pace: float,
    cfg: dict[str, Any],
    p_gaze_sampler: _GlobalCurveSampler,
    act_sampler: _GlobalCurveSampler,
) -> tuple[float, float, float, int]:
    """Evaluate chunk-exact ballistic saccade + steady fixation gaze (gx, gy, saccade_jump_mag, slot_k)."""
    slot_sec = max(0.30, 0.90 / max(0.40, pace ** 0.65))
    base_k = int(math.floor(t_sec / slot_sec))

    def _slot_info(k: int) -> tuple[float, float, float]:
        # Event onset time inside slot k (guarantees >= 0.30*slot_sec refractory spacing)
        t_on = (k + 0.15 + 0.70 * H.hash_float(seed, _SALT_GAZE, k, 0)) * slot_sec
        g_slot = max(0.0, t_on * fps)
        p_eff = _effective_prob(p_gaze_sampler.at_frame(g_slot), cfg["probs"]["gaze"], act_sampler.at_frame(g_slot))
        if p_eff <= 1e-6 or k < 0:
            return t_on, 0.0, 0.0

        u_fire = _quasi_u(seed, _SALT_GAZE, k, jitter=0.18)
        # Camera return chance decreases smoothly as p_eff rises toward 1.0
        cam_chance = cfg["gaze_cam"] * (1.0 - 0.55 * max(0.0, p_eff - 0.5))
        if u_fire >= p_eff:
            # Inactive slot -> hold camera (0, 0)
            return t_on, 0.0, 0.0

        u_cam = H.hash_float(seed, _SALT_GAZE, k, 2)
        if u_cam < cam_chance * 0.45:
            # Tiny social micro-check around camera (viewer's left/right eye!)
            sx = (H.hash_float(seed, _SALT_GAZE, k, 3) * 2.0 - 1.0) * 0.16 * cfg["gaze_x_amp"]
            sy = (H.hash_float(seed, _SALT_GAZE, k, 4) * 2.0 - 1.0) * 0.12 * cfg["gaze_y_amp"]
            return t_on, sx, sy

        # Off-center fixation target shaped by emotion distribution
        ux = H.hash_float(seed, _SALT_GAZE, k, 5) * 2.0 - 1.0
        # Push slightly away from dead center so glances read cleanly
        ux_shaped = math.copysign(0.25 + 0.75 * abs(ux), ux)
        uy = H.hash_float(seed, _SALT_GAZE, k, 6) * 2.0 - 1.0
        gx = float(np.clip(ux_shaped * cfg["gaze_x_amp"] * (0.65 + 0.55 * p_eff), -1.05, 1.05))
        gy = float(np.clip(uy * cfg["gaze_y_amp"] + cfg["gaze_y_bias"] * (0.5 + 0.5 * p_eff), -0.85, 0.85))
        return t_on, gx, gy

    # Find active bracketing interval t_k <= t_sec < t_{k+1}
    pts = [(_slot_info(k), k) for k in range(base_k - 2, base_k + 3)]
    cur_idx = 0
    for i in range(len(pts) - 1):
        if pts[i][0][0] <= t_sec < pts[i + 1][0][0]:
            cur_idx = i
            break
    else:
        cur_idx = max(0, len(pts) - 2)

    (t_curr, gx_curr, gy_curr), k_curr = pts[cur_idx]
    prev_idx = max(0, cur_idx - 1)
    (_, gx_prev, gy_prev), _ = pts[prev_idx]

    sac_dur = max(1.0 / max(1.0, fps), cfg["saccade_dur"] / max(0.35, math.sqrt(pace)))
    dt = t_sec - t_curr
    jump_mag = math.hypot(gx_curr - gx_prev, gy_curr - gy_prev)
    if dt < sac_dur:
        w = _smoothstep(dt / sac_dur)
        gx = gx_prev * (1.0 - w) + gx_curr * w
        gy = gy_prev * (1.0 - w) + gy_curr * w
        jump_impulse = jump_mag * (1.0 - w)
    else:
        gx, gy = gx_curr, gy_curr
        jump_impulse = 0.0

    # Subtle physiological ocular micro-drift during fixation (prevents dead frozen pupils)
    g_now = max(0.0, t_sec * fps)
    p_now = _effective_prob(p_gaze_sampler.at_frame(g_now), cfg["probs"]["gaze"], act_sampler.at_frame(g_now))
    if p_now > 1e-5:
        gx += _smooth_noise_1d(t_sec * 1.4, seed, _SALT_GAZE + 17) * 0.035 * p_now
        gy += _smooth_noise_1d(t_sec * 1.1, seed, _SALT_GAZE + 31) * 0.025 * p_now

    return float(np.clip(gx, -1.1, 1.1)), float(np.clip(gy, -0.9, 0.9)), float(jump_impulse), int(k_curr)


def _eval_blink_at(
    t_sec: float,
    fps: float,
    seed: int,
    pace: float,
    cfg: dict[str, Any],
    p_blink_sampler: _GlobalCurveSampler,
    p_gaze_sampler: _GlobalCurveSampler,
    act_sampler: _GlobalCurveSampler,
    asymmetry: float,
    eh_cpl: float,
) -> tuple[float, float, float, set[int]]:
    """Evaluate chunk-exact asymmetric blinks (left_close, right_close, cheek_lift, fired_slot_ids)."""
    slot_sec = max(0.45, 0.95 / max(0.45, pace ** 0.55))
    base_k = int(math.floor(t_sec / slot_sec))
    frame_dt = 1.0 / max(1.0, fps)

    bl_l = 0.0
    bl_r = 0.0
    cheek = 0.0
    fired: set[int] = set()

    def _slot_fires(k_idx: int) -> tuple[bool, float, float]:
        if k_idx < 0:
            return False, 0.0, 0.0
        t_o = (k_idx + 0.18 + 0.64 * H.hash_float(seed, _SALT_BLINK, k_idx, 0)) * slot_sec
        g_s = max(0.0, t_o * fps)
        pe = _effective_prob(p_blink_sampler.at_frame(g_s), cfg["probs"]["blink"], act_sampler.at_frame(g_s))
        if pe <= 1e-6:
            return False, t_o, 0.0
        sac_b = 0.0
        if eh_cpl > 1e-4:
            gx1, gy1, _, _ = _eval_gaze_at(max(0.0, t_o - 0.12), fps, seed, pace, cfg, p_gaze_sampler, act_sampler)
            gx2, gy2, _, _ = _eval_gaze_at(t_o + 0.12, fps, seed, pace, cfg, p_gaze_sampler, act_sampler)
            sac_b = min(1.0, math.hypot(gx2 - gx1, gy2 - gy1) * 1.1) * eh_cpl
        pf = min(0.95, pe * 0.68 + sac_b * 0.22 * pe)
        return (_quasi_u(seed, _SALT_BLINK, k_idx, jitter=0.14) < pf), t_o, pe

    for k in range(base_k - 2, base_k + 2):
        ok, t_on, p_eff = _slot_fires(k)
        if not ok:
            continue
        # Natural refractory spacing: unless blink probability is high (>0.72), soften back-to-back single blinks
        if p_eff < 0.72 and _slot_fires(k - 1)[0]:
            if H.hash_float(seed, _SALT_BLINK, k, 7) >= p_eff * 0.45:
                continue

        u_kind = H.hash_float(seed, _SALT_BLINK, k, 2)
        u_dur = 0.82 + 0.36 * H.hash_float(seed, _SALT_BLINK, k, 3)
        u_amp = 0.94 + 0.06 * H.hash_float(seed, _SALT_BLINK, k, 4)

        dur = cfg["blink_dur"] * u_dur / max(0.45, pace ** 0.45)
        # Ensure minimum 1 full sampled frame closed so video VAEs never smear away blinks!
        t_close = max(frame_dt * 0.95, dur * 0.26)
        t_hold = max(frame_dt * 1.05, dur * 0.16)
        t_open = max(frame_dt * 1.75, dur * 0.58)

        # Occasional light half-blink in nervous/twitchy
        if u_kind > 0.88 and cfg["pace"] > 1.25:
            u_amp *= 0.62
            t_hold *= 0.45

        # Subtle natural L/R phase stagger (~12ms max)
        lag = (H.hash_float(seed, _SALT_BLINK, k, 5) * 2.0 - 1.0) * 0.014 * asymmetry
        val_l = _asym_pulse(t_sec - t_on, t_close, t_hold, t_open) * u_amp
        val_r = _asym_pulse(t_sec - (t_on + lag), t_close, t_hold, t_open) * u_amp

        # Optional natural double-blink!
        u_dbl = H.hash_float(seed, _SALT_BLINK, k, 6)
        if u_dbl < cfg["double_blink"] * (0.6 + 0.8 * p_eff):
            gap = t_close + t_hold + t_open * 0.78 + 0.05
            val_l = max(val_l, _asym_pulse(t_sec - (t_on + gap), t_close * 0.85, t_hold * 0.85, t_open * 0.90) * u_amp * 0.95)
            val_r = max(val_r, _asym_pulse(t_sec - (t_on + gap + lag), t_close * 0.85, t_hold * 0.85, t_open * 0.90) * u_amp * 0.95)

        if max(val_l, val_r) > 0.05:
            fired.add(k)
        bl_l = max(bl_l, val_l)
        bl_r = max(bl_r, val_r)
        cheek = max(cheek, max(val_l, val_r) * cfg["blink_cheek"])

    return float(min(1.0, bl_l)), float(min(1.0, bl_r)), float(cheek), fired


def _eval_brow_at(
    t_sec: float,
    fps: float,
    seed: int,
    pace: float,
    cfg: dict[str, Any],
    p_brow_sampler: _GlobalCurveSampler,
    act_sampler: _GlobalCurveSampler,
    asymmetry: float,
) -> tuple[float, float, float, float, set[int]]:
    """Evaluate chunk-exact brow micro-expressions: (brow_l_lift, brow_r_lift, furrow, worry, fired)."""
    slot_sec = max(0.45, 1.05 / max(0.40, pace ** 0.60))
    base_k = int(math.floor(t_sec / slot_sec))

    b_l = 0.0
    b_r = 0.0
    furrow = 0.0
    worry = 0.0
    fired: set[int] = set()

    for k in range(base_k - 2, base_k + 2):
        if k < 0:
            continue
        t_on = (k + 0.15 + 0.65 * H.hash_float(seed, _SALT_BROW, k, 0)) * slot_sec
        g_slot = max(0.0, t_on * fps)
        p_eff = _effective_prob(p_brow_sampler.at_frame(g_slot), cfg["probs"]["brow"], act_sampler.at_frame(g_slot))
        if p_eff <= 1e-6:
            continue
        if _quasi_u(seed, _SALT_BROW, k, jitter=0.18) >= p_eff * 0.86:
            continue

        kind = _choose_weighted(H.hash_float(seed, _SALT_BROW, k, 2), cfg["brow_weights"])
        amp = cfg["brow_amp"] * (0.60 + 0.60 * H.hash_float(seed, _SALT_BROW, k, 3)) * (0.70 + 0.55 * p_eff)
        dur = (0.45 + 0.75 * H.hash_float(seed, _SALT_BROW, k, 4)) / max(0.35, pace ** 0.6)
        env = _asym_pulse(t_sec - t_on, dur * 0.22, dur * 0.22, dur * 0.56)
        if env <= 1e-4:
            continue
        fired.add(k)
        side = 1.0 if H.hash_float(seed, _SALT_BROW, k, 5) > 0.5 else -1.0
        asym_j = (H.hash_float(seed, _SALT_BROW, k, 6) * 2.0 - 1.0) * 0.28 * asymmetry

        if kind == 0:  # gentle bilateral lift
            b_l += env * amp * (1.0 + asym_j)
            b_r += env * amp * (1.0 - asym_j)
        elif kind == 1:  # inner furrow knit
            furrow += env * amp * 1.15
            b_l -= env * amp * 0.25
            b_r -= env * amp * 0.25
        elif kind == 2:  # asymmetrical single-brow cock
            if side > 0:
                b_l += env * amp * 1.25
                b_r -= env * amp * (0.28 + 0.25 * asymmetry)
            else:
                b_r += env * amp * 1.25
                b_l -= env * amp * (0.28 + 0.25 * asymmetry)
        else:  # oblique inner worry raise
            worry += env * amp * 1.25

    return float(b_l), float(b_r), float(furrow), float(worry), fired


def _eval_lip_at(
    t_sec: float,
    fps: float,
    seed: int,
    pace: float,
    cfg: dict[str, Any],
    p_lip_sampler: _GlobalCurveSampler,
    act_sampler: _GlobalCurveSampler,
    asymmetry: float,
) -> tuple[dict[str, float], set[int]]:
    """Evaluate chunk-exact subtle lip micro-movements (press, part, smirk, smirk_asym, shift, quiver)."""
    slot_sec = max(0.45, 1.10 / max(0.40, pace ** 0.60))
    base_k = int(math.floor(t_sec / slot_sec))

    out = {"press": 0.0, "part": 0.0, "smile": 0.0, "smile_asym": 0.0, "shift": 0.0, "quiver": 0.0, "sneer": 0.0}
    fired: set[int] = set()

    for k in range(base_k - 2, base_k + 2):
        if k < 0:
            continue
        t_on = (k + 0.14 + 0.68 * H.hash_float(seed, _SALT_LIP, k, 0)) * slot_sec
        g_slot = max(0.0, t_on * fps)
        p_eff = _effective_prob(p_lip_sampler.at_frame(g_slot), cfg["probs"]["lip"], act_sampler.at_frame(g_slot))
        if p_eff <= 1e-6:
            continue
        if _quasi_u(seed, _SALT_LIP, k, jitter=0.18) >= p_eff * 0.86:
            continue

        kind = _choose_weighted(H.hash_float(seed, _SALT_LIP, k, 2), cfg["lip_weights"])
        amp = cfg["lip_amp"] * (0.60 + 0.60 * H.hash_float(seed, _SALT_LIP, k, 3)) * (0.70 + 0.55 * p_eff)
        dur = (0.50 + 0.85 * H.hash_float(seed, _SALT_LIP, k, 4)) / max(0.35, pace ** 0.55)
        env = _asym_pulse(t_sec - t_on, dur * 0.25, dur * 0.25, dur * 0.50)
        if env <= 1e-4:
            continue
        fired.add(k)
        side = 1.0 if H.hash_float(seed, _SALT_LIP, k, 5) > 0.5 else -1.0

        if kind == 0:  # lip press / purse
            out["press"] += env * amp * 1.15
        elif kind == 1:  # soft exhale parting
            out["part"] += env * amp * 0.58
        elif kind == 2:  # micro-smile / smirk
            out["smile"] += env * amp * 0.95
            out["smile_asym"] += env * amp * side * (0.45 + 0.65 * asymmetry)
        elif kind == 3:  # subtle downturn / tension
            out["smile"] -= env * amp * 0.75
            out["press"] += env * amp * 0.30
        elif kind == 4:  # subtle lateral jaw/lip shift
            out["shift"] += env * amp * 0.85 * side
            out["press"] += env * amp * 0.25
        else:  # lip quiver / nervous tremble burst
            osc = math.sin(2.0 * math.pi * (t_sec - t_on) * min(9.5, max(4.5, fps * 0.36)))
            out["quiver"] += env * amp * osc * 0.85
            out["part"] += env * amp * 0.22

    return out, fired


def _eval_twitch_at(
    t_sec: float,
    fps: float,
    seed: int,
    pace: float,
    cfg: dict[str, Any],
    p_twitch_sampler: _GlobalCurveSampler,
    act_sampler: _GlobalCurveSampler,
    asymmetry: float,
) -> tuple[dict[str, float], set[int]]:
    """Evaluate chunk-exact involuntary micro-tics, eyelid flutters, nose twitches, and micro-flinches."""
    slot_sec = max(0.28, 0.85 / max(0.40, pace ** 0.65))
    base_k = int(math.floor(t_sec / slot_sec))
    frame_dt = 1.0 / max(1.0, fps)

    out = {
        "lid_l": 0.0, "lid_r": 0.0, "cheek_l": 0.0, "cheek_r": 0.0,
        "sneer": 0.0, "nose": 0.0, "brow_l": 0.0, "brow_r": 0.0,
        "flinch_yaw": 0.0, "flinch_pitch": 0.0, "flinch_roll": 0.0, "flinch_wide": 0.0,
        "energy": 0.0,
    }
    fired: set[int] = set()

    for k in range(base_k - 2, base_k + 2):
        if k < 0:
            continue
        t_on = (k + 0.12 + 0.74 * H.hash_float(seed, _SALT_TWITCH, k, 0)) * slot_sec
        g_slot = max(0.0, t_on * fps)
        p_eff = _effective_prob(p_twitch_sampler.at_frame(g_slot), cfg["probs"]["twitch"], act_sampler.at_frame(g_slot))
        if p_eff <= 1e-6:
            continue
        if _quasi_u(seed, _SALT_TWITCH, k, jitter=0.22) >= p_eff * 0.88:
            continue

        u_type = H.hash_float(seed, _SALT_TWITCH, k, 2)
        side = 1.0 if H.hash_float(seed, _SALT_TWITCH, k, 3) > 0.5 else -1.0
        amp = cfg["twitch_amp"] * (0.65 + 0.55 * H.hash_float(seed, _SALT_TWITCH, k, 4)) * (0.60 + 0.65 * p_eff)

        if u_type < cfg["flinch_share"]:
            # Micro-flinch / startle recoil: 1-frame snap + brisk settle
            env = _asym_pulse(t_sec - t_on, max(frame_dt, 0.05), max(frame_dt * 0.5, 0.03), max(frame_dt * 3.0, 0.24))
            if env > 1e-4:
                fired.add(k)
                out["flinch_yaw"] += env * amp * 4.5 * side
                out["flinch_pitch"] += env * amp * 3.2
                out["flinch_roll"] += env * amp * 2.8 * side
                out["flinch_wide"] += env * amp * 0.72
                out["brow_l"] += env * amp * 0.45
                out["brow_r"] += env * amp * 0.45
                out["energy"] = max(out["energy"], env * min(1.0, amp * 1.4))
        elif u_type < 0.52:
            # Unilateral eyelid / lower-lid rapid flutter (2 rapid pulses!)
            d1 = max(frame_dt * 1.1, 0.075)
            p1 = _asym_pulse(t_sec - t_on, d1 * 0.35, d1 * 0.15, d1 * 0.50)
            p2 = _asym_pulse(t_sec - (t_on + d1 * 1.15), d1 * 0.35, d1 * 0.15, d1 * 0.50) * 0.80
            env = max(p1, p2)
            if env > 1e-4:
                fired.add(k)
                if side > 0 or asymmetry < 0.05:
                    out["lid_l"] += env * amp * 0.58
                    out["cheek_l"] += env * amp * 0.65
                if side < 0 or asymmetry < 0.05:
                    out["lid_r"] += env * amp * 0.58
                    out["cheek_r"] += env * amp * 0.65
                out["energy"] = max(out["energy"], env * min(1.0, amp * 1.3))
        elif u_type < 0.76:
            # Unilateral cheek / upper-lip corner tic
            d1 = max(frame_dt * 1.5, 0.14)
            env = _asym_pulse(t_sec - t_on, d1 * 0.25, d1 * 0.15, d1 * 0.60)
            if env > 1e-4:
                fired.add(k)
                out["sneer"] += env * amp * 0.65 * side
                if side > 0:
                    out["cheek_l"] += env * amp * 0.52
                    out["brow_l"] -= env * amp * 0.22
                else:
                    out["cheek_r"] += env * amp * 0.52
                    out["brow_r"] -= env * amp * 0.22
                out["energy"] = max(out["energy"], env * min(1.0, amp * 1.25))
        else:
            # Quick nose twitch / nostril flare sniff
            d1 = max(frame_dt * 1.5, 0.16)
            env = _asym_pulse(t_sec - t_on, d1 * 0.28, d1 * 0.14, d1 * 0.58)
            if env > 1e-4:
                fired.add(k)
                out["nose"] += env * amp * 0.65
                out["energy"] = max(out["energy"], env * min(1.0, amp * 1.1))

    # Continuous fine tension micro-tremor for high-anxiety presets (fear / nervous / twitchy)
    g_now = max(0.0, t_sec * fps)
    p_now = _effective_prob(p_twitch_sampler.at_frame(g_now), cfg["probs"]["twitch"], act_sampler.at_frame(g_now))
    if cfg["tremor_amp"] > 1e-4 and p_now > 1e-4:
        tr = cfg["tremor_amp"] * p_now
        f_tr = min(7.5, max(3.5, fps * 0.34))
        t_val = _smooth_noise_1d(t_sec * f_tr, seed, _SALT_TREMOR)
        out["flinch_roll"] += t_val * tr * 1.1
        out["flinch_yaw"] += _smooth_noise_1d(t_sec * f_tr + 7.3, seed, _SALT_TREMOR + 11) * tr * 1.2
        out["brow_l"] += t_val * tr * 0.08
        out["brow_r"] -= t_val * tr * 0.06
        out["energy"] = max(out["energy"], abs(t_val) * tr * 0.55)

    return out, fired


def _eval_head_axis_wander(
    t_sec: float,
    fps: float,
    seed: int,
    salt: int,
    pace: float,
    p_preset: float,
    sharpness: float,
    max_deg: float,
    p_sampler: _GlobalCurveSampler,
    act_sampler: _GlobalCurveSampler,
    nod_bias: bool = False,
) -> float:
    """Chunk-exact minimum-jerk settle-and-hold 3D head wander on one rotation axis (degrees).
    Instead of floating constantly like sine waves, the head moves naturally to small targets,
    settles briefly with living stillness, then gently shifts again."""
    slot_sec = max(0.55, (1.45 - 0.50 * sharpness) / max(0.45, pace ** 0.55))
    base_k = int(math.floor(t_sec / slot_sec))

    def _slot_target(k: int) -> tuple[float, float]:
        t_on = (k + 0.14 + 0.68 * H.hash_float(seed, salt, k, 0)) * slot_sec
        g_slot = max(0.0, t_on * fps)
        p_eff = _effective_prob(p_sampler.at_frame(g_slot), p_preset, act_sampler.at_frame(g_slot))
        if p_eff <= 1e-6 or k < 0:
            return t_on, 0.0
        u_fire = _quasi_u(seed, salt, k, jitter=0.20)
        if u_fire >= p_eff:
            # Return gently toward neutral rest (keeps head centered over long clips!)
            return t_on, 0.0
        u_val = H.hash_float(seed, salt, k, 2) * 2.0 - 1.0
        if nod_bias and H.hash_float(seed, salt, k, 3) < 0.65:
            # Listening / contemplative nods lean slightly chin-down (-pitch in apply_25d_head_transform)
            u_val = -abs(u_val) * 0.85
        deg = u_val * max_deg * (0.45 + 0.65 * p_eff)
        return t_on, deg

    pts = [_slot_target(k) for k in range(base_k - 2, base_k + 3)]
    cur_i = 0
    for i in range(len(pts) - 1):
        if pts[i][0] <= t_sec < pts[i + 1][0]:
            cur_i = i
            break
    else:
        cur_i = max(0, len(pts) - 2)

    t0, v_target = pts[cur_i]
    _, v_prev = pts[max(0, cur_i - 1)]
    t1, _ = pts[min(len(pts) - 1, cur_i + 1)]
    span = max(0.15, t1 - t0)

    # Higher sharpness = faster move + longer hold; lower sharpness = lazy continuous drift
    move_frac = max(0.22, min(0.88, 0.78 - 0.50 * sharpness))
    move_dur = max(2.0 / max(1.0, fps), span * move_frac)
    w = _smootherstep((t_sec - t0) / move_dur)
    val = v_prev * (1.0 - w) + v_target * w

    # Subtle continuous organic micro-drift scaled by current axis probability
    g_now = max(0.0, t_sec * fps)
    p_now = _effective_prob(p_sampler.at_frame(g_now), p_preset, act_sampler.at_frame(g_now))
    if p_now > 1e-5:
        drift = _fbm_1d(t_sec * (0.42 * pace), seed, salt + 51) * max_deg * 0.30 * p_now
        val += drift

    return float(val)


def _eval_breathing_at(
    t_sec: float,
    fps: float,
    seed: int,
    pace: float,
    cfg: dict[str, Any],
    p_breath_sampler: _GlobalCurveSampler,
    act_sampler: _GlobalCurveSampler,
) -> tuple[float, float, float, float]:
    """Evaluate asymmetric living respiration + occasional spontaneous sighs.
    Returns (bob_y_iod, pitch_deg, nostril_flare, lip_part)."""
    g_now = max(0.0, t_sec * fps)
    p_eff = _effective_prob(p_breath_sampler.at_frame(g_now), cfg["probs"]["breathing"], act_sampler.at_frame(g_now))
    if p_eff <= 1e-6:
        return 0.0, 0.0, 0.0, 0.0

    # Organic breathing cycle with slight natural tempo drift (never metronomic!)
    bpm = cfg["breath_bpm"] * (0.75 + 0.35 * pace)
    freq_hz = max(0.08, bpm / 60.0)
    phase_jit = _smooth_noise_1d(t_sec * 0.18, seed, _SALT_NOISE_A) * 0.14
    cy = (t_sec * freq_hz + phase_jit) % 1.0

    # Asymmetric breath shape: 0..0.38 inhale rise, 0.38..0.82 soft exhale fall, 0.82..1.0 relaxed pause
    if cy < 0.38:
        b = _smoothstep(cy / 0.38)
    elif cy < 0.82:
        b = 1.0 - _smootherstep((cy - 0.38) / 0.44)
    else:
        b = 0.0
    # Center smoothly around 0.35 so exhale settles slightly downward
    b_signed = b - 0.32

    # Occasional spontaneous deeper sigh (slotted every ~6.5s)
    sigh_slot_sec = max(3.5, 6.5 / max(0.3, pace ** 0.5))
    sk0 = int(math.floor(t_sec / sigh_slot_sec))
    sigh_in = 0.0
    sigh_drop = 0.0
    for sk in range(sk0 - 1, sk0 + 2):
        if sk < 0:
            continue
        t_on = (sk + 0.20 + 0.55 * H.hash_float(seed, _SALT_SIGH, sk, 0)) * sigh_slot_sec
        if H.hash_float(seed, _SALT_SIGH, sk, 1) >= cfg["sigh_prob"] * p_eff:
            continue
        dt = t_sec - t_on
        if 0.0 <= dt < 2.2:
            # Inhale swell (0..0.7s) then slow relieved drop (0.7..2.0s)
            sigh_in = max(sigh_in, _asym_pulse(dt, 0.55, 0.12, 0.85))
            sigh_drop = max(sigh_drop, _asym_pulse(dt - 0.55, 0.35, 0.25, 0.90))

    # Vertical bob in canonical IOD units (negative = upward inhale lift)
    bob_y = (-b_signed * 0.022 - sigh_in * 0.018 + sigh_drop * 0.022) * p_eff
    # Gentle breathing pitch nod (+ = slight chin lift on inhale, - = soft drop on exhale in apply_25d_head_transform)
    pitch_deg = (b_signed * 0.95 + sigh_in * 1.1 - sigh_drop * 1.8) * p_eff
    # Subtle nostril flare on inhale
    nostril = (max(0.0, b) * 0.09 + sigh_in * 0.12) * p_eff
    # Gentle exhale lip parting on deeper breaths/sighs
    lip_part = (max(0.0, b - 0.55) * 0.04 + sigh_drop * 0.14) * p_eff

    return float(bob_y), float(pitch_deg), float(nostril), float(lip_part)


# ============================================================================ Goliath-308 Anatomical Application

def _measure_mouth_open_ratio(kps: np.ndarray, sc: np.ndarray) -> float:
    """Measure how open the incoming face_pose's mouth already is (inner-lip gap / mouth width)."""
    if sc[188] < 0.15 or sc[189] < 0.15 or sc[206] < 0.15 or sc[207] < 0.15:
        return 0.0
    mw = max(1e-3, float(np.linalg.norm(kps[189] - kps[188])))
    gap = float(np.linalg.norm(kps[207] - kps[206]))
    return gap / mw


def _apply_ambient_face_frame(
    base_kps: np.ndarray,
    base_sc: np.ndarray,
    *,
    blink_l: float,
    blink_r: float,
    eye_open_l: float,
    eye_open_r: float,
    squint_l: float,
    squint_r: float,
    gaze_x: float,
    gaze_y: float,
    brow_l: float,
    brow_r: float,
    brow_furrow: float,
    brow_worry: float,
    lip_press: float,
    lip_part: float,
    lip_smile: float,
    lip_smile_asym: float,
    lip_shift: float,
    lip_sneer: float,
    lip_quiver: float,
    nose_scrunch: float,
    pupil_mode: str = "derive_from_iris",
) -> tuple[np.ndarray, np.ndarray]:
    """Apply subtle anatomical ambient facial deltas in canonical cranial space."""
    o, x_ax, y_ax, s, _ = G.cranial_frame(base_kps, base_sc)
    uv = G.to_canonical(base_kps, o, x_ax, y_ax, s)
    sc = base_sc.copy()

    # ---- 1. Eyebrows: lift, furrow, and oblique inner worry raise ----
    for side, brow_up, brow_lo, crease, lift in (
        ("l", G.GROUPS["l_brow_upper"], G.GROUPS["l_brow_lower"], G.GROUPS["l_eye_crease"], brow_l),
        ("r", G.GROUPS["r_brow_upper"], G.GROUPS["r_brow_lower"], G.GROUPS["r_eye_crease"], brow_r),
    ):
        if abs(lift) < 1e-5 and abs(brow_furrow) < 1e-5 and abs(brow_worry) < 1e-5:
            continue
        sgn = 1.0 if side == "l" else -1.0
        for seq in (brow_up, brow_lo):
            n = len(seq)
            for j, idx in enumerate(seq):
                t = j / max(1, n - 1)  # 0 = inner, 1 = outer
                arch = 0.65 + 0.55 * math.sin(t * math.pi)
                inner_w = (1.0 - t) ** 1.55
                outer_w = t ** 1.4
                dy = -lift * 0.16 * arch
                dy += brow_furrow * 0.105 * inner_w
                dx = -sgn * (brow_furrow * 0.085 + brow_worry * 0.045) * inner_w
                # Oblique Darwinian worry/fear brow: inner corners pull UP, outer tail relaxes slightly down
                dy += (-brow_worry * 0.135 * inner_w) + (brow_worry * 0.032 * outer_w)
                uv[idx, 0] += dx
                uv[idx, 1] += dy
        for idx in crease:
            uv[idx, 1] += -lift * 0.042 + brow_furrow * 0.028 - brow_worry * 0.025

    # ---- 2. Eyes: blinks, widening, cheek-squint, lid-gaze tracking, and clamped saccade gaze ----
    for inner_i, outer_i, up_lid, crease, lo_lid, iris_ids, bl, e_op, sq in (
        (96, 97, G.GROUPS["l_eye_upper_lid"], G.GROUPS["l_eye_crease"], G.GROUPS["l_eye_lower_lid"], G.GROUPS["l_iris"], blink_l, eye_open_l, squint_l),
        (120, 121, G.GROUPS["r_eye_upper_lid"], G.GROUPS["r_eye_crease"], G.GROUPS["r_eye_lower_lid"], G.GROUPS["r_iris"], blink_r, eye_open_r, squint_r),
    ):
        c_in, c_out = uv[inner_i], uv[outer_i]
        eye_w = max(0.08, float(np.linalg.norm(c_out - c_in)))
        dx_eye = float(c_out[0] - c_in[0])
        dx_safe = dx_eye if abs(dx_eye) > 1e-5 else 1e-5
        lo_mean_y = float(np.mean(uv[lo_lid, 1]))
        up_mean_y = float(np.mean(uv[up_lid, 1]))
        eye_h = max(0.025, lo_mean_y - up_mean_y)

        def _prof(pt: np.ndarray) -> tuple[float, float]:
            u_t = float(np.clip((pt[0] - c_in[0]) / dx_safe, 0.0, 1.0))
            return u_t, float(c_in[1] * (1.0 - u_t) + c_out[1] * u_t)

        # Lid-follows-gaze coupling (upper lid gently drops when looking down, lifts when looking up)
        eff_open = e_op - gaze_y * 0.16

        # Apply gaze first so iris compression during blink tracks the live gaze center
        if abs(gaze_x) > 1e-5 or abs(gaze_y) > 1e-5:
            gx = float(np.clip(gaze_x, -1.20, 1.20)) * eye_w * 0.22
            gy = float(np.clip(gaze_y, -1.10, 1.10)) * eye_h * 0.36
            uv[iris_ids, 0] += gx
            uv[iris_ids, 1] += gy

        # Subtle widening or droop when not blinking
        if eff_open > 1e-5:
            wide = min(1.3, eff_open)
            for idx in up_lid:
                u_t, _ = _prof(uv[idx])
                uv[idx, 1] -= wide * 0.075 * math.sin(u_t * math.pi)
            for idx in crease:
                u_t, _ = _prof(uv[idx])
                uv[idx, 1] -= wide * 0.065 * math.sin(u_t * math.pi)
            for idx in lo_lid:
                u_t, _ = _prof(uv[idx])
                uv[idx, 1] += wide * 0.026 * math.sin(u_t * math.pi)
        elif eff_open < -1e-5:
            droop = min(0.85, -eff_open)
            for idx in up_lid:
                u_t, mid_y = _prof(uv[idx])
                meet_y = mid_y + (lo_mean_y - mid_y) * 0.42
                uv[idx, 1] = uv[idx, 1] * (1.0 - droop * 0.62) + meet_y * (droop * 0.62)
            for idx in crease:
                u_t, _ = _prof(uv[idx])
                uv[idx, 1] += droop * eye_h * 0.34 * math.sin(u_t * math.pi)

        # Lower-lid cheek squint / micro-flutter
        if sq > 1e-5:
            sq_c = min(1.2, sq)
            for idx in lo_lid:
                u_t, _ = _prof(uv[idx])
                uv[idx, 1] -= sq_c * 0.052 * math.sin(u_t * math.pi)

        # Blink closure (dominates cleanly over eye_open so blinks always seal cleanly!)
        if bl > 1e-5:
            b_c = min(1.0, bl)
            meet_bias = max(0.14, 0.44 - 0.24 * min(1.0, sq))
            for idx in up_lid:
                u_t, mid_y = _prof(uv[idx])
                meet_y = mid_y + (lo_mean_y - mid_y) * meet_bias
                uv[idx, 1] = uv[idx, 1] * (1.0 - b_c) + meet_y * b_c
            for idx in crease:
                u_t, _ = _prof(uv[idx])
                uv[idx, 1] += b_c * eye_h * 0.52 * math.sin(u_t * math.pi)
            for idx in lo_lid:
                u_t, mid_y = _prof(uv[idx])
                meet_y = mid_y + (lo_mean_y - mid_y) * meet_bias
                lo_pull = min(0.75, b_c * (0.34 + 0.32 * min(1.0, sq)))
                uv[idx, 1] = uv[idx, 1] * (1.0 - lo_pull) + meet_y * lo_pull
            ic = uv[iris_ids[0]].copy()
            for idx in iris_ids:
                uv[idx, 1] = ic[1] + (uv[idx, 1] - ic[1]) * max(0.05, 1.0 - b_c * 0.95)
                if b_c > 0.72:
                    sc[idx] *= max(0.0, 1.0 - (b_c - 0.72) / 0.24)

    # ---- 3. Subtle Lips & Jaw: press, exhale parting, micro-smile/asym, shift, sneer, quiver ----
    mc_x = 0.5 * float(uv[188, 0] + uv[189, 0])
    mc_y = 0.5 * float(uv[190, 1] + uv[191, 1])
    mw = max(0.14, float(abs(uv[189, 0] - uv[188, 0])))

    if lip_press > 1e-5:
        lp = min(1.2, lip_press)
        # Compress lips gently vertically toward mouth midline and slightly widen corners
        uv[_ALL_LIPS, 1] = mc_y + (uv[_ALL_LIPS, 1] - mc_y) * max(0.42, 1.0 - 0.42 * lp)
        uv[_ALL_LIPS, 0] = mc_x + (uv[_ALL_LIPS, 0] - mc_x) * (1.0 + 0.045 * lp)
        # Subtle chin-pad elevation when pressing lips together
        uv[76, 1] -= lp * 0.045
        uv[77, 1] -= lp * 0.025

    if abs(lip_smile) > 1e-5 or abs(lip_smile_asym) > 1e-5:
        for idx in _ALL_LIPS:
            x_rel = (float(uv[idx, 0]) - mc_x) / (0.5 * mw + 1e-6)
            d = min(1.0, abs(x_rel))
            w_c = d ** 1.35
            side_boost = 1.0 + (lip_smile_asym * math.copysign(1.0, x_rel) if abs(x_rel) > 0.05 else 0.0)
            s_loc = lip_smile + (lip_smile_asym * 0.65 * x_rel)
            uv[idx, 1] -= s_loc * 0.13 * w_c
            if s_loc > 0.0:
                uv[idx, 0] += math.copysign(1.0, x_rel) * s_loc * 0.08 * w_c * max(0.3, min(1.6, side_boost))
        if lip_smile > 0.04:
            uv[G.GROUPS["l_eye_lower_lid"] + G.GROUPS["r_eye_lower_lid"], 1] -= lip_smile * 0.018

    if lip_part > 1e-5:
        mo = min(1.0, lip_part)
        for idx in _LOWER_LIPS:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (0.5 * mw + 1e-6))
            arc = math.cos(d * math.pi * 0.45)
            uv[idx, 1] += mo * 0.36 * arc
        for idx in _UPPER_LIPS:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (0.5 * mw + 1e-6))
            arc = math.cos(d * math.pi * 0.45)
            uv[idx, 1] -= mo * 0.045 * arc
        uv[76, 1] += mo * 0.25
        uv[77, 1] += mo * 0.27

    if abs(lip_shift) > 1e-5:
        uv[_ALL_LIPS, 0] += lip_shift * 0.12
        uv[76, 0] += lip_shift * 0.06
        uv[77, 0] += lip_shift * 0.04

    if abs(lip_sneer) > 1e-5:
        side_sgn = 1.0 if lip_sneer > 0 else -1.0
        amt = min(1.2, abs(lip_sneer))
        for idx in _UPPER_LIPS:
            x_rel = ((float(uv[idx, 0]) - mc_x) / (0.5 * mw + 1e-6)) * side_sgn
            if x_rel > -0.15:
                w_sn = math.sin(min(1.0, max(0.0, (x_rel + 0.15) / 1.15)) * math.pi)
                uv[idx, 1] -= amt * 0.095 * w_sn
        # Same-side corner slight twitch pull
        c_ids = [189, 205] if side_sgn > 0 else [188, 204]
        uv[c_ids, 1] -= amt * 0.055
        uv[c_ids, 0] += side_sgn * amt * 0.022

    if abs(lip_quiver) > 1e-5:
        # Subtle lower-lip / chin micro-tremble (fear / nervous)
        q = float(np.clip(lip_quiver, -0.5, 0.5))
        for idx in _LOWER_LIPS:
            d = min(1.0, abs(float(uv[idx, 0]) - mc_x) / (0.5 * mw + 1e-6))
            uv[idx, 1] += q * 0.042 * math.cos(d * math.pi * 0.4)
        uv[76, 1] += q * 0.025

    # ---- 4. Subtle Nose Scrunch / Nostril Flare ----
    if nose_scrunch > 1e-5:
        ns = min(1.2, nose_scrunch)
        nb_c = uv[179].copy()
        uv[G.GROUPS["nose_base"], 1] -= ns * 0.052
        uv[G.GROUPS["nose_base"], 0] = nb_c[0] + (uv[G.GROUPS["nose_base"], 0] - nb_c[0]) * (1.0 + 0.13 * ns)
        uv[72, 1] -= ns * 0.028

    out_k = G.from_canonical(uv, o, x_ax, y_ax, s)
    out_k[:70] = base_kps[:70]
    out_k, sc = G.apply_pupil_mode(out_k, sc, mode=pupil_mode)
    G.sync_coarse_head(out_k, sc)
    return out_k, sc


# ============================================================================ Public Engine Entry Point

def run_ambient_face(
    face_pose: Any,
    preset: str = "natural_calm",
    total_frames: int = 0,
    fps: float = 16.0,
    seed: int = 42,
    blink_prob: Any = 0.50,
    gaze_prob: Any = 0.50,
    brow_prob: Any = 0.50,
    lip_prob: Any = 0.50,
    head_yaw_prob: Any = 0.50,
    head_pitch_prob: Any = 0.50,
    head_roll_prob: Any = 0.50,
    twitch_prob: Any = 0.50,
    breathing: Any = 0.50,
    intensity: Any = 1.0,
    pace: float = 1.0,
    mood_bias: Any = 0.35,
    head_max_deg: float = 8.0,
    eye_head_coupling: float = 0.45,
    asymmetry: float = 0.30,
    respect_existing_mouth: bool = True,
    depth_map: torch.Tensor | None = None,
    depth_strength: float = 1.0,
    invert_depth: bool = False,
    reconstruct_hidden_ear: bool = True,
    hide_occluded_ear: bool = True,
    envelope_f0_lock: bool = True,
    mix: Any = 1.0,
    start_frame: int = 0,
    activity_driver: Any = None,
    pupil_mode: str = "derive_from_iris",
    make_preview: bool = True,
) -> tuple[
    list[dict[str, Any]],
    list[float],
    list[float],
    list[float],
    list[float],
    list[float],
    str,
    torch.Tensor | None,
    dict[str, Any],
]:
    """Generate probability-driven ambient facial life + 3D head drift on a Sapiens2 raw_308 pose stream."""
    C.check_choice(preset, AMBIENT_PRESETS, "preset")
    C.check_choice(pupil_mode, G.PUPIL_MODES, "pupil_mode")

    kps_in, sc_in, cw, ch, fmt = G.parse_pose_keypoints(face_pose)
    if fmt != "raw_308":
        raise ValueError(f"Ambient Face Life requires Sapiens2 raw_308 face_pose (got {fmt})")

    sf = max(0, int(start_frame))
    fps_f = max(1.0, float(fps))
    seed_i = int(seed) & 0x7FFFFFFF
    cfg = PRESET_CONFIGS[preset]
    hint = str(cfg["prompt_hint"])
    warnings: list[str] = []

    # Determine output frame count: explicit >0, else match multi-frame pose or longest curve, else 81
    if int(total_frames) > 0:
        F_len = int(total_frames)
    else:
        max_len = max(
            [kps_in.shape[0]]
            + [
                C.length_of(v)
                for v in (
                    blink_prob, gaze_prob, brow_prob, lip_prob,
                    head_yaw_prob, head_pitch_prob, head_roll_prob,
                    twitch_prob, breathing, intensity, mood_bias, mix, activity_driver,
                )
            ]
        )
        F_len = int(max_len) if max_len > 1 else 81

    c_mix = C.resolve(mix, sf, F_len, lo=0.0, hi=1.0, what="mix", warnings=warnings)
    if c_mix.is_zero():
        zeros = [0.0] * F_len
        if F_len == kps_in.shape[0] and isinstance(face_pose, list):
            seq_out = face_pose
        else:
            idx_map = np.minimum(np.arange(F_len), kps_in.shape[0] - 1)
            seq_out = G.build_raw308_sequence(kps_in[idx_map], sc_in[idx_map], cw, ch)
            G.preserve_frame_meta(face_pose, seq_out)
        stats = {
            "frames": F_len, "fps": fps_f, "canvas": f"{cw}x{ch}", "preset": preset, "seed": seed_i,
            "depth": "bypass", "blinks": 0, "saccades": 0, "brows": 0, "lips": 0, "twitches": 0,
            "yaw_range": "0.0..0.0deg", "pitch_range": "0.0..0.0deg", "roll_range": "0.0..0.0deg",
            "mix": "0 (bypass)", "warnings": warnings,
        }
        return seq_out, zeros, zeros, zeros, zeros, zeros, hint, None, stats

    # Build chunk-exact global curve samplers for slotted probabilities & activity
    s_blink = _GlobalCurveSampler(blink_prob, 0.0, 1.0, "blink_prob", warnings)
    s_gaze = _GlobalCurveSampler(gaze_prob, 0.0, 1.0, "gaze_prob", warnings)
    s_brow = _GlobalCurveSampler(brow_prob, 0.0, 1.0, "brow_prob", warnings)
    s_lip = _GlobalCurveSampler(lip_prob, 0.0, 1.0, "lip_prob", warnings)
    s_yaw = _GlobalCurveSampler(head_yaw_prob, 0.0, 1.0, "head_yaw_prob", warnings)
    s_pitch = _GlobalCurveSampler(head_pitch_prob, 0.0, 1.0, "head_pitch_prob", warnings)
    s_roll = _GlobalCurveSampler(head_roll_prob, 0.0, 1.0, "head_roll_prob", warnings)
    s_twitch = _GlobalCurveSampler(twitch_prob, 0.0, 1.0, "twitch_prob", warnings)
    s_breath = _GlobalCurveSampler(breathing, 0.0, 1.0, "breathing", warnings)
    s_act = _GlobalCurveSampler(activity_driver, 0.0, 2.5, "activity_driver", warnings)

    c_int = C.resolve(intensity, sf, F_len, lo=0.0, hi=2.5, what="intensity", warnings=warnings)
    c_bias = C.resolve(mood_bias, sf, F_len, lo=0.0, hi=1.5, what="mood_bias", warnings=warnings)
    eff_pace = float(np.clip(pace, 0.25, 3.0)) * cfg["pace"]

    asym = float(np.clip(asymmetry, 0.0, 1.0))
    eh_cpl = float(np.clip(eye_head_coupling, 0.0, 1.0))
    max_deg = max(0.0, float(head_max_deg))

    # Precompute subject's 3D head rig (+ optional depth map + hidden ear reconstruction)
    rig = EHead._build_3d_head_rig(
        kps_in[0], sc_in[0], cw, ch,
        depth_map=depth_map,
        depth_strength=depth_strength,
        invert_depth=invert_depth,
        reconstruct_hidden_ear=reconstruct_hidden_ear,
    )

    out_k = np.zeros((F_len, G.NUM_KEYPOINTS, 2), dtype=np.float32)
    out_s = np.zeros((F_len, G.NUM_KEYPOINTS), dtype=np.float32)

    blink_out: list[float] = []
    gaze_x_out: list[float] = []
    yaw_out: list[float] = []
    pitch_out: list[float] = []
    roll_out: list[float] = []

    # Preview plot tracks (0..1 normalized for multi-lane on-node preview)
    tr_gaze_mag: list[float] = []
    tr_brow_mag: list[float] = []
    tr_lip_mag: list[float] = []
    tr_twitch_mag: list[float] = []
    tr_head_mag: list[float] = []

    # Event counters for transparent diagnostics
    blink_slots: set[int] = set()
    gaze_slots: set[int] = set()
    brow_slots: set[int] = set()
    lip_slots: set[int] = set()
    twitch_slots: set[int] = set()

    preset_bias = cfg["bias"]
    hx_mul, hp_mul, hr_mul = cfg["head_scale"]
    sharp = cfg["head_sharpness"]

    for t in range(F_len):
        g_idx = sf + t
        t_sec = float(g_idx) / fps_f
        src_t = min(kps_in.shape[0] - 1, t)
        bk, bs = kps_in[src_t], sc_in[src_t]

        m = float(c_mix[t])
        inten = float(c_int[t])
        mb = float(c_bias[t])

        # Smooth frame-0 lock ramp over frames 0..4 so I2V frame 0 stays bit-exact to target portrait
        if envelope_f0_lock and g_idx < 4:
            f0_env = _smoothstep(float(g_idx) / 4.0)
        else:
            f0_env = 1.0

        eff_w = f0_env * inten
        if m <= 1e-6 or eff_w <= 1e-6:
            out_k[t] = bk
            out_s[t] = bs
            blink_out.append(0.0)
            gaze_x_out.append(0.0)
            yaw_out.append(0.0)
            pitch_out.append(0.0)
            roll_out.append(0.0)
            tr_gaze_mag.append(0.0)
            tr_brow_mag.append(0.0)
            tr_lip_mag.append(0.0)
            tr_twitch_mag.append(0.0)
            tr_head_mag.append(0.0)
            continue

        # 1. Gaze saccades (live + lagged for eye-leads-head biomechanical coupling!)
        gx, gy, _, g_slot = _eval_gaze_at(t_sec, fps_f, seed_i, eff_pace, cfg, s_gaze, s_act)
        if abs(gx) > 0.10 or abs(gy) > 0.10:
            gaze_slots.add(g_slot)

        if eh_cpl > 1e-4 and t_sec > 0.14:
            gx_lag, gy_lag, _, _ = _eval_gaze_at(t_sec - 0.14, fps_f, seed_i, eff_pace, cfg, s_gaze, s_act)
        else:
            gx_lag, gy_lag = 0.0, 0.0

        # 2. Blinks (with slot-constant gaze-shift reflex boost)
        bl_l, bl_r, bl_cheek, b_fired = _eval_blink_at(
            t_sec, fps_f, seed_i, eff_pace, cfg, s_blink, s_gaze, s_act, asym, eh_cpl,
        )
        blink_slots.update(b_fired)

        # 3. Brows
        br_l, br_r, br_fur, br_wor, br_fired = _eval_brow_at(
            t_sec, fps_f, seed_i, eff_pace, cfg, s_brow, s_act, asym,
        )
        brow_slots.update(br_fired)

        # 4. Subtle lips
        lip_d, lp_fired = _eval_lip_at(t_sec, fps_f, seed_i, eff_pace, cfg, s_lip, s_act, asym)
        lip_slots.update(lp_fired)

        # 5. Micro-tics, flutters & startle flinches
        tw_d, tw_fired = _eval_twitch_at(t_sec, fps_f, seed_i, eff_pace, cfg, s_twitch, s_act, asym)
        twitch_slots.update(tw_fired)

        # 6. Living breathing & sighs
        br_bob_y, br_pitch, br_nostril, br_lip_part = _eval_breathing_at(
            t_sec, fps_f, seed_i, eff_pace, cfg, s_breath, s_act,
        )

        # 7. 3D Head wander (yaw, pitch, roll) + eye-lead coupling + breathing + micro-flinches
        yaw_w = _eval_head_axis_wander(
            t_sec, fps_f, seed_i, _SALT_YAW, eff_pace, cfg["probs"]["yaw"], sharp, max_deg * hx_mul, s_yaw, s_act,
        )
        pitch_w = _eval_head_axis_wander(
            t_sec, fps_f, seed_i, _SALT_PITCH, eff_pace, cfg["probs"]["pitch"], sharp, max_deg * 0.75 * hp_mul, s_pitch, s_act,
            nod_bias=(preset in ("attentive_listening", "sleepy_bored", "sad_melancholic")),
        )
        roll_w = _eval_head_axis_wander(
            t_sec, fps_f, seed_i, _SALT_ROLL, eff_pace, cfg["probs"]["roll"], sharp, max_deg * 0.85 * hr_mul, s_roll, s_act,
        )

        # Smooth region gates so setting any channel slider to 0.0 cleanly mutes that region with zero pop
        act_now = s_act.at_frame(g_idx)
        p_yaw_now = _effective_prob(s_yaw.at_frame(g_idx), cfg["probs"]["yaw"], act_now)
        p_pit_now = _effective_prob(s_pitch.at_frame(g_idx), cfg["probs"]["pitch"], act_now)
        p_roll_now = _effective_prob(s_roll.at_frame(g_idx), cfg["probs"]["roll"], act_now)
        p_lip_now = _effective_prob(s_lip.at_frame(g_idx), cfg["probs"]["lip"], act_now)
        p_brow_now = _effective_prob(s_brow.at_frame(g_idx), cfg["probs"]["brow"], act_now)
        p_blink_now = _effective_prob(s_blink.at_frame(g_idx), cfg["probs"]["blink"], act_now)
        p_gaze_now = _effective_prob(s_gaze.at_frame(g_idx), cfg["probs"]["gaze"], act_now)
        p_tw_now = _effective_prob(s_twitch.at_frame(g_idx), cfg["probs"]["twitch"], act_now)

        yaw_gate = min(1.0, p_yaw_now / 0.12)
        pit_gate = min(1.0, p_pit_now / 0.12)
        roll_gate = min(1.0, p_roll_now / 0.12)
        lip_gate = min(1.0, p_lip_now / 0.12)
        brow_gate = min(1.0, p_brow_now / 0.12)
        eye_gate = min(1.0, max(p_blink_now, p_gaze_now, p_tw_now) / 0.12)

        yaw_from_gaze = gx_lag * max_deg * 0.55 * eh_cpl
        # Looking down (+gaze_y) pitches chin down (-pitch_deg in apply_25d_head_transform)
        pitch_from_gaze = -gy_lag * max_deg * 0.35 * eh_cpl

        tot_yaw = (yaw_w + (yaw_from_gaze + tw_d["flinch_yaw"]) * yaw_gate) * eff_w
        tot_pitch = (
            pitch_w + (pitch_from_gaze + br_pitch + tw_d["flinch_pitch"] + cfg["pitch_bias_deg"] * mb) * pit_gate
        ) * eff_w
        tot_roll = (roll_w + tw_d["flinch_roll"] * roll_gate) * eff_w
        # Gentle organic horizontal micro-sway coupled to roll + vertical breathing bob
        tot_dx = tot_roll * 0.0028
        tot_dy = br_bob_y * eff_w

        # Respect already-open mouth (e.g. when layered after Voice Lipsync!)
        mouth_guard = 1.0
        if respect_existing_mouth:
            m_ratio = _measure_mouth_open_ratio(bk, bs)
            if m_ratio > 0.07:
                mouth_guard = max(0.12, 1.0 - (m_ratio - 0.07) / 0.16)

        # Combine preset resting mood_bias + stochastic events (all scaled cleanly by f0_env & intensity)
        mb_w = mb * eff_w
        brow_cock_b = float(preset_bias.get("brow_cock", 0.0)) * mb_w * brow_gate
        cock_sgn = 1.0 if (seed_i % 2 == 0) else -1.0

        # Blink-coupled brow micro-dip & eyelid flutter
        bl_peak = max(bl_l, bl_r)
        brow_blink_dip = -bl_peak * 0.075

        f_brow_l = (br_l + tw_d["brow_l"] + brow_blink_dip) * eff_w + float(preset_bias.get("brow_lift", 0.0)) * mb_w * brow_gate + brow_cock_b * (1.0 if cock_sgn > 0 else -0.35)
        f_brow_r = (br_r + tw_d["brow_r"] + brow_blink_dip) * eff_w + float(preset_bias.get("brow_lift", 0.0)) * mb_w * brow_gate + brow_cock_b * (1.0 if cock_sgn < 0 else -0.35)
        f_furrow = br_fur * eff_w + float(preset_bias.get("brow_furrow", 0.0)) * mb_w * brow_gate
        f_worry = br_wor * eff_w + float(preset_bias.get("brow_worry", 0.0)) * mb_w * brow_gate

        # Blinks keep full anatomical closure regardless of subtle intensity (unless intensity < 0.35)
        blink_scale = f0_env * min(1.0, max(0.0, inten * 1.25))
        f_blink_l = min(1.0, (bl_l + tw_d["lid_l"] * 0.65) * blink_scale)
        f_blink_r = min(1.0, (bl_r + tw_d["lid_r"] * 0.65) * blink_scale)

        base_e_open = float(preset_bias.get("eye_open", 0.0)) * mb_w * eye_gate + tw_d["flinch_wide"] * eff_w
        f_squint_l = (bl_cheek + tw_d["cheek_l"]) * eff_w + float(preset_bias.get("squint", 0.0)) * mb_w * eye_gate
        f_squint_r = (bl_cheek + tw_d["cheek_r"]) * eff_w + float(preset_bias.get("squint", 0.0)) * mb_w * eye_gate

        f_lip_press = (lip_d["press"] * eff_w + float(preset_bias.get("lip_press", 0.0)) * mb_w * lip_gate) * mouth_guard
        f_lip_part = ((lip_d["part"] + br_lip_part * lip_gate) * eff_w + float(preset_bias.get("mouth_open", 0.0)) * mb_w * lip_gate) * mouth_guard
        f_lip_smile = lip_d["smile"] * eff_w + float(preset_bias.get("smile", 0.0)) * mb_w * lip_gate
        f_lip_asym = lip_d["smile_asym"] * eff_w
        f_lip_shift = lip_d["shift"] * eff_w * mouth_guard
        f_lip_sneer = (lip_d["sneer"] + tw_d["sneer"] * lip_gate) * eff_w
        f_lip_quiver = lip_d["quiver"] * eff_w
        f_nose = (br_nostril + tw_d["nose"]) * eff_w + float(preset_bias.get("nose_scrunch", 0.0)) * mb_w * eye_gate

        # Stage 1: Canonical facial micro-deformations
        fk, fs = _apply_ambient_face_frame(
            bk, bs,
            blink_l=f_blink_l,
            blink_r=f_blink_r,
            eye_open_l=base_e_open,
            eye_open_r=base_e_open,
            squint_l=f_squint_l,
            squint_r=f_squint_r,
            gaze_x=gx * eff_w,
            gaze_y=gy * eff_w,
            brow_l=f_brow_l,
            brow_r=f_brow_r,
            brow_furrow=f_furrow,
            brow_worry=f_worry,
            lip_press=f_lip_press,
            lip_part=f_lip_part,
            lip_smile=f_lip_smile,
            lip_smile_asym=f_lip_asym,
            lip_shift=f_lip_shift,
            lip_sneer=f_lip_sneer,
            lip_quiver=f_lip_quiver,
            nose_scrunch=f_nose,
            pupil_mode=pupil_mode,
        )

        # Stage 2: 3D skull-pivot head motion (depth-guided + hidden-ear reveal)
        hk, hs = EHead.apply_25d_head_transform(
            fk, fs,
            yaw_deg=tot_yaw,
            pitch_deg=tot_pitch,
            roll_deg=tot_roll,
            shift_x_iod=tot_dx,
            shift_y_iod=tot_dy,
            scale_mul=1.0,
            hide_occluded_ear=hide_occluded_ear,
            pupil_mode=pupil_mode,
            rig=rig,
            depth_strength=depth_strength,
        )

        if m >= 1.0 - 1e-6:
            out_k[t] = hk
            out_s[t] = hs
        else:
            out_k[t] = bk * (1.0 - m) + hk * m
            out_s[t] = bs * (1.0 - m) + hs * m

        blink_out.append(float(max(f_blink_l, f_blink_r) * m))
        gaze_x_out.append(float(gx * eff_w * m))
        yaw_out.append(float(tot_yaw * m))
        pitch_out.append(float(tot_pitch * m))
        roll_out.append(float(tot_roll * m))

        # Populate normalized 0..1 activity tracks for on-node multi-lane preview
        tr_gaze_mag.append(float(min(1.0, math.hypot(gx, gy) * eff_w * m)))
        tr_brow_mag.append(float(min(1.0, (abs(f_brow_l) + abs(f_brow_r) + abs(f_furrow) + abs(f_worry)) * 0.9 * m)))
        tr_lip_mag.append(float(min(1.0, (abs(f_lip_press) + abs(f_lip_part) * 2.0 + abs(f_lip_smile) + abs(f_lip_shift) + abs(f_lip_quiver) * 2.0) * 1.4 * m)))
        tr_twitch_mag.append(float(min(1.0, tw_d["energy"] * eff_w * m)))
        head_norm = math.sqrt(tot_yaw * tot_yaw + tot_pitch * tot_pitch + tot_roll * tot_roll) / max(3.0, max_deg * 1.2)
        tr_head_mag.append(float(min(1.0, head_norm * m)))

    seq = G.build_raw308_sequence(out_k, out_s, cw, ch)
    G.preserve_frame_meta(face_pose, seq)

    preview: torch.Tensor | None = None
    if make_preview:
        header = f"ambient_face | {preset} | {F_len}f @ {fps_f:g}fps | seed={seed_i}"
        bands = [
            ("BLINK", blink_out, (70, 210, 235)),
            ("GAZE", tr_gaze_mag, (146, 200, 46)),
            ("BROW", tr_brow_mag, (235, 185, 65)),
            ("LIP", tr_lip_mag, (213, 85, 85)),
            ("TWITCH", tr_twitch_mag, (205, 95, 225)),
            ("HEAD 3D", tr_head_mag, (95, 165, 245)),
        ]
        preview = P.plot_music_bands(bands, width=560, lane_h=34, fps=fps_f, header=header)

    stats = {
        "frames": F_len,
        "fps": fps_f,
        "canvas": f"{cw}x{ch}",
        "preset": preset,
        "seed": seed_i,
        "depth": rig["depth_src"],
        "ear_synth": rig["synth_side"],
        "blinks": len(blink_slots),
        "saccades": len(gaze_slots),
        "brows": len(brow_slots),
        "lips": len(lip_slots),
        "twitches": len(twitch_slots),
        "yaw_range": f"{min(yaw_out):.1f}..{max(yaw_out):.1f}deg",
        "pitch_range": f"{min(pitch_out):.1f}..{max(pitch_out):.1f}deg",
        "roll_range": f"{min(roll_out):.1f}..{max(roll_out):.1f}deg",
        "mix": c_mix.describe(),
        "warnings": warnings,
    }
    return seq, blink_out, gaze_x_out, yaw_out, pitch_out, roll_out, hint, preview, stats
