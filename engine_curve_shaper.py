"""SYSTMS-POSE engine_curve_shaper -- Musical & procedural FLOAT curve tweaker.
Sits between Music Band Drivers (or any FLOAT curve) and any SYSTMS-POSE animatable widget to provide:
  - Per-feature strength scaling (including head-rotation angles and large custom curves)
  - Unipolar inversion (1 - x) and falling-edge drop pulses (trigger when a feature drops)
  - Beat-alternating bipolar modes (bipolar_alternate, bipolar_swing, bipolar_centered, bipolar_random)
    so pupils, mouth_shift_x, brow_wave, and head yaw/roll move naturally on BOTH sides of 0
  - Instant companion `inverted` output so one node can drive paired opposites (e.g. brows UP + eyes CLOSED)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .core import curves as C
from .core import hashing as H
from .core import plot as Pl

SHAPER_MODES = (
    "scale",
    "invert",
    "drop_pulse",
    "bipolar_alternate",
    "bipolar_swing",
    "bipolar_centered",
    "bipolar_random",
)


def _detect_hit_segments(x: np.ndarray, thresh: float) -> list[tuple[int, int, int]]:
    """Find contiguous pulse regions (start, peak, end) where x rises above thresh with hysteresis."""
    n = len(x)
    if n == 0:
        return []
    hi_t = float(np.clip(thresh, 0.02, 0.98))
    lo_t = hi_t * 0.55
    segs: list[tuple[int, int, int]] = []
    active = False
    s0 = 0
    for i in range(n):
        v = float(x[i])
        if not active:
            if v >= hi_t:
                active = True
                # Walk back to local valley so full attack ramp shares the same sign!
                s0 = i
                while s0 > 0 and x[s0 - 1] <= x[s0] and x[s0 - 1] > 1e-4:
                    s0 -= 1
        else:
            if v < lo_t:
                # Walk forward to local valley so full decay tail shares the same sign!
                e1 = i
                while e1 < n - 1 and x[e1 + 1] < x[e1] and x[e1] > 1e-4:
                    e1 += 1
                pk = s0 + int(np.argmax(x[s0:e1 + 1]))
                segs.append((s0, pk, e1))
                active = False
    if active:
        pk = s0 + int(np.argmax(x[s0:n]))
        segs.append((s0, pk, n - 1))
    return segs


def _make_bipolar_alternate(x: np.ndarray, thresh: float, random_sign: bool = False, seed: int = 0) -> np.ndarray:
    """Each detected hit alternates +1 / -1 (or deterministic seeded +/-1), resting cleanly at 0 between hits."""
    n = len(x)
    if n == 0:
        return x.copy()
    segs = _detect_hit_segments(x, thresh)
    if not segs:
        return x.copy()

    # Assign continuous sign envelope changing at midpoints between consecutive peaks so
    # zero-crossings always happen in the quiet valleys (never mid-peak!).
    signs = np.ones(n, dtype=np.float64)
    hit_signs: list[float] = []
    for k in range(len(segs)):
        if random_sign:
            sgn = 1.0 if H.hash_float(int(seed), k, 9137) >= 0.5 else -1.0
            # Avoid 3 identical directions in a row so movement stays lively
            if k >= 2 and sgn == hit_signs[-1] == hit_signs[-2]:
                sgn = -sgn
        else:
            sgn = 1.0 if (k % 2 == 0) else -1.0
        hit_signs.append(sgn)

    # Boundaries between hits = minimum-value valley frame between peak[k] and peak[k+1]
    bounds = [0]
    for k in range(len(segs) - 1):
        p0 = segs[k][1]
        p1 = segs[k + 1][1]
        if p1 > p0 + 1:
            valley = p0 + 1 + int(np.argmin(x[p0 + 1:p1]))
        else:
            valley = (p0 + p1) // 2
        bounds.append(valley)
    bounds.append(n)

    for k, sgn in enumerate(hit_signs):
        b0, b1 = bounds[k], bounds[k + 1]
        signs[b0:b1] = sgn
    return x * signs


def _make_bipolar_swing(x: np.ndarray, thresh: float, hold_smooth: float = 0.25) -> np.ndarray:
    """Pendulum groove: starts at 0 on frame 0, then swings and holds alternately between +1 and -1
    at every beat peak (smoothly transitioning right into each hit)."""
    n = len(x)
    if n == 0:
        return x.copy()
    segs = _detect_hit_segments(x, thresh)
    if not segs:
        return np.zeros(n, dtype=np.float64)

    # Keyframes at frame 0 (0.0) and each hit peak (+/- peak_amp) with smooth 2-3f S-curve swings
    out = np.zeros(n, dtype=np.float64)
    keys: list[tuple[int, float]] = [(0, 0.0)]
    for k, (s0, pk, e1) in enumerate(segs):
        sgn = 1.0 if (k % 2 == 0) else -1.0
        amp = float(np.clip(x[pk], 0.0, 1.0))
        prev_f, prev_val = keys[-1]
        # Start the pendulum swing 2..3 frames ahead of peak (or at s0 if earlier) for natural ease-in
        ramp_start = max(prev_f + 1, min(s0, pk - 3))
        if ramp_start > prev_f and ramp_start < pk:
            keys.append((ramp_start, prev_val))
        if pk > keys[-1][0]:
            keys.append((pk, sgn * amp))
        else:
            keys[-1] = (pk, sgn * amp)
    if keys[-1][0] < n - 1:
        keys.append((n - 1, keys[-1][1]))

    # Smoothstep interpolation between keys (already C1 smooth, lands at exact 100% on every peak!)
    for k in range(len(keys) - 1):
        f0, v0 = keys[k]
        f1, v1 = keys[k + 1]
        if f1 <= f0:
            out[f0] = v1
            continue
        ts = np.linspace(0.0, 1.0, f1 - f0 + 1)
        u = ts * ts * (3.0 - 2.0 * ts)
        out[f0:f1 + 1] = v0 + (v1 - v0) * u
    out[0] = 0.0
    return out


def _make_drop_pulse(x: np.ndarray, thresh: float) -> np.ndarray:
    """Fires a clean 0..1 pulse specifically when the driving curve DROPS after a hit
    (stays 0 during long quiet sections, unlike plain 1-x invert)."""
    n = len(x)
    if n == 0:
        return x.copy()
    segs = _detect_hit_segments(x, thresh)
    if not segs:
        return np.zeros(n, dtype=np.float64)

    out = np.zeros(n, dtype=np.float64)
    for k, (s0, pk, e1) in enumerate(segs):
        pk_val = float(x[pk])
        # Pulse activates as the curve falls from peak down toward the valley, peaking at the drop!
        next_start = segs[k + 1][0] if k + 1 < len(segs) else min(n - 1, e1 + 6)
        drop_len = max(2, min(8, next_start - pk))
        for dt in range(1, drop_len + 1):
            fi = pk + dt
            if fi >= n:
                break
            drop_amt = max(0.0, pk_val - float(x[fi])) / max(1e-5, pk_val)
            # Fade gently back to 0 after the drop settles
            env = math.sin(math.pi * min(1.0, dt / float(drop_len))) ** 0.7
            out[fi] = max(out[fi], float(np.clip(drop_amt * env * pk_val, 0.0, 1.0)))
    return out


def shape_curve(
    curve: Any,
    mode: str = "scale",
    strength: float = 1.0,
    bias: float = 0.0,
    gamma: float = 1.0,
    smooth: float = 0.0,
    timing_offset_frames: float = 0.0,
    trigger_threshold: float = 0.35,
    clamp_min: float = -10000.0,
    clamp_max: float = 10000.0,
    seed: int = 0,
) -> tuple[list[float], list[float], torch.Tensor, dict[str, Any]]:
    """Shape a SYSTMS FLOAT curve and also return its companion inverted/opposite curve + preview plot."""
    C.check_choice(mode, SHAPER_MODES, "mode")
    raw = C.to_array(curve, what="curve")
    n = int(raw.size)
    if n == 0:
        raw = np.zeros((1,), dtype=np.float64)
        n = 1

    # Optional sub-frame timing shift (+N = earlier/lead, -N = delayed)
    t_off = float(timing_offset_frames)
    if abs(t_off) > 1e-5 and n > 1:
        q = np.clip(np.arange(n, dtype=np.float64) + t_off, 0.0, float(n - 1))
        x = np.interp(q, np.arange(n, dtype=np.float64), raw)
    else:
        x = raw.copy()

    # Optional contrast gamma (sign-preserving so already-bipolar curves work cleanly too)
    gam = max(0.1, float(gamma))
    if abs(gam - 1.0) > 1e-4:
        x = np.sign(x) * np.power(np.abs(x), gam)

    # Mode transform (normalized unit range before strength/bias)
    if mode == "scale":
        shaped = x.copy()
        inv_unit = 1.0 - np.clip(x, 0.0, 1.0) if float(np.min(x)) >= -1e-4 else -x
    elif mode == "invert":
        x01 = np.clip(x, 0.0, 1.0) if float(np.min(x)) >= -1e-4 else (x + 1.0) * 0.5
        shaped = 1.0 - x01
        inv_unit = x01
    elif mode == "drop_pulse":
        shaped = _make_drop_pulse(np.clip(x, 0.0, 1.0), trigger_threshold)
        inv_unit = np.clip(x, 0.0, 1.0)
    elif mode == "bipolar_alternate":
        shaped = _make_bipolar_alternate(np.clip(x, 0.0, 1.0), trigger_threshold, random_sign=False, seed=seed)
        inv_unit = -shaped
    elif mode == "bipolar_swing":
        shaped = _make_bipolar_swing(np.clip(x, 0.0, 1.0), trigger_threshold)
        inv_unit = -shaped
    elif mode == "bipolar_centered":
        x01 = np.clip(x, 0.0, 1.0)
        shaped = x01 * 2.0 - 1.0
        inv_unit = -shaped
    else:  # bipolar_random
        shaped = _make_bipolar_alternate(np.clip(x, 0.0, 1.0), trigger_threshold, random_sign=True, seed=seed)
        inv_unit = -shaped

    if float(smooth) > 1e-4 and n > 1:
        shaped = C.smooth_1d(shaped, float(smooth))
        inv_unit = C.smooth_1d(inv_unit, float(smooth))

    st_v = float(strength)
    bi_v = float(bias)
    c_lo, c_hi = min(float(clamp_min), float(clamp_max)), max(float(clamp_min), float(clamp_max))

    out = np.clip(shaped * st_v + bi_v, c_lo, c_hi)
    inv_out = np.clip(inv_unit * st_v + bi_v, c_lo, c_hi)

    hdr = f"shaper | {mode} | str={st_v:g} bias={bi_v:g} | out {float(out.min()):.2g}..{float(out.max()):.2g}"
    preview = Pl.plot_shaper_curve(raw.tolist(), out.tolist(), inv_out.tolist(), header=hdr)

    stats = {
        "frames": n,
        "mode": mode,
        "strength": round(st_v, 3),
        "bias": round(bi_v, 3),
        "out_range": f"{float(out.min()):.3g}..{float(out.max()):.3g}",
        "inv_range": f"{float(inv_out.min()):.3g}..{float(inv_out.max()):.3g}",
        "lead": f"{t_off:+.2f}f" if abs(t_off) > 1e-4 else None,
    }
    return out.tolist(), inv_out.tolist(), preview, stats
