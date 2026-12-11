"""SYSTMS-POSE engine_camera_motion -- Independent virtual camera motion rig for Sapiens2
raw_308 pose sequences (face-only AND full-body, preserving curved 3D bone splines & tongue).

Supports:
  - Per-axis min/max bounds: zoom (perceptual log-space), pan X/Y, and Dutch roll
  - 10 camera motion modes: bounce, step_in, step_out, step_ping_pong, push_in, pull_out,
    punch_hit, whip_cut, drift, direct_driver
  - Beat-triggered sharp stepped zooms via optional driver curve (Music Band Drivers / Curve Shaper)
    with cycle_frames controlling how spread out the steps climb before snapping back out
  - 13 curated cinematography & music-video presets (including handheld, handheld_intense,
    beat_step_zoom_in/out/ping_pong, beat_punch_zoom, cinematic_push_in/pull_out, whip_cut_beats,
    vertigo_dolly, dutch_sway, floating_gimbal, and custom)
  - Composable organic multi-octave handheld shake + beat impact recoil
  - Optional 2.5D optical dolly-zoom perspective parallax (Vertigo effect)
  - Smart framing pivots (face_center, eyes_track gimbal, mouth_center, body_center, frame_center, custom_xy)

100% deterministic and chunk-exact across start_frame splits.
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch

from . import engine_curve_shaper as EShape
from . import engine_head_motion as EHead
from .core import curves as C
from .core import goliath308 as G
from .core import hashing as H
from .core import plot as P

CAMERA_PRESETS: tuple[str, ...] = (
    "custom",
    "handheld",
    "handheld_intense",
    "beat_step_zoom_in",
    "beat_step_zoom_out",
    "beat_step_ping_pong",
    "beat_punch_zoom",
    "cinematic_push_in",
    "cinematic_pull_out",
    "whip_cut_beats",
    "vertigo_dolly",
    "dutch_sway",
    "floating_gimbal",
)

MOTION_MODES: tuple[str, ...] = (
    "bounce",
    "step_in",
    "step_out",
    "step_ping_pong",
    "push_in",
    "pull_out",
    "punch_hit",
    "whip_cut",
    "drift",
    "direct_driver",
)

EASE_MODES: tuple[str, ...] = (
    "ease_in_out_cubic",
    "ease_out_expo",
    "ease_out_back",
    "ease_in_out_sine",
    "snappy_whip",
    "linear",
)

ANCHOR_MODES: tuple[str, ...] = (
    "face_center",
    "eyes_track",
    "mouth_center",
    "body_center",
    "frame_center",
    "custom_xy",
)

# Deterministic hashing salts
_SALT_DRIFT_Z = 2101
_SALT_DRIFT_X = 2202
_SALT_DRIFT_Y = 2303
_SALT_DRIFT_R = 2404
_SALT_SHAKE_X = 2505
_SALT_SHAKE_Y = 2606
_SALT_SHAKE_R = 2707
_SALT_SHAKE_Z = 2808
_SALT_CUT = 2909
_SALT_IMP = 3010

PRESET_CONFIGS: dict[str, dict[str, Any]] = {
    "custom": {
        "mode": None,
        "prompt_hint": "controlled dynamic camera framing with smooth zoom, pan, and roll movement",
    },
    "handheld": {
        "mode": "drift",
        "zoom": (0.97, 1.06),
        "pan_x": (-0.038, 0.038),
        "pan_y": (-0.028, 0.028),
        "roll": (-2.4, 2.4),
        "shake": 0.70,
        "shake_freq": 1.05,
        "impact_shake": 0.0,
        "dolly_perspective": 0.05,
        "ease": "ease_in_out_sine",
        "overshoot": 0.0,
        "prompt_hint": (
            "organic documentary handheld camera feel with natural operator breathing sway, "
            "subtle lens float, and gentle micro-stabilization drift"
        ),
    },
    "handheld_intense": {
        "mode": "drift",
        "zoom": (0.96, 1.12),
        "pan_x": (-0.065, 0.065),
        "pan_y": (-0.050, 0.050),
        "roll": (-4.5, 4.5),
        "shake": 1.15,
        "shake_freq": 1.65,
        "impact_shake": 0.25,
        "dolly_perspective": 0.12,
        "ease": "ease_in_out_sine",
        "overshoot": 0.0,
        "prompt_hint": (
            "urgent kinetic handheld camera movement with restless shoulder jolts, "
            "nervous framing drift, micro-shake, and dynamic Dutch tilt sway"
        ),
    },
    "beat_step_zoom_in": {
        "mode": "step_in",
        "zoom": (1.00, 1.55),
        "pan_x": (-0.015, 0.015),
        "pan_y": (-0.010, 0.010),
        "roll": (-2.5, 2.5),
        "shake": 0.10,
        "shake_freq": 1.0,
        "impact_shake": 0.35,
        "dolly_perspective": 0.12,
        "ease": "ease_out_expo",
        "overshoot": 0.10,
        "prompt_hint": (
            "rhythmic music-video stepped crash-zooms punching progressively closer on every beat "
            "with crisp recoil before snapping back wide"
        ),
    },
    "beat_step_zoom_out": {
        "mode": "step_out",
        "zoom": (1.00, 1.55),
        "pan_x": (-0.015, 0.015),
        "pan_y": (-0.010, 0.010),
        "roll": (-2.5, 2.5),
        "shake": 0.10,
        "shake_freq": 1.0,
        "impact_shake": 0.35,
        "dolly_perspective": 0.12,
        "ease": "ease_out_expo",
        "overshoot": 0.10,
        "prompt_hint": (
            "rhythmic stepped pull-out cuts jumping wider on each beat from a tight close-up "
            "with punchy recoil before snapping back in"
        ),
    },
    "beat_step_ping_pong": {
        "mode": "step_ping_pong",
        "zoom": (1.00, 1.50),
        "pan_x": (-0.020, 0.020),
        "pan_y": (-0.012, 0.012),
        "roll": (-3.0, 3.0),
        "shake": 0.12,
        "shake_freq": 1.0,
        "impact_shake": 0.32,
        "dolly_perspective": 0.10,
        "ease": "ease_out_expo",
        "overshoot": 0.08,
        "prompt_hint": (
            "rhythmic stepped zoom ladder climbing tighter on consecutive beats then stepping "
            "back out in sharp syncopated camera jumps"
        ),
    },
    "beat_punch_zoom": {
        "mode": "punch_hit",
        "zoom": (1.00, 1.28),
        "pan_x": (-0.018, 0.018),
        "pan_y": (-0.012, 0.012),
        "roll": (-3.5, 3.5),
        "shake": 0.15,
        "shake_freq": 1.1,
        "impact_shake": 0.55,
        "dolly_perspective": 0.15,
        "ease": "ease_out_expo",
        "overshoot": 0.14,
        "prompt_hint": (
            "energetic music-video camera zoom punches kicking forward on each beat with "
            "tactile impact shake, spring settle, and alternating Dutch tilt"
        ),
    },
    "cinematic_push_in": {
        "mode": "push_in",
        "zoom": (1.00, 1.38),
        "pan_x": (0.0, 0.0),
        "pan_y": (0.0, -0.015),
        "roll": (0.0, 0.0),
        "shake": 0.10,
        "shake_freq": 0.75,
        "impact_shake": 0.0,
        "dolly_perspective": 0.25,
        "ease": "ease_in_out_cubic",
        "overshoot": 0.0,
        "prompt_hint": (
            "slow hypnotic cinematic dolly push-in creeping steadily closer toward the subject's eyes "
            "with subtle optical perspective depth"
        ),
    },
    "cinematic_pull_out": {
        "mode": "pull_out",
        "zoom": (0.78, 1.25),
        "pan_x": (0.0, 0.0),
        "pan_y": (0.0, 0.015),
        "roll": (0.0, 0.0),
        "shake": 0.10,
        "shake_freq": 0.75,
        "impact_shake": 0.0,
        "dolly_perspective": 0.22,
        "ease": "ease_in_out_cubic",
        "overshoot": 0.0,
        "prompt_hint": (
            "smooth dramatic cinematic camera pull-out slowly retreating from a tight portrait "
            "to reveal wider framing"
        ),
    },
    "whip_cut_beats": {
        "mode": "whip_cut",
        "zoom": (0.94, 1.58),
        "pan_x": (-0.06, 0.06),
        "pan_y": (-0.04, 0.04),
        "roll": (-6.5, 6.5),
        "shake": 0.15,
        "shake_freq": 1.2,
        "impact_shake": 0.45,
        "dolly_perspective": 0.10,
        "ease": "snappy_whip",
        "overshoot": 0.12,
        "prompt_hint": (
            "rapid-fire music-video jump-cut framing snapping sharply between tight close-ups, "
            "wide shots, and canted Dutch angles on every beat"
        ),
    },
    "vertigo_dolly": {
        "mode": "bounce",
        "zoom": (0.90, 1.48),
        "pan_x": (0.0, 0.0),
        "pan_y": (0.0, 0.0),
        "roll": (-1.5, 1.5),
        "shake": 0.14,
        "shake_freq": 0.85,
        "impact_shake": 0.0,
        "dolly_perspective": 0.75,
        "ease": "ease_in_out_sine",
        "overshoot": 0.0,
        "prompt_hint": (
            "dramatic Hitchcock dolly-zoom vertigo camera effect with pronounced focal-length "
            "perspective stretch as the lens pushes in and pulls back"
        ),
    },
    "dutch_sway": {
        "mode": "bounce",
        "zoom": (1.00, 1.18),
        "pan_x": (-0.055, 0.055),
        "pan_y": (-0.015, 0.015),
        "roll": (-8.0, 8.0),
        "shake": 0.18,
        "shake_freq": 0.9,
        "impact_shake": 0.0,
        "dolly_perspective": 0.08,
        "ease": "ease_in_out_sine",
        "overshoot": 0.0,
        "prompt_hint": (
            "stylized floating Dutch-angle camera pendulum rocking smoothly side to side with "
            "subtle rhythmic zoom breathing"
        ),
    },
    "floating_gimbal": {
        "mode": "drift",
        "zoom": (0.99, 1.14),
        "pan_x": (-0.05, 0.05),
        "pan_y": (-0.03, 0.03),
        "roll": (-1.8, 1.8),
        "shake": 0.22,
        "shake_freq": 0.55,
        "impact_shake": 0.0,
        "dolly_perspective": 0.12,
        "ease": "ease_in_out_sine",
        "overshoot": 0.0,
        "prompt_hint": (
            "silky Steadicam gimbal orbit gliding smoothly around the subject in gentle "
            "weightless floating arcs"
        ),
    },
}

_MODE_PROMPT_HINTS: dict[str, str] = {
    "bounce": "rhythmic camera zoom and framing smoothly bouncing in and out",
    "step_in": "sharp stepped camera zoom-ins punching closer on each beat before snapping back wide",
    "step_out": "sharp stepped camera pull-outs jumping wider on each beat before snapping back in",
    "step_ping_pong": "syncopated stepped camera zoom ladder climbing in and stepping back out",
    "push_in": "smooth cinematic camera push-in creeping steadily closer to the subject",
    "pull_out": "smooth cinematic camera pull-out revealing wider framing",
    "punch_hit": "punchy beat-reactive camera zoom hits with crisp spring settle",
    "whip_cut": "fast editorial jump-cut camera framing snapping sharply between angles and tight crops",
    "drift": "organic floating handheld camera drift with subtle framing movement",
    "direct_driver": "curve-driven dynamic camera framing tracking the motion driver",
}


# ============================================================================ Easing & Deterministic Noise

def _smootherstep(u: float) -> float:
    u = max(0.0, min(1.0, float(u)))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def _eval_ease(mode: str, u: float, overshoot: float = 0.08) -> float:
    x = max(0.0, min(1.0, float(u)))
    if mode == "linear":
        return x
    if mode == "ease_in_out_sine":
        return 0.5 - 0.5 * math.cos(math.pi * x)
    if mode == "ease_in_out_cubic":
        return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) * 0.5
    if mode == "ease_out_expo":
        return 1.0 if x >= 1.0 else (1.0 - (2.0 ** (-10.0 * x)))
    if mode == "snappy_whip":
        # Ultra-fast launch, damped micro-overshoot settle
        if x <= 0.0:
            return 0.0
        if x >= 1.0:
            return 1.0
        base = 1.0 - (1.0 - x) ** 4.2
        ov = math.sin(math.pi * x) * (1.0 - x) * float(overshoot) * 1.4
        return base + ov
    # ease_out_back
    c1 = 1.70158 * max(0.25, float(overshoot) * 5.0)
    c3 = c1 + 1.0
    xm = x - 1.0
    return 1.0 + c3 * (xm ** 3) + c1 * (xm ** 2)


def _smooth_noise_1d(x: float, seed: int, salt: int) -> float:
    """Chunk-exact C1 cubic Hermite deterministic noise in [-1, 1]."""
    i0 = int(math.floor(x))
    u = _smootherstep(x - i0)
    v0 = H.hash_float(seed, salt, i0, 0) * 2.0 - 1.0
    v1 = H.hash_float(seed, salt, i0 + 1, 0) * 2.0 - 1.0
    return v0 * (1.0 - u) + v1 * u


def _handheld_layer(
    t_sec: float,
    seed: int,
    amount: float,
    freq: float,
) -> tuple[float, float, float, float]:
    """Multi-octave documentary handheld operator sway + micro-jitter.
    Returns (pan_x_frac, pan_y_frac, roll_deg, zoom_mul_delta)."""
    if amount <= 1e-6:
        return 0.0, 0.0, 0.0, 0.0
    f = max(0.15, float(freq))
    a = float(amount)

    # 3 distinct biomechanical bands:
    #   low (~0.38 Hz): operator stance/breathing sway
    #   mid (~1.25 Hz): shoulder/arm weight drift
    #   hi  (~4.20 Hz): fine hand micro-jitter
    px = (
        0.58 * _smooth_noise_1d(t_sec * 0.38 * f, seed, _SALT_SHAKE_X)
        + 0.30 * _smooth_noise_1d(t_sec * 1.25 * f + 7.1, seed, _SALT_SHAKE_X + 13)
        + 0.12 * _smooth_noise_1d(t_sec * 4.20 * f + 19.3, seed, _SALT_SHAKE_X + 29)
    )
    py = (
        0.55 * _smooth_noise_1d(t_sec * 0.44 * f + 3.4, seed, _SALT_SHAKE_Y)
        + 0.31 * _smooth_noise_1d(t_sec * 1.40 * f + 11.7, seed, _SALT_SHAKE_Y + 17)
        + 0.14 * _smooth_noise_1d(t_sec * 4.60 * f + 23.1, seed, _SALT_SHAKE_Y + 31)
    )
    rr = (
        0.62 * _smooth_noise_1d(t_sec * 0.35 * f + 5.2, seed, _SALT_SHAKE_R)
        + 0.28 * _smooth_noise_1d(t_sec * 1.15 * f + 14.9, seed, _SALT_SHAKE_R + 19)
        + 0.10 * _smooth_noise_1d(t_sec * 3.80 * f + 27.5, seed, _SALT_SHAKE_R + 37)
    )
    zz = (
        0.72 * _smooth_noise_1d(t_sec * 0.30 * f + 2.1, seed, _SALT_SHAKE_Z)
        + 0.28 * _smooth_noise_1d(t_sec * 0.95 * f + 9.8, seed, _SALT_SHAKE_Z + 23)
    )
    return px * 0.026 * a, py * 0.022 * a, rr * 2.1 * a, zz * 0.028 * a


# ============================================================================ Motion Trajectory Generators (Global-Time Chunk-Exact)

def _debounce_peaks(peaks: list[int], min_gap: int) -> list[int]:
    if not peaks:
        return []
    out = [peaks[0]]
    for p in peaks[1:]:
        if p - out[-1] >= min_gap:
            out.append(p)
    return out


def _render_step_events(
    events: list[tuple[float, float, float]],
    G_len: int,
    init_u: float,
    snap_frames: float,
    ease_mode: str,
    overshoot: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a sorted list of global step events (frame_f, target_u, polarity_sgn) over 0..G_len-1.
    Returns (u_arr [0..1], alt_arr [-1..1] alternating polarity, impulse_arr [0..1] for impact shake)."""
    u_arr = np.full((G_len,), float(init_u), dtype=np.float64)
    alt_arr = np.zeros((G_len,), dtype=np.float64)
    imp_arr = np.zeros((G_len,), dtype=np.float64)

    if not events:
        return u_arr, alt_arr, imp_arr

    snap = max(0.0, float(snap_frames))
    # Build piecewise transitions cleanly across every global frame
    ev_idx = 0
    n_ev = len(events)
    prev_u = float(init_u)
    prev_alt = 0.0
    curr_u = float(init_u)
    curr_alt = 0.0
    curr_t = -1e9
    curr_dur = snap

    for g in range(G_len):
        while ev_idx < n_ev and events[ev_idx][0] <= float(g) + 1e-6:
            ev_t, ev_u, ev_alt = events[ev_idx]
            prev_u = curr_u
            prev_alt = curr_alt
            curr_u = float(ev_u)
            curr_alt = float(ev_alt)
            curr_t = float(ev_t)
            # Full-range reset snaps use slightly smoother minimum duration if snap > 0
            curr_dur = snap * (1.35 if (snap > 0.0 and abs(curr_u - prev_u) > 0.65) else 1.0)
            ev_idx += 1

        dt = float(g) - curr_t
        if dt < 0.0 or curr_t < -1e8:
            u_arr[g] = prev_u
            alt_arr[g] = prev_alt
            continue

        if curr_dur <= 1e-3:
            w = 1.0
        elif dt + 1.0 >= curr_dur:
            w = 1.0
        else:
            # Advance by +1 frame inside snap window so the visual kick lands squarely ON the beat frame!
            w = _eval_ease(ease_mode, (dt + 1.0) / curr_dur, overshoot=overshoot)

        u_arr[g] = prev_u + (curr_u - prev_u) * w
        alt_arr[g] = prev_alt + (curr_alt - prev_alt) * min(1.0, max(0.0, w))

        # Crisp damped impact impulse right on the hit (decays over ~3.5 frames)
        if 0.0 <= dt < 8.0 and abs(curr_u - prev_u) > 0.04:
            imp_arr[g] = math.exp(-dt * 0.72) * min(1.3, 0.55 + abs(curr_u - prev_u))

    return u_arr, alt_arr, imp_arr


def _build_beat_step_events(
    beats: list[int],
    mode: str,
    eff_cycle: float,
    steps: int,
    seed: int,
    G_len: int,
) -> tuple[float, list[tuple[float, float, float]]]:
    """Convert global beat peak frame indices into step-zoom events spread across eff_cycle."""
    if mode in ("step_out",):
        init_u = 1.0
    else:
        init_u = 0.0

    if not beats:
        return init_u, []

    cyc = max(2.0, float(eff_cycle))
    events: list[tuple[float, float, float]] = []

    if mode == "whip_cut":
        for bi, bf in enumerate(beats):
            # Alternate between tight/wide with deterministic subtle intermediate stops
            u_val = 1.0 if (bi % 2 == 0) else 0.0
            if steps >= 3:
                lvl = int(math.floor(H.hash_float(seed, _SALT_CUT, bi, 0) * steps))
                u_val = lvl / max(1, steps - 1)
                if bi > 0 and abs(u_val - events[-1][1]) < 0.25:
                    u_val = 1.0 - u_val
            pol = 1.0 if (bi % 2 == 0) else -1.0
            events.append((float(bf), float(u_val), pol))
        return 0.0, events

    # Group beats by cycle window of width `eff_cycle` so `cycle_frames` directly controls
    # how spread out the stepped climb is before resetting back out!
    by_cycle: dict[int, list[int]] = {}
    for bf in beats:
        cid = int(math.floor(float(bf) / cyc))
        by_cycle.setdefault(cid, []).append(bf)

    # Estimate typical full-cycle beat count so a truncated final cycle never leaps straight to max!
    if len(beats) >= 2:
        med_gap = max(2.0, float(np.median(np.diff(beats))))
        est_full_n = max(2, int(round(cyc / med_gap)))
    else:
        est_full_n = 4
    if steps > 0:
        est_full_n = min(est_full_n, int(steps))

    # Track polarity alternating on every step for dynamic subtle roll/pan accents
    step_counter = 0
    for cid in sorted(by_cycle.keys()):
        c_beats = by_cycle[cid]
        if steps > 0 and len(c_beats) > steps:
            # Spread `steps` beats evenly across this cycle window
            sub_w = cyc / float(steps)
            chosen: list[int] = []
            used_slots: set[int] = set()
            for bf in c_beats:
                slot = min(steps - 1, int(math.floor((float(bf) - cid * cyc) / max(1e-4, sub_w))))
                if slot not in used_slots:
                    used_slots.add(slot)
                    chosen.append(bf)
            c_beats = chosen

        n_b = len(c_beats)
        if n_b == 0:
            continue

        is_partial_end = ((cid + 1) * cyc) > float(G_len) + 0.5
        eff_n = max(n_b, est_full_n) if is_partial_end else n_b

        for j, bf in enumerate(c_beats):
            pol = 1.0 if (step_counter % 2 == 0) else -1.0
            step_counter += 1

            if mode == "step_in":
                if cid == 0:
                    # Cycle 0 starts at 0.0 on frame 0; all beats climb evenly 1/eff_n .. 1.0!
                    frac = float(j + 1) / float(eff_n)
                else:
                    # Subsequent cycles snap back to 0.0 on the cycle's opening beat, then climb evenly to 1.0!
                    frac = 0.0 if eff_n <= 1 else (float(j) / float(eff_n - 1))
            elif mode == "step_out":
                if cid == 0:
                    frac = 1.0 - (float(j + 1) / float(eff_n))
                else:
                    frac = 1.0 if eff_n <= 1 else (1.0 - float(j) / float(eff_n - 1))
            else:  # step_ping_pong: even cycles step UP to 1.0, odd cycles step DOWN to 0.0!
                step_f = float(j + 1) / float(eff_n)
                frac = step_f if (cid % 2 == 0) else (1.0 - step_f)

            events.append((float(bf), float(np.clip(frac, 0.0, 1.0)), pol))

    return init_u, events


def _build_timer_step_events(
    G_len: int,
    mode: str,
    eff_cycle: float,
    steps: int,
    phase_offset: float,
    seed: int,
) -> tuple[float, list[tuple[float, float, float]]]:
    """Free-running (no driver) chunk-exact step staircase over global frames 0..G_len-1."""
    eff_steps = max(2, int(steps) if int(steps) > 0 else 4)
    cyc = max(2.0, float(eff_cycle))
    step_len = cyc / float(eff_steps)
    ph_frames = float(phase_offset) * cyc

    init_u = 1.0 if mode == "step_out" else 0.0
    events: list[tuple[float, float, float]] = []

    k_start = int(math.floor((-ph_frames) / step_len)) - 1
    k_end = int(math.ceil((float(G_len) - ph_frames) / step_len)) + 1

    for k in range(max(0, k_start), k_end + 1):
        ev_t = float(k) * step_len + ph_frames
        if ev_t < -step_len or ev_t >= float(G_len):
            continue
        pol = 1.0 if (k % 2 == 0) else -1.0

        if mode == "whip_cut":
            if eff_steps <= 2:
                u_val = 1.0 if (k % 2 == 1) else 0.0
            else:
                lvl = int(math.floor(H.hash_float(seed, _SALT_CUT, k, 0) * eff_steps))
                u_val = lvl / max(1, eff_steps - 1)
        elif mode == "step_in":
            s_i = k % eff_steps
            u_val = float(s_i) / float(eff_steps - 1)
        elif mode == "step_out":
            s_i = k % eff_steps
            u_val = 1.0 - float(s_i) / float(eff_steps - 1)
        else:  # step_ping_pong
            per = 2 * (eff_steps - 1)
            m = k % per
            s_i = m if m < eff_steps else (per - m)
            u_val = float(s_i) / float(eff_steps - 1)

        if ev_t <= 0.0:
            init_u = float(u_val)
        else:
            events.append((ev_t, float(u_val), pol))

    return init_u, events


def _compute_global_camera_u(
    G_len: int,
    mode: str,
    eff_cycle: float,
    steps: int,
    fps: float,
    ease_mode: str,
    step_snap_frames: float,
    overshoot: float,
    phase_offset: float,
    trigger_threshold: float,
    seed: int,
    driver_arr: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Compute global-frame normalized [0..1] camera envelopes:
    (u_zoom, u_pan_x, u_pan_y, u_roll, alt_polarity [-1..1], impact_impulse [0..1], drv_desc).
    Evaluated on global 0..G_len-1 so arbitrary start_frame chunks are bit-exact."""
    g_arr = np.arange(G_len, dtype=np.float64)
    cyc = max(2.0, float(eff_cycle))
    imp = np.zeros((G_len,), dtype=np.float64)
    alt = np.zeros((G_len,), dtype=np.float64)

    has_drv = driver_arr is not None and driver_arr.size > 1
    drv_desc = "timer"

    if has_drv:
        # Extend global driver cleanly to G_len by holding last value
        d_full = driver_arr[np.clip(np.arange(G_len), 0, driver_arr.size - 1)]
        d01 = np.clip(d_full, 0.0, 1.0)
        drv_desc = f"driver({driver_arr.size}f)"
    else:
        d_full = None
        d01 = None

    # ---- 1. Direct Driver ----
    if mode == "direct_driver":
        if has_drv:
            u = d_full.copy()
        else:
            # Graceful fallback: smooth cycle if no driver connected
            u = np.array([_eval_ease(ease_mode, ((float(g) / cyc + phase_offset) % 1.0), overshoot) for g in range(G_len)], dtype=np.float64)
        return u, u.copy(), u.copy(), u.copy(), alt, imp, drv_desc

    # ---- 2. Stepped Zooms & Whip Cuts (Beat-Triggered OR Free-Running Timer) ----
    if mode in ("step_in", "step_out", "step_ping_pong", "whip_cut"):
        if has_drv:
            segs = EShape._detect_hit_segments(d01, thresh=trigger_threshold)
            min_gap = max(2, int(round(fps * 0.12)))
            beats = _debounce_peaks([pk for (_, pk, _) in segs], min_gap=min_gap)
            drv_desc = f"beats({len(beats)})"
            init_u, events = _build_beat_step_events(beats, mode, cyc, steps, seed, G_len)
        else:
            init_u, events = _build_timer_step_events(G_len, mode, cyc, steps, phase_offset, seed)
        u_z, alt_s, imp_s = _render_step_events(events, G_len, init_u, step_snap_frames, ease_mode, overshoot)
        # For step/whip modes, zoom follows u_z directly while pan/roll can swing across [min, max] via alt_s
        u_swing = 0.5 + 0.5 * alt_s
        return u_z, u_swing, u_swing, u_swing, alt_s, imp_s, drv_desc

    # ---- 3. Punch Hit (Beat Kick-Drum Camera Punch + Spring Settle) ----
    if mode == "punch_hit":
        u_z = np.zeros((G_len,), dtype=np.float64)
        alt_s = np.zeros((G_len,), dtype=np.float64)
        if has_drv:
            segs = EShape._detect_hit_segments(d01, thresh=trigger_threshold)
            min_gap = max(2, int(round(fps * 0.12)))
            peaks = _debounce_peaks([pk for (_, pk, _) in segs], min_gap=min_gap)
            drv_desc = f"punch_beats({len(peaks)})"
        else:
            hit_period = cyc / float(max(1, int(steps) if int(steps) > 0 else 1))
            ph_f = float(phase_offset) * cyc
            peaks = []
            k = 0
            while True:
                pf = int(round(k * hit_period + ph_f))
                if pf >= G_len:
                    break
                if pf >= 0:
                    peaks.append(pf)
                k += 1

        decay_len = max(3.5, min(14.0, fps * 0.42))
        for pi, pk in enumerate(peaks):
            pol = 1.0 if (pi % 2 == 0) else -1.0
            for g in range(max(0, pk - 1), min(G_len, pk + int(decay_len * 3.0))):
                dt = float(g - pk)
                if dt < 0.0:
                    # 1-frame snappy pre-ramp
                    val = 0.35
                else:
                    # Fast peak + slight spring bounce back to 0
                    val = math.exp(-dt / (decay_len * 0.48))
                    if overshoot > 1e-4:
                        val += math.sin(dt * math.pi / max(1.5, decay_len * 0.55)) * math.exp(-dt / (decay_len * 0.55)) * overshoot * 0.65
                if abs(val) > abs(u_z[g]):
                    u_z[g] = val
                    alt_s[g] = pol * max(0.0, val)
                if 0.0 <= dt < 7.0:
                    imp[g] = max(imp[g], math.exp(-dt * 0.68))

        u_swing = 0.5 + 0.5 * alt_s
        return u_z, u_swing, u_swing, u_swing, alt_s, imp, drv_desc

    # ---- 4. Bounce (Ping-Pong LFO or Beat Bounce) ----
    if mode == "bounce":
        if has_drv:
            u = np.array([_eval_ease(ease_mode, float(v), overshoot) for v in d01], dtype=np.float64)
            # Detect hit polarity for subtle alternating roll if roll is symmetric
            alt_b = EShape._make_bipolar_swing(d01, thresh=trigger_threshold)
            u_alt = 0.5 + 0.5 * alt_b
            return u, u_alt, u.copy(), u_alt, alt_b, imp, drv_desc
        raw_p = (g_arr / cyc + float(phase_offset)) % 1.0
        tri = np.where(raw_p < 0.5, raw_p * 2.0, (1.0 - raw_p) * 2.0)
        u = np.array([_eval_ease(ease_mode, float(v), overshoot) for v in tri], dtype=np.float64)
        return u, u.copy(), u.copy(), u.copy(), (u * 2.0 - 1.0), imp, drv_desc

    # ---- 5. Smooth One-Way Push In / Pull Out ----
    if mode in ("push_in", "pull_out"):
        raw_t = np.clip((g_arr / cyc) + float(phase_offset), 0.0, 1.0)
        if has_drv:
            # Blend subtle driver modulation onto push ramp if wired
            raw_t = np.clip(raw_t * 0.85 + d01 * 0.15, 0.0, 1.0)
        u = np.array([_eval_ease(ease_mode, float(v), overshoot) for v in raw_t], dtype=np.float64)
        if mode == "pull_out":
            u = 1.0 - u
        return u, u.copy(), u.copy(), u.copy(), alt, imp, drv_desc

    # ---- 6. Organic Non-Periodic Drift (Independent Multi-Axis Wandering) ----
    rate = max(0.08, fps / cyc)
    u_z = np.empty((G_len,), dtype=np.float64)
    u_x = np.empty((G_len,), dtype=np.float64)
    u_y = np.empty((G_len,), dtype=np.float64)
    u_r = np.empty((G_len,), dtype=np.float64)
    for g in range(G_len):
        ts = float(g) / fps + float(phase_offset) * (cyc / fps)
        nz = 0.70 * _smooth_noise_1d(ts * rate * 0.85, seed, _SALT_DRIFT_Z) + 0.30 * _smooth_noise_1d(ts * rate * 2.1 + 5.3, seed, _SALT_DRIFT_Z + 17)
        nx = 0.68 * _smooth_noise_1d(ts * rate * 1.00 + 3.1, seed, _SALT_DRIFT_X) + 0.32 * _smooth_noise_1d(ts * rate * 2.3 + 9.7, seed, _SALT_DRIFT_X + 19)
        ny = 0.68 * _smooth_noise_1d(ts * rate * 0.92 + 6.4, seed, _SALT_DRIFT_Y) + 0.32 * _smooth_noise_1d(ts * rate * 2.0 + 13.1, seed, _SALT_DRIFT_Y + 23)
        nr = 0.72 * _smooth_noise_1d(ts * rate * 0.78 + 8.9, seed, _SALT_DRIFT_R) + 0.28 * _smooth_noise_1d(ts * rate * 1.9 + 16.5, seed, _SALT_DRIFT_R + 29)
        u_z[g] = np.clip(0.5 + 0.58 * nz, 0.0, 1.0)
        u_x[g] = np.clip(0.5 + 0.58 * nx, 0.0, 1.0)
        u_y[g] = np.clip(0.5 + 0.58 * ny, 0.0, 1.0)
        u_r[g] = np.clip(0.5 + 0.58 * nr, 0.0, 1.0)
    if has_drv:
        # Optional driver gently boosts zoom drift on beats
        u_z = np.clip(u_z * 0.75 + d01 * 0.25, 0.0, 1.0)
    return u_z, u_x, u_y, u_r, (u_r * 2.0 - 1.0), imp, drv_desc


# ============================================================================ Anchor & Pose Transform Helpers

def _compute_anchor(
    kps: np.ndarray,
    sc: np.ndarray,
    cw: int,
    ch: int,
    anchor_mode: str,
    anchor_x: float,
    anchor_y: float,
) -> np.ndarray:
    """Compute camera zoom/roll pivot in pixel coordinates."""
    if anchor_mode == "frame_center":
        return np.array([cw * 0.5, ch * 0.5], dtype=np.float32)
    if anchor_mode == "custom_xy":
        return np.array([float(anchor_x) * cw, float(anchor_y) * ch], dtype=np.float32)
    if anchor_mode == "mouth_center":
        valid_m = [i for i in (188, 189, 190, 191) if sc[i] >= 0.15]
        if len(valid_m) >= 2:
            return kps[valid_m].mean(axis=0).astype(np.float32)
    if anchor_mode == "body_center":
        bf = G.body_frame(kps, sc)
        return (0.65 * bf["chest"] + 0.35 * bf["pelvis"]).astype(np.float32)
    if anchor_mode == "eyes_track":
        o, _, _, _, _ = G.cranial_frame(kps, sc)
        if float(np.linalg.norm(o)) > 1.0:
            return o.astype(np.float32)
    # Default: face_center (between eye midpoint and nose tip — ideal rule-of-thirds portrait center!)
    o, _, _, _, _ = G.cranial_frame(kps, sc)
    if sc[178] >= 0.15 and float(np.linalg.norm(o)) > 1.0:
        return (0.68 * o + 0.32 * kps[178]).astype(np.float32)
    if float(np.linalg.norm(o)) > 1.0:
        return o.astype(np.float32)
    return np.array([cw * 0.5, ch * 0.5], dtype=np.float32)


def _compute_landmark_z_norm(kps: np.ndarray, sc: np.ndarray, body3d_meta: dict[str, Any] | None) -> np.ndarray:
    """Normalized per-landmark nearness in [0..1] (1 = nearest to camera) for optional dolly perspective."""
    z_norm = np.full((G.NUM_KEYPOINTS,), 0.5, dtype=np.float32)
    if isinstance(body3d_meta, dict) and "z" in body3d_meta:
        z_arr = np.asarray(body3d_meta["z"], dtype=np.float32)
        if z_arr.size >= G.NUM_KEYPOINTS:
            valid = sc >= 0.15
            if np.any(valid):
                zv = z_arr[:G.NUM_KEYPOINTS]
                lo = float(np.percentile(zv[valid], 5.0))
                hi = float(np.percentile(zv[valid], 95.0))
                if hi - lo > 1e-3:
                    z_norm = np.clip((zv - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
                    return z_norm
    # Fallback: anatomical facial relief Z for landmarks 70..289 (nose proud, ears recessed!)
    if sc[96] > 0.1 and sc[97] > 0.1 and sc[120] > 0.1 and sc[121] > 0.1:
        o, x_ax, y_ax, s, _ = G.cranial_frame(kps, sc)
        uv = G.to_canonical(kps, o, x_ax, y_ax, s)
        fz = EHead._anatomical_face_z(uv)
        z_face_norm = np.clip((fz - 0.10) / 1.40, 0.0, 1.0)
        z_norm[70:290] = z_face_norm.astype(np.float32)
        # Keep pupils synced to iris depth
        z_norm[290:299] = z_norm[272]
        z_norm[299:308] = z_norm[281]
    return z_norm


def _transform_points_2d(
    pts: np.ndarray,
    pivot: np.ndarray,
    zoom: float,
    roll_deg: float,
    pan_px: np.ndarray,
    per_pt_zoom: np.ndarray | None = None,
) -> np.ndarray:
    """Apply camera zoom, Dutch roll (+roll_deg tilts camera clockwise -> rotates scene -roll_deg), and pan."""
    rel = pts - pivot[None, :]
    if per_pt_zoom is not None:
        rel = rel * per_pt_zoom[:, None]
    else:
        rel = rel * float(zoom)

    if abs(roll_deg) > 1e-5:
        rad = math.radians(-float(roll_deg))
        ca, sa = math.cos(rad), math.sin(rad)
        rx = rel[:, 0] * ca - rel[:, 1] * sa
        ry = rel[:, 0] * sa + rel[:, 1] * ca
        rel = np.stack([rx, ry], axis=-1)

    return (pivot[None, :] + rel - pan_px[None, :]).astype(np.float32)


def _transform_bone_curves(
    src_fr: dict[str, Any],
    pivot: np.ndarray,
    zoom: float,
    roll_deg: float,
    pan_px: np.ndarray,
) -> dict[str, Any] | None:
    """Transform embedded 'systms_bone_curves' spline points so full-body curved limbs stay camera-locked."""
    bcurv = src_fr.get("systms_bone_curves")
    if not isinstance(bcurv, dict):
        return None
    out_curv: dict[str, Any] = {}
    for k_str, val in bcurv.items():
        if not isinstance(val, dict) or "pts" not in val:
            out_curv[k_str] = copy.deepcopy(val)
            continue
        pts = np.asarray(val["pts"], dtype=np.float32)
        if pts.ndim == 2 and pts.shape[1] >= 2 and pts.shape[0] > 0:
            new_pts = _transform_points_2d(pts[:, :2], pivot, zoom, roll_deg, pan_px)
            entry = dict(val)
            entry["pts"] = new_pts.tolist()
            out_curv[k_str] = entry
        else:
            out_curv[k_str] = copy.deepcopy(val)
    return out_curv


def _interp_zoom(z_min: float, z_max: float, u: float) -> float:
    """Perceptual log-space zoom interpolation (constant visual speed across focal-length zooms)."""
    z0 = max(0.10, float(z_min))
    z1 = max(0.10, float(z_max))
    return float(math.exp(math.log(z0) * (1.0 - u) + math.log(z1) * u))


# ============================================================================ Public Engine Entry Point

def run_camera_motion(
    pose: Any,
    preset: str = "custom",
    motion_mode: str = "bounce",
    total_frames: int = 0,
    cycle_frames: float = 48.0,
    steps: int = 0,
    zoom_min: float = 1.0,
    zoom_max: float = 1.35,
    pan_x_min: float = 0.0,
    pan_x_max: float = 0.0,
    pan_y_min: float = 0.0,
    pan_y_max: float = 0.0,
    roll_min_deg: float = 0.0,
    roll_max_deg: float = 0.0,
    shake_amount: Any = 0.0,
    intensity: Any = 1.0,
    fps: float = 16.0,
    bpm: float = 0.0,
    beats_per_cycle: float = 4.0,
    ease: str = "ease_in_out_cubic",
    step_snap_frames: float = 2.0,
    overshoot: float = 0.08,
    impact_shake: float = 0.0,
    dolly_perspective: float = 0.0,
    anchor_mode: str = "face_center",
    anchor_x: float = 0.5,
    anchor_y: float = 0.42,
    shake_freq: float = 1.0,
    trigger_threshold: float = 0.35,
    phase_offset: float = 0.0,
    preset_use_custom_ranges: bool = False,
    seed: int = 42,
    envelope_f0_lock: bool = True,
    mix: Any = 1.0,
    start_frame: int = 0,
    driver: Any = None,
    make_preview: bool = True,
) -> tuple[
    list[dict[str, Any]],
    list[float],
    list[float],
    list[float],
    list[float],
    str,
    torch.Tensor | None,
    dict[str, Any],
]:
    """Apply independent virtual camera zoom, pan, Dutch roll, stepped beat zooms, handheld shake,
    and optional 2.5D dolly perspective onto any Sapiens2 raw_308 pose stream (face or full-body)."""
    C.check_choice(preset, CAMERA_PRESETS, "preset")
    C.check_choice(motion_mode, MOTION_MODES, "motion_mode")
    C.check_choice(ease, EASE_MODES, "ease")
    C.check_choice(anchor_mode, ANCHOR_MODES, "anchor_mode")

    kps_in, sc_in, cw, ch, fmt = G.parse_pose_keypoints(pose)
    if fmt != "raw_308":
        raise ValueError(f"Camera Motion requires Sapiens2 raw_308 pose input (got {fmt})")

    sf = max(0, int(start_frame))
    fps_f = max(1.0, float(fps))
    seed_i = int(seed) & 0x7FFFFFFF
    warnings: list[str] = []

    # Resolve preset overrides cleanly
    pcfg = PRESET_CONFIGS[preset]
    if preset != "custom":
        eff_mode = str(pcfg["mode"])
        eff_ease = str(pcfg["ease"])
        eff_overshoot = float(pcfg["overshoot"])
        eff_shake_base = float(pcfg["shake"])
        eff_shake_freq = float(pcfg["shake_freq"]) * float(shake_freq)
        eff_imp_shake = max(float(impact_shake), float(pcfg["impact_shake"]))
        eff_dolly = max(float(dolly_perspective), float(pcfg["dolly_perspective"]))
        if preset_use_custom_ranges:
            z_lo, z_hi = float(zoom_min), float(zoom_max)
            px_lo, px_hi = float(pan_x_min), float(pan_x_max)
            py_lo, py_hi = float(pan_y_min), float(pan_y_max)
            rl_lo, rl_hi = float(roll_min_deg), float(roll_max_deg)
        else:
            z_lo, z_hi = pcfg["zoom"]
            px_lo, px_hi = pcfg["pan_x"]
            py_lo, py_hi = pcfg["pan_y"]
            rl_lo, rl_hi = pcfg["roll"]
        hint = str(pcfg["prompt_hint"])
    else:
        eff_mode = motion_mode
        eff_ease = ease
        eff_overshoot = float(overshoot)
        eff_shake_base = 0.0
        eff_shake_freq = float(shake_freq)
        eff_imp_shake = float(impact_shake)
        eff_dolly = float(dolly_perspective)
        z_lo, z_hi = float(zoom_min), float(zoom_max)
        px_lo, px_hi = float(pan_x_min), float(pan_x_max)
        py_lo, py_hi = float(pan_y_min), float(pan_y_max)
        rl_lo, rl_hi = float(roll_min_deg), float(roll_max_deg)
        hint = _MODE_PROMPT_HINTS.get(eff_mode, pcfg["prompt_hint"])

    # Determine output frame count: explicit >0, else match multi-frame pose or longest curve, else 81
    if int(total_frames) > 0:
        F_len = int(total_frames)
    else:
        max_len = max(
            kps_in.shape[0],
            C.length_of(driver),
            C.length_of(shake_amount),
            C.length_of(intensity),
            C.length_of(mix),
        )
        F_len = int(max_len) if max_len > 1 else 81

    c_mix = C.resolve(mix, sf, F_len, lo=0.0, hi=1.0, what="mix", warnings=warnings)
    if c_mix.is_zero():
        ones = [1.0] * F_len
        zeros = [0.0] * F_len
        if F_len == kps_in.shape[0] and isinstance(pose, list):
            seq_out = pose
        else:
            idx_map = np.minimum(np.arange(F_len), kps_in.shape[0] - 1)
            seq_out = G.build_raw308_sequence(kps_in[idx_map], sc_in[idx_map], cw, ch)
            G.preserve_frame_meta(pose, seq_out)
        stats = {
            "frames": F_len, "canvas": f"{cw}x{ch}", "preset": preset, "mode": eff_mode,
            "cycle": f"{cycle_frames:g}f", "driver": "none", "anchor": anchor_mode,
            "zoom_range": "1.00..1.00x", "pan_range": "0..0", "roll_range": "0.0..0.0deg",
            "mix": "0 (bypass)", "warnings": warnings,
        }
        return seq_out, ones, zeros, zeros, zeros, hint, None, stats

    c_int = C.resolve(intensity, sf, F_len, lo=0.0, hi=2.5, what="intensity", warnings=warnings)
    c_shk = C.resolve(shake_amount, sf, F_len, lo=0.0, hi=2.5, what="shake_amount", warnings=warnings)

    # Resolve cycle length in frames (BPM-locked if bpm > 0)
    if float(bpm) > 1e-4:
        eff_cycle = max(2.0, float(beats_per_cycle) * 60.0 * fps_f / float(bpm))
        cyc_desc = f"{eff_cycle:.1f}f ({float(bpm):g}bpm)"
    else:
        eff_cycle = max(2.0, float(cycle_frames))
        cyc_desc = f"{eff_cycle:g}f"

    driver_arr: np.ndarray | None = None
    if driver is not None:
        driver_arr = C.to_array(driver, what="driver", warnings=warnings)

    # Evaluate global camera motion envelope on 0..G_len-1 for exact start_frame chunk parity!
    G_len = max(sf + F_len, int(driver_arr.size) if driver_arr is not None else 0)
    u_z_g, u_x_g, u_y_g, u_r_g, _, imp_g, drv_desc = _compute_global_camera_u(
        G_len=G_len,
        mode=eff_mode,
        eff_cycle=eff_cycle,
        steps=int(steps),
        fps=fps_f,
        ease_mode=eff_ease,
        step_snap_frames=float(step_snap_frames),
        overshoot=eff_overshoot,
        phase_offset=float(phase_offset),
        trigger_threshold=float(trigger_threshold),
        seed=seed_i,
        driver_arr=driver_arr,
    )

    # Extract raw source frames for metadata forwarding (systms_tongue, systms_body_3d, systms_bone_curves)
    src_frames = pose["frames"] if (isinstance(pose, dict) and "frames" in pose) else (
        [pose] if isinstance(pose, dict) else (list(pose) if isinstance(pose, (list, tuple)) else [])
    )

    # Fixed frame-0 framing pivot (except eyes_track which tracks live eyes per frame!)
    fixed_anchor = _compute_anchor(kps_in[0], sc_in[0], cw, ch, anchor_mode, anchor_x, anchor_y)
    eyes_ref = fixed_anchor.copy()

    out_k = np.zeros((F_len, G.NUM_KEYPOINTS, 2), dtype=np.float32)
    out_s = np.zeros((F_len, G.NUM_KEYPOINTS), dtype=np.float32)
    out_bcurvs: list[dict[str, Any] | None] = [None] * F_len

    zoom_out: list[float] = []
    pan_x_out: list[float] = []
    pan_y_out: list[float] = []
    roll_out: list[float] = []

    for t in range(F_len):
        g_idx = sf + t
        t_sec = float(g_idx) / fps_f
        src_t = min(kps_in.shape[0] - 1, t)
        bk, bs = kps_in[src_t], sc_in[src_t]
        src_fr = src_frames[min(src_t, len(src_frames) - 1)] if src_frames else {}

        m = float(c_mix[t])
        inten = float(c_int[t])
        tot_shake = eff_shake_base + float(c_shk[t])

        # Frame-0 smooth lock so I2V portraits start bit-exact on frame 0
        if envelope_f0_lock and g_idx < 3:
            f0_env = _smootherstep(float(g_idx) / 3.0)
        else:
            f0_env = 1.0

        eff_w = f0_env * m

        # 1. Core min..max interpolated camera axes
        uz = float(u_z_g[g_idx])
        ux = float(u_x_g[g_idx])
        uy = float(u_y_g[g_idx])
        ur = float(u_r_g[g_idx])

        z_raw = _interp_zoom(z_lo, z_hi, uz)
        px_raw = px_lo + (px_hi - px_lo) * ux
        py_raw = py_lo + (py_hi - py_lo) * uy
        rl_raw = rl_lo + (rl_hi - rl_lo) * ur

        # 2. Layer composable organic handheld shake
        sh_px, sh_py, sh_rl, sh_dz = _handheld_layer(t_sec, seed_i, tot_shake, eff_shake_freq)

        # 3. Layer crisp beat impact recoil shake on sharp steps / punches
        imp_v = float(imp_g[g_idx]) * eff_imp_shake
        if imp_v > 1e-5:
            imp_px = _smooth_noise_1d(t_sec * 18.0 + 1.7, seed_i, _SALT_IMP) * 0.018 * imp_v
            imp_py = _smooth_noise_1d(t_sec * 19.5 + 4.3, seed_i, _SALT_IMP + 7) * 0.018 * imp_v
            imp_rl = _smooth_noise_1d(t_sec * 16.0 + 8.1, seed_i, _SALT_IMP + 13) * 2.2 * imp_v
        else:
            imp_px = imp_py = imp_rl = 0.0

        # Scale deviation around neutral (zoom=1.0, pan=0, roll=0) by intensity * f0_env * mix
        log_z = (math.log(max(0.10, z_raw)) + sh_dz) * inten * eff_w
        eff_zoom = float(np.clip(math.exp(log_z), 0.15, 6.0))
        eff_px = (px_raw + sh_px + imp_px) * inten * eff_w
        eff_py = (py_raw + sh_py + imp_py) * inten * eff_w
        eff_roll = (rl_raw + sh_rl + imp_rl) * inten * eff_w

        zoom_out.append(eff_zoom)
        pan_x_out.append(float(eff_px))
        pan_y_out.append(float(eff_py))
        roll_out.append(float(eff_roll))

        # Active anchor & tracking shift (eyes_track pins moving subject eyes smoothly onto frame-0 position!)
        if anchor_mode == "eyes_track":
            live_anchor = _compute_anchor(bk, bs, cw, ch, "eyes_track", anchor_x, anchor_y)
            track_shift = (live_anchor - eyes_ref) * eff_w
            pivot = live_anchor
        else:
            track_shift = np.zeros((2,), dtype=np.float32)
            pivot = fixed_anchor

        pan_px = np.array([eff_px * cw, eff_py * ch], dtype=np.float32) + track_shift

        no_op = (
            abs(eff_zoom - 1.0) < 1e-5
            and abs(eff_roll) < 1e-4
            and float(np.linalg.norm(pan_px)) < 1e-4
        )
        if no_op:
            out_k[t] = bk
            out_s[t] = bs
            if isinstance(src_fr, dict) and "systms_bone_curves" in src_fr:
                out_bcurvs[t] = copy.deepcopy(src_fr["systms_bone_curves"])
            continue

        # Optional 2.5D optical dolly perspective (nearer features zoom slightly faster!)
        per_pt_zoom: np.ndarray | None = None
        if eff_dolly > 1e-4 and abs(eff_zoom - 1.0) > 1e-4:
            b3d = src_fr.get("systms_body_3d") if isinstance(src_fr, dict) else None
            z_norm = _compute_landmark_z_norm(bk, bs, b3d)
            # Near (z_norm=1) expands extra on zoom-in, far (z_norm=0) expands less
            persp_mul = 1.0 + eff_dolly * 0.45 * (z_norm - 0.5) * math.log(max(0.15, eff_zoom))
            per_pt_zoom = np.clip(eff_zoom * persp_mul, 0.10, 8.0).astype(np.float32)

        valid_mask = bs > 1e-4
        tk = bk.copy()
        if np.any(valid_mask):
            tk[valid_mask] = _transform_points_2d(
                bk[valid_mask],
                pivot=pivot,
                zoom=eff_zoom,
                roll_deg=eff_roll,
                pan_px=pan_px,
                per_pt_zoom=per_pt_zoom[valid_mask] if per_pt_zoom is not None else None,
            )

        out_k[t] = tk
        out_s[t] = bs
        if isinstance(src_fr, dict) and "systms_bone_curves" in src_fr:
            out_bcurvs[t] = _transform_bone_curves(src_fr, pivot, eff_zoom, eff_roll, pan_px)

    seq = G.build_raw308_sequence(out_k, out_s, cw, ch)
    # Forward systms_tongue & systms_body_3d, and attach camera-transformed systms_bone_curves!
    G.preserve_frame_meta(pose, seq, keys=("systms_tongue", "systms_body_3d"))
    for fi, bc in enumerate(out_bcurvs):
        if bc is not None:
            seq[fi]["systms_bone_curves"] = bc

    preview: torch.Tensor | None = None
    if make_preview:
        z_arr = np.asarray(zoom_out, dtype=np.float64)
        z_lo_p = min(0.85, float(z_arr.min()) - 0.05)
        z_hi_p = max(1.15, float(z_arr.max()) + 0.05)
        z_norm_p = ((z_arr - z_lo_p) / max(1e-5, z_hi_p - z_lo_p)).clip(0.0, 1.0).tolist()

        px_arr = np.asarray(pan_x_out, dtype=np.float64)
        py_arr = np.asarray(pan_y_out, dtype=np.float64)
        rl_arr = np.asarray(roll_out, dtype=np.float64)
        p_span = max(0.08, float(np.max(np.abs(px_arr))), float(np.max(np.abs(py_arr))))
        r_span = max(4.0, float(np.max(np.abs(rl_arr))))

        px_norm = (0.5 + 0.46 * (px_arr / p_span)).clip(0.0, 1.0).tolist()
        py_norm = (0.5 + 0.46 * (py_arr / p_span)).clip(0.0, 1.0).tolist()
        rl_norm = (0.5 + 0.46 * (rl_arr / r_span)).clip(0.0, 1.0).tolist()

        header = f"camera | {preset}/{eff_mode} | {F_len}f | zoom {min(zoom_out):.2f}..{max(zoom_out):.2f}x"
        bands = [
            ("ZOOM", z_norm_p, (146, 200, 46)),
            ("PAN X", px_norm, (90, 175, 245)),
            ("PAN Y", py_norm, (235, 185, 65)),
            ("ROLL", rl_norm, (213, 85, 85)),
        ]
        preview = P.plot_music_bands(bands, width=560, lane_h=38, fps=fps_f, header=header)

    stats = {
        "frames": F_len,
        "canvas": f"{cw}x{ch}",
        "preset": preset,
        "mode": eff_mode,
        "cycle": cyc_desc,
        "steps": int(steps) if int(steps) > 0 else "auto",
        "driver": drv_desc,
        "anchor": anchor_mode,
        "zoom_range": f"{min(zoom_out):.2f}..{max(zoom_out):.2f}x",
        "pan_range": f"x({min(pan_x_out):+.2f}..{max(pan_x_out):+.2f}) y({min(pan_y_out):+.2f}..{max(pan_y_out):+.2f})",
        "roll_range": f"{min(roll_out):+.1f}..{max(roll_out):+.1f}deg",
        "shake": f"{eff_shake_base + float(c_shk.values.mean()):.2f}" if (eff_shake_base > 0 or not c_shk.is_zero()) else None,
        "dolly": f"{eff_dolly:.2f}" if eff_dolly > 1e-4 else None,
        "mix": c_mix.describe(),
        "warnings": warnings,
    }
    return seq, zoom_out, pan_x_out, pan_y_out, roll_out, hint, preview, stats
