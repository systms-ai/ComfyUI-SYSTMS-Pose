"""SYSTMS-POSE core.plot -- clean on-node preview images (music band lanes & expression bank strip)."""
from __future__ import annotations

import math
import numpy as np
import torch

from .goliath308 import KP_COLORS, SAPIENS2_SKELETON

try:
    import cv2
except ImportError:
    cv2 = None


def plot_music_bands(
    bands: list[tuple[str, list[float], tuple[int, int, int]]],
    width: int = 560,
    lane_h: int = 44,
    fps: float = 16.0,
    header: str = "",
) -> torch.Tensor:
    """Render a sleek SYSTMS dark multi-lane curve preview [1, H, W, 3] float32 in 0..1."""
    n_lanes = max(1, len(bands))
    pad = 8
    hdr_h = 20 if header else 0
    H = hdr_h + n_lanes * lane_h + pad * 2
    W = int(width)
    img = np.full((H, W, 3), 16, dtype=np.uint8)

    if header and cv2 is not None:
        cv2.putText(img, header[:72], (pad + 4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (185, 198, 215), 1, cv2.LINE_AA)

    x_start = pad + 84
    plot_w = max(8, W - pad - x_start - 4)

    for li, (label, vals, color) in enumerate(bands):
        y0 = hdr_h + pad + li * lane_h
        y1 = y0 + lane_h - 4
        # Lane backdrop
        img[y0:y1, pad:W - pad] = (24, 27, 34)
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float32)
        L = len(arr)
        # Subtle 1-second grid ticks
        if fps > 0 and L > 1:
            sec_step = max(1.0, float(fps))
            t_tick = sec_step
            while t_tick < L - 1:
                gx = x_start + int(round((t_tick / max(1, L - 1)) * (plot_w - 1)))
                if x_start <= gx < W - pad:
                    img[y0:y1, gx] = (44, 49, 60)
                t_tick += sec_step

        xs = np.linspace(0, L - 1, plot_w)
        sampled = np.interp(xs, np.arange(L, dtype=np.float32), arr)
        sampled = np.clip(sampled, 0.0, 1.0)
        h_inner = max(2, y1 - y0 - 6)
        ys = (y1 - 3 - sampled * h_inner).astype(np.int32)

        # Fill under curve
        fill_col = (color[0] // 3, color[1] // 3, color[2] // 3)
        for px in range(plot_w):
            img[ys[px]:y1 - 2, x_start + px] = fill_col
            img[max(y0, ys[px] - 1):min(y1, ys[px] + 1), x_start + px] = color

        if cv2 is not None:
            cv2.putText(img, label[:11], (pad + 4, y0 + lane_h // 2 + 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)

    return torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)


def plot_shaper_curve(
    raw_vals: list[float],
    out_vals: list[float],
    inv_vals: list[float] | None = None,
    width: int = 440,
    height: int = 128,
    header: str = "",
) -> torch.Tensor:
    """Render a compact on-node curve graph comparing raw input (ghost), shaped output (lime),
    and inverted companion (violet) with an explicit zero axis line."""
    W, H = int(width), int(height)
    pad = 8
    hdr_h = 20 if header else 4
    img = np.full((H, W, 3), 16, dtype=np.uint8)
    y0, y1 = hdr_h + 2, H - pad
    x0, x1 = pad, W - pad
    img[y0:y1, x0:x1] = (24, 27, 34)

    if header and cv2 is not None:
        cv2.putText(img, header[:64], (pad + 2, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (190, 204, 220), 1, cv2.LINE_AA)

    series = [np.asarray(out_vals, dtype=np.float64)]
    if raw_vals:
        series.append(np.asarray(raw_vals, dtype=np.float64))
    if inv_vals:
        series.append(np.asarray(inv_vals, dtype=np.float64))
    all_v = np.concatenate([s for s in series if s.size > 0]) if series else np.array([0.0, 1.0])
    vmin = min(0.0, float(np.min(all_v)))
    vmax = max(0.0, float(np.max(all_v)))
    if vmax - vmin < 1e-5:
        vmin, vmax = -1.0, 1.0
    span = vmax - vmin
    vmin -= 0.08 * span
    vmax += 0.08 * span

    def _to_y(v: float) -> int:
        t = (v - vmin) / max(1e-9, vmax - vmin)
        return int(np.clip(round(y1 - 2 - t * (y1 - y0 - 4)), y0, y1 - 1))

    # Zero line
    zy = _to_y(0.0)
    img[zy, x0:x1:2] = (72, 78, 92)

    plot_w = max(4, x1 - x0)

    def _draw_line(vals: list[float], color: tuple[int, int, int], thick: int = 1) -> None:
        if not vals:
            return
        arr = np.asarray(vals, dtype=np.float64)
        L = len(arr)
        xs = np.linspace(0, max(0, L - 1), plot_w)
        samp = np.interp(xs, np.arange(L, dtype=np.float64), arr) if L > 1 else np.full(plot_w, arr[0])
        pts = np.stack([np.arange(x0, x0 + plot_w, dtype=np.int32), np.array([_to_y(v) for v in samp], dtype=np.int32)], axis=1)
        if cv2 is not None and len(pts) >= 2:
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, color, thick, lineType=cv2.LINE_AA)
        else:
            for px, py in pts:
                img[max(y0, py - thick // 2):min(y1, py + thick // 2 + 1), px] = color

    _draw_line(raw_vals, (85, 92, 108), thick=1)
    if inv_vals:
        _draw_line(inv_vals, (165, 100, 210), thick=1)
    _draw_line(out_vals, (146, 200, 46), thick=2)

    return torch.from_numpy(img.astype(np.float32) / 255.0).unsqueeze(0)


def plot_bank_contact_sheet(
    thumbnails: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float]],
    tile_w: int = 192,
    tile_h: int = 232,
) -> torch.Tensor | None:
    """Render a compact dot-overlay strip of extracted expression bank entries [1, H, W, 3] float32."""
    if not thumbnails:
        return None
    cols = min(6, max(1, len(thumbnails)))
    rows = math.ceil(len(thumbnails) / cols)
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 14, dtype=np.uint8)

    for idx, (label, rgb_u8, kps, sc, mean_sc) in enumerate(thumbnails):
        r, c = divmod(idx, cols)
        H, W = rgb_u8.shape[:2]
        scale = min((tile_w - 6) / max(1, W), (tile_h - 24) / max(1, H))
        nw, nh = max(1, int(round(W * scale))), max(1, int(round(H * scale)))
        base = (rgb_u8.astype(np.float32) * 0.50).astype(np.uint8)
        if cv2 is not None:
            resized = cv2.resize(base, (nw, nh), interpolation=cv2.INTER_AREA)
        else:
            from PIL import Image
            resized = np.asarray(Image.fromarray(base).resize((nw, nh)))

        tile = np.full((tile_h, tile_w, 3), 18, dtype=np.uint8)
        ox = (tile_w - nw) // 2
        oy = 20 + (tile_h - 20 - nh) // 2
        tile[oy:oy + nh, ox:ox + nw] = resized

        # Draw body skeleton when body landmarks are active, plus face dots 70..307
        if sc[5] >= 0.25 and sc[6] >= 0.25 and sc[9] >= 0.25 and cv2 is not None:
            for a, b, col in SAPIENS2_SKELETON:
                if sc[a] < 0.25 or sc[b] < 0.25:
                    continue
                p1 = (int(round(kps[a, 0] * scale)) + ox, int(round(kps[a, 1] * scale)) + oy)
                p2 = (int(round(kps[b, 0] * scale)) + ox, int(round(kps[b, 1] * scale)) + oy)
                cv2.line(tile, p1, p2, col, 1, lineType=cv2.LINE_AA)

        # Draw face dots 70..307
        dot_r = 1 if min(nw, nh) < 150 else 2
        for k_i in range(70, 308):
            if sc[k_i] < 0.25:
                continue
            px = int(round(kps[k_i, 0] * scale)) + ox
            py = int(round(kps[k_i, 1] * scale)) + oy
            if 0 <= px < tile_w and 0 <= py < tile_h:
                if cv2 is not None:
                    cv2.circle(tile, (px, py), dot_r, KP_COLORS[k_i], -1, lineType=cv2.LINE_AA)
                else:
                    tile[max(0, py - dot_r):py + dot_r + 1, max(0, px - dot_r):px + dot_r + 1] = KP_COLORS[k_i]

        if cv2 is not None:
            txt = f"{label} ({mean_sc:.2f})"
            cv2.putText(tile, txt[:22], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (220, 235, 200), 1, cv2.LINE_AA)

        canvas[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = tile

    return torch.from_numpy(canvas.astype(np.float32) / 255.0).unsqueeze(0)
