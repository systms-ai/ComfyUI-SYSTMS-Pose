"""SYSTMS-POSE engine_draw -- Exact Sapiens2 coloured-dot renderer for video control models,
with optional anatomical tongue silhouette hints (from Voice Lipsync) and background alignment overlay."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .core import curves as C
from .core import goliath308 as G
from .core import widgets as Wg

try:
    import cv2
except ImportError:
    cv2 = None

DRAW_REGIONS = ("face_only", "face_no_ears", "face_and_body", "face_and_skeleton")
TONGUE_HINT_MODES = ("off", "crisp_pink", "subtle_pink", "gray_silhouette")

_TONGUE_RGB: dict[str, tuple[float, float, float]] = {
    "crisp_pink":      (245.0,  95.0, 130.0),
    "subtle_pink":     (168.0,  86.0,  94.0),
    "gray_silhouette": (150.0, 150.0, 150.0),
}


def _select_draw_indices(draw_region: str) -> list[int]:
    if draw_region == "face_only":
        return G.FACE_ALL_INDICES
    if draw_region == "face_no_ears":
        return G.FACE_NO_EARS_INDICES
    return list(range(G.NUM_KEYPOINTS))


def _extract_embedded_tongue(keypoints: Any, F_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Read optional per-frame 'systms_tongue' metadata attached by SYSTMS-POSE Voice Lipsync."""
    t_out = np.zeros((F_len,), dtype=np.float64)
    t_up = np.zeros((F_len,), dtype=np.float64)
    frames = keypoints["frames"] if (isinstance(keypoints, dict) and "frames" in keypoints) else (
        [keypoints] if isinstance(keypoints, dict) else (list(keypoints) if isinstance(keypoints, (list, tuple)) else [])
    )
    for fi in range(min(F_len, len(frames))):
        fr = frames[fi]
        if isinstance(fr, dict) and isinstance(fr.get("systms_tongue"), dict):
            meta = fr["systms_tongue"]
            t_out[fi] = float(np.clip(float(meta.get("out", 0.0)), 0.0, 1.0))
            t_up[fi] = float(np.clip(float(meta.get("up", 0.0)), 0.0, 1.0))
    return t_out, t_up


def _draw_tongue_silhouette(
    canvas: np.ndarray,
    kps: np.ndarray,
    sc: np.ndarray,
    t_out: float,
    t_up: float,
    tongue_hint: str,
    tongue_opacity: float,
) -> None:
    """Paint an anatomical tongue silhouette BEHIND the mouth dots on TH / L frames."""
    if tongue_hint == "off" or tongue_opacity <= 1e-4:
        return
    if t_out < 0.08 and t_up < 0.08:
        return
    if min(sc[204], sc[205], sc[206], sc[207]) < 0.15:
        return

    H, W = canvas.shape[:2]
    o, x_ax, y_ax, s, _ = G.cranial_frame(kps, sc)
    if s < 8.0:
        return
    uv = G.to_canonical(kps, o, x_ax, y_ax, s)

    up_ids = [204] + list(G.GROUPS["upper_inner_lip"]) + [205]
    lo_ids = [204] + list(G.GROUPS["lower_inner_lip"]) + [205]
    up_sorted = sorted(up_ids, key=lambda idx: float(uv[idx, 0]))
    lo_sorted = sorted(lo_ids, key=lambda idx: float(uv[idx, 0]), reverse=True)
    poly_ids = up_sorted + lo_sorted
    poly_px = kps[poly_ids]

    mc_u = 0.5 * float(uv[204, 0] + uv[205, 0])
    mw_u = max(0.10, float(abs(uv[205, 0] - uv[204, 0])))
    up_v = float(uv[206, 1])
    lo_v = float(uv[207, 1])
    inner_h = max(0.0, lo_v - up_v)
    mw_px = mw_u * s
    mh_px = inner_h * s
    # Never draw a tongue behind closed or tightly pinched lips (e.g. MBP / FV / REST)
    if mw_px < 6.0 or mh_px < 2.5 or inner_h < 0.065:
        return

    if tongue_hint == "crisp_pink" and cv2 is not None:
        # Validated on Wan 2.2 Fun VACE: crisp-edged anatomical pink oval + darker rose
        # outline + subtle midline crease behind the lip dots cleanly triggers real tongue lift.
        layer = np.zeros((H, W, 3), dtype=np.uint8)
        ang = float(np.degrees(np.arctan2(x_ax[1], x_ax[0])))
        op = float(np.clip(tongue_opacity, 0.0, 1.0))
        fill_base = (245.0, 95.0, 130.0)
        out_base = (165.0, 40.0, 75.0)
        if t_out >= t_up and t_out >= 0.12:
            val = float(np.clip(t_out, 0.0, 1.0)) * op
            c_px = G.from_canonical(np.array([[mc_u, up_v + 0.72 * inner_h]], dtype=np.float32), o, x_ax, y_ax, s)[0]
            ax_x = max(3, int(round(0.32 * mw_u * s)))
            ax_y = max(3, int(round(max(0.68 * inner_h, 0.075) * s)))
            col = tuple(int(round(c * val)) for c in fill_base)
            ocol = tuple(int(round(c * val)) for c in out_base)
            cv2.ellipse(layer, (int(round(c_px[0])), int(round(c_px[1]))), (ax_x, ax_y), ang, 0, 360, col, -1, cv2.LINE_AA)
            cv2.ellipse(layer, (int(round(c_px[0])), int(round(c_px[1]))), (ax_x, ax_y), ang, 0, 360, ocol, max(1, int(round(s * 0.015))), cv2.LINE_AA)
            p_top = G.from_canonical(np.array([[mc_u, up_v + 0.30 * inner_h]], dtype=np.float32), o, x_ax, y_ax, s)[0]
            p_bot = G.from_canonical(np.array([[mc_u, up_v + 0.95 * inner_h]], dtype=np.float32), o, x_ax, y_ax, s)[0]
            cv2.line(layer, (int(p_top[0]), int(p_top[1])), (int(p_bot[0]), int(p_bot[1])), ocol, 1, cv2.LINE_AA)
        elif t_up >= 0.12:
            val = float(np.clip(t_up, 0.0, 1.0)) * op
            c_px = G.from_canonical(np.array([[mc_u, up_v + 0.44 * inner_h]], dtype=np.float32), o, x_ax, y_ax, s)[0]
            ax_x = max(3, int(round(0.22 * mw_u * s)))
            ax_y = max(3, int(round(max(0.54 * inner_h, 0.055) * s)))
            col = tuple(int(round(c * val)) for c in fill_base)
            ocol = tuple(int(round(c * val)) for c in out_base)
            cv2.ellipse(layer, (int(round(c_px[0])), int(round(c_px[1]))), (ax_x, ax_y), ang, 0, 360, col, -1, cv2.LINE_AA)
            cv2.ellipse(layer, (int(round(c_px[0])), int(round(c_px[1]))), (ax_x, ax_y), ang, 0, 360, ocol, max(1, int(round(s * 0.015))), cv2.LINE_AA)
        mask_l = layer.max(axis=-1) > 0
        canvas[mask_l] = np.maximum(canvas[mask_l], layer[mask_l])
        return

    # Local ROI around mouth for feathered shading (subtle_pink / gray_silhouette)
    pad_px = max(6, int(round(mw_px * 0.25)))
    x0 = max(0, int(np.floor(poly_px[:, 0].min())) - pad_px)
    x1 = min(W, int(np.ceil(poly_px[:, 0].max())) + pad_px)
    y0 = max(0, int(np.floor(poly_px[:, 1].min())) - pad_px)
    y1 = min(H, int(np.ceil(poly_px[:, 1].max())) + pad_px)
    if x1 <= x0 + 2 or y1 <= y0 + 2:
        return

    rw, rh = x1 - x0, y1 - y0
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    rel_x = xx - float(o[0])
    rel_y = yy - float(o[1])
    grid_u = (rel_x * float(x_ax[0]) + rel_y * float(x_ax[1])) / float(s)
    grid_v = (rel_x * float(y_ax[0]) + rel_y * float(y_ax[1])) / float(s)

    cav_mask = np.zeros((rh, rw), dtype=np.float32)
    poly_loc = np.round(poly_px - np.array([[x0, y0]], dtype=np.float32)).astype(np.int32)
    if cv2 is not None:
        cv2.fillPoly(cav_mask, [poly_loc.reshape(-1, 1, 2)], 1.0, lineType=cv2.LINE_AA)
    else:
        cav_mask[:] = 1.0

    alpha_map = np.zeros((rh, rw), dtype=np.float32)
    shade_map = np.ones((rh, rw), dtype=np.float32)

    if t_out >= 0.08:
        rx = max(0.06, 0.30 * mw_u)
        ry = max(0.045, 0.58 * inner_h)
        cy = up_v + 0.62 * inner_h
        du = (grid_u - mc_u) / rx
        dv = (grid_v - cy) / ry
        r2 = du * du + dv * dv
        shape = np.clip((1.05 - r2) * 2.4, 0.0, 1.0)
        top_cut = np.clip((grid_v - (up_v + 0.06 * inner_h)) / max(0.015, 0.22 * inner_h), 0.0, 1.0)
        bot_cut = np.clip(((lo_v + 0.28 * inner_h) - grid_v) / max(0.015, 0.28 * inner_h), 0.0, 1.0)
        cav_soft = np.clip(cav_mask + 0.70 * np.exp(-((grid_u - mc_u) / (0.24 * mw_u)) ** 2) * bot_cut, 0.0, 1.0)
        a_th = shape * top_cut * bot_cut * cav_soft * float(t_out)
        s_th = np.clip(0.74 + 0.32 * (1.0 - np.clip(r2, 0.0, 1.0)) - 0.06 * np.exp(-(du / 0.22) ** 2), 0.45, 1.08)
        alpha_map = np.maximum(alpha_map, a_th)
        shade_map = np.where(a_th > 1e-3, s_th, shade_map)

    if t_up >= 0.08:
        rx = max(0.045, 0.21 * mw_u)
        ry = max(0.04, 0.56 * inner_h)
        cy = up_v + 0.44 * inner_h
        du = (grid_u - mc_u) / rx
        dv = (grid_v - cy) / ry
        r2 = du * du + dv * dv
        shape = np.clip((1.0 - r2) * 2.4, 0.0, 1.0)
        a_l = shape * cav_mask * float(t_up) * 0.90
        v_grad = np.clip(1.0 - (grid_v - up_v) / max(0.02, inner_h), 0.0, 1.0)
        s_l = np.clip(0.58 + 0.42 * v_grad * (1.0 - 0.5 * np.clip(du * du, 0.0, 1.0)), 0.40, 1.05)
        use_l = a_l > alpha_map
        alpha_map = np.maximum(alpha_map, a_l)
        shade_map = np.where(use_l, s_l, shade_map)

    if float(alpha_map.max()) < 1e-3:
        return

    if cv2 is not None:
        sigma = max(1.0, min(4.0, mw_px * 0.038))
        alpha_map = cv2.GaussianBlur(alpha_map, (0, 0), sigmaX=sigma, sigmaY=sigma)

    eff_a = np.clip(alpha_map * float(np.clip(tongue_opacity, 0.0, 1.0)), 0.0, 0.95)
    rgb = np.array(_TONGUE_RGB.get(tongue_hint, _TONGUE_RGB["subtle_pink"]), dtype=np.float32)
    patch = canvas[y0:y1, x0:x1].astype(np.float32)
    col = rgb[None, None, :] * shade_map[..., None]
    out_p = patch * (1.0 - eff_a[..., None]) + col * eff_a[..., None]
    canvas[y0:y1, x0:x1] = np.clip(out_p, 0.0, 255.0).astype(np.uint8)


def _draw_one_frame(
    canvas: np.ndarray,
    kps: np.ndarray,
    sc: np.ndarray,
    indices: list[int],
    radius: int,
    stick_width: int,
    score_threshold: float,
    draw_skeleton: bool,
    tongue_hint: str = "off",
    tongue_opacity: float = 0.90,
    tongue_out: float = 0.0,
    tongue_up: float = 0.0,
) -> tuple[np.ndarray, int]:
    H, W = canvas.shape[:2]
    drawn = 0

    if tongue_hint != "off":
        _draw_tongue_silhouette(canvas, kps, sc, tongue_out, tongue_up, tongue_hint, tongue_opacity)

    if draw_skeleton:
        for a, b, color in G.SAPIENS2_SKELETON:
            if sc[a] < score_threshold or sc[b] < score_threshold:
                continue
            p1 = (int(round(float(kps[a, 0]))), int(round(float(kps[a, 1]))))
            p2 = (int(round(float(kps[b, 0]))), int(round(float(kps[b, 1]))))
            if cv2 is not None:
                cv2.line(canvas, p1, p2, color, stick_width, lineType=cv2.LINE_AA)
            else:
                from PIL import Image, ImageDraw
                im = Image.fromarray(canvas)
                ImageDraw.Draw(im).line([p1, p2], fill=color, width=stick_width)
                canvas = np.asarray(im).copy()

    for i in indices:
        if sc[i] < score_threshold:
            continue
        cx = int(round(float(kps[i, 0])))
        cy = int(round(float(kps[i, 1])))
        if not (0 <= cx < W and 0 <= cy < H):
            continue
        color = G.KP_COLORS[i]
        if cv2 is not None:
            cv2.circle(canvas, (cx, cy), radius, color, -1, lineType=cv2.LINE_AA)
        else:
            r = radius
            canvas[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1] = color
        drawn += 1

    return canvas, drawn


def render_sapiens2_pose(
    keypoints: Any,
    draw_region: str = "face_only",
    point_radius: float = 2.5,
    scale_radius_to_res: bool = True,
    score_threshold: float = 0.25,
    pupil_mode: str = "derive_from_iris",
    preview_bg: torch.Tensor | None = None,
    bg_opacity: float = 0.45,
    need_overlay: bool = True,
    tongue_hint: str = "off",
    tongue_opacity: float = 0.90,
    tongue_out_curve: Any = None,
    tongue_up_curve: Any = None,
    start_frame: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Render raw_308 POSE_KEYPOINT sequence as Sapiens2 coloured dots (+ optional tongue hint & alignment overlay)."""
    C.check_choice(draw_region, DRAW_REGIONS, "draw_region")
    C.check_choice(pupil_mode, G.PUPIL_MODES, "pupil_mode")
    C.check_choice(tongue_hint, TONGUE_HINT_MODES, "tongue_hint")

    kps_seq, sc_seq, cw, ch, fmt = G.parse_pose_keypoints(keypoints)
    F_len = kps_seq.shape[0]
    short_edge = min(cw, ch)
    if scale_radius_to_res:
        # Resolution-independent pixel units (calibrated to 1280px short edge)
        eff_r = max(1, int(round(float(point_radius) * (short_edge / 1280.0) * 1.45)))
    else:
        eff_r = max(1, int(round(float(point_radius))))
    stick_w = max(1, eff_r)

    # Resolve per-frame tongue signals (embedded from Voice Lipsync or explicit curve override)
    t_out_arr, t_up_arr = _extract_embedded_tongue(keypoints, F_len)
    sf = max(0, int(start_frame))
    if tongue_out_curve is not None:
        t_out_arr = C.resolve(tongue_out_curve, sf, F_len, lo=0.0, hi=1.0, what="tongue_out").values
    if tongue_up_curve is not None:
        t_up_arr = C.resolve(tongue_up_curve, sf, F_len, lo=0.0, hi=1.0, what="tongue_up").values
    if tongue_hint == "crisp_pink" and F_len >= 3:
        # Gentle +/-1 frame dilation so brief TH/L cues survive 4x temporal VAEs,
        # strictly gated so tongue never bleeds onto closed / MBP frames.
        open_gate = np.ones((F_len,), dtype=np.float64)
        for fi in range(F_len):
            ko, kx, ky, ks, _ = G.cranial_frame(kps_seq[fi], sc_seq[fi])
            if ks > 8.0:
                kuv = G.to_canonical(kps_seq[fi], ko, kx, ky, ks)
                if float(kuv[207, 1] - kuv[206, 1]) < 0.085:
                    open_gate[fi] = 0.0
        t_out_arr = np.maximum(t_out_arr, np.maximum(np.pad(t_out_arr[1:], (0, 1)) * 0.85, np.pad(t_out_arr[:-1], (1, 0)) * 0.85))
        t_up_arr = np.maximum(t_up_arr, np.maximum(np.pad(t_up_arr[1:], (0, 1)) * 0.85, np.pad(t_up_arr[:-1], (1, 0)) * 0.85))
        t_out_arr = np.clip((t_out_arr - 0.25) / 0.35, 0.0, 1.0) * open_gate
        t_up_arr = np.clip((t_up_arr - 0.25) / 0.35, 0.0, 1.0) * open_gate

    indices = _select_draw_indices(draw_region)
    draw_skel = (draw_region == "face_and_skeleton")

    # Apply pupil_mode cleanly across all frames
    k_clean = np.empty_like(kps_seq)
    s_clean = np.empty_like(sc_seq)
    for t in range(F_len):
        k_clean[t], s_clean[t] = G.apply_pupil_mode(kps_seq[t], sc_seq[t], mode=pupil_mode)

    # Prepare optional background frames when preview_bg is wired
    bg_u8: np.ndarray | None = None
    if need_overlay and preview_bg is not None:
        bg_t = preview_bg[..., :3].detach().cpu().float().clamp(0.0, 1.0)
        if bg_t.shape[1] != ch or bg_t.shape[2] != cw:
            bg_t = F.interpolate(bg_t.movedim(-1, 1), size=(ch, cw), mode="bilinear", align_corners=False).movedim(1, -1)
        bg_u8 = (bg_t.numpy() * (255.0 * float(np.clip(bg_opacity, 0.0, 1.0)))).astype(np.uint8)

    pose_frames = np.zeros((F_len, ch, cw, 3), dtype=np.uint8)
    overlay_frames = np.zeros((F_len, ch, cw, 3), dtype=np.uint8) if (need_overlay and bg_u8 is not None) else None
    total_drawn = 0

    for t in range(F_len):
        Wg.check_interrupt()
        dots_c, n_drawn = _draw_one_frame(
            np.zeros((ch, cw, 3), dtype=np.uint8),
            k_clean[t], s_clean[t],
            indices=indices, radius=eff_r, stick_width=stick_w,
            score_threshold=float(score_threshold), draw_skeleton=draw_skel,
            tongue_hint=tongue_hint,
            tongue_opacity=float(tongue_opacity),
            tongue_out=float(t_out_arr[t]),
            tongue_up=float(t_up_arr[t]),
        )
        pose_frames[t] = dots_c
        total_drawn += n_drawn

        if overlay_frames is not None and bg_u8 is not None:
            bg_f = bg_u8[min(t, bg_u8.shape[0] - 1)].copy()
            mask = (dots_c.max(axis=-1) > 0)
            bg_f[mask] = np.maximum(bg_f[mask], dots_c[mask])
            overlay_frames[t] = bg_f

    # Keep IMAGE outputs as CPU float32 (ComfyUI standard; avoids wasting VRAM on video batches)
    pose_tensor = torch.from_numpy(pose_frames.astype(np.float32) / 255.0)
    if overlay_frames is not None:
        overlay_tensor = torch.from_numpy(overlay_frames.astype(np.float32) / 255.0)
    elif need_overlay:
        # Zero-copy mirror of pose_tensor when preview_bg is unconnected
        overlay_tensor = pose_tensor
    else:
        overlay_tensor = torch.zeros((1, 8, 8, 3), dtype=torch.float32)

    stats = {
        "frames": F_len,
        "canvas": f"{cw}x{ch}",
        "region": draw_region,
        "radius_px": eff_r,
        "avg_dots": round(total_drawn / max(1, F_len), 1),
        "tongue": tongue_hint if tongue_hint != "off" else None,
        "fmt": fmt,
    }
    return pose_tensor, overlay_tensor, stats
