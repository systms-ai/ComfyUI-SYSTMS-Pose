"""SYSTMS-POSE core.goliath308 -- Verified Sapiens2 Goliath-308 facial topology, colors,
cranial frame geometry, pupil cleanup, and POSE_KEYPOINT serialization.

All 308 indices verified against facebookresearch/sapiens2 keypoints308.py and empirical
GPU inference on sapiens2_1b_pose.safetensors.
"""
from __future__ import annotations

import colorsys
import math
from typing import Any

import numpy as np

NUM_KEYPOINTS = 308

# Exact per-keypoint RGB colors from upstream Sapiens2 keypoints308.py / ComfyUI-Sapiens2
KP_COLORS: tuple[tuple[int, int, int], ...] = tuple(
    [(51, 153, 255)] * 70 +    # 0..69:   body, feet, hands, coarse head
    [(255, 255, 255)] * 26 +   # 70..95:  nose bridge (70..75), chin (76..77), R/L eyebrows (78..95)
    [(192, 64, 128)] * 24 +    # 96..119: left eye upper lash + lid + crease
    [(64, 32, 192)] * 24 +     # 120..143: right eye upper lash + lid + crease
    [(64, 192, 128)] * 17 +    # 144..160: left eye lower lash + lid
    [(64, 192, 32)] * 17 +     # 161..177: right eye lower lash + lid
    [(0, 192, 0)] * 10 +       # 178..187: nose base, tip, alae, nostrils
    [(192, 0, 0)] * 16 +       # 188..203: outer lips
    [(0, 192, 192)] * 16 +     # 204..219: inner lips
    [(200, 200, 0)] * 26 +     # 220..245: left ear
    [(0, 200, 200)] * 26 +     # 246..271: right ear
    [(128, 192, 64)] * 9 +     # 272..280: left iris (center + 8 ring)
    [(192, 32, 64)] * 9 +      # 281..289: right iris (center + 8 ring)
    [(192, 128, 64)] * 9 +     # 290..298: left pupil (center + 8 ring)
    [(32, 192, 192)] * 9       # 299..307: right pupil (center + 8 ring)
)

# Upstream Sapiens2 body/feet/hands skeleton edges (face 70..307 is dots-only upstream)
SAPIENS2_SKELETON: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    (13, 11, (0, 255, 0)),    (11, 9, (0, 255, 0)),     (14, 12, (255, 128, 0)),
    (12, 10, (255, 128, 0)),  (9, 10, (51, 153, 255)),  (5, 9, (51, 153, 255)),
    (6, 10, (51, 153, 255)),  (5, 6, (51, 153, 255)),   (5, 7, (0, 255, 0)),
    (6, 8, (255, 128, 0)),    (7, 62, (0, 255, 0)),     (8, 41, (255, 128, 0)),
    (1, 2, (51, 153, 255)),   (0, 1, (51, 153, 255)),   (0, 2, (51, 153, 255)),
    (1, 3, (51, 153, 255)),   (2, 4, (51, 153, 255)),   (3, 5, (51, 153, 255)),
    (4, 6, (51, 153, 255)),   (13, 15, (0, 255, 0)),    (13, 16, (0, 255, 0)),
    (13, 17, (0, 255, 0)),    (14, 18, (255, 128, 0)),  (14, 19, (255, 128, 0)),
    (14, 20, (255, 128, 0)),
    (62, 45, (255, 128, 0)),  (45, 44, (255, 128, 0)),  (44, 43, (255, 128, 0)),
    (43, 42, (255, 128, 0)),  (62, 49, (255, 153, 255)), (49, 48, (255, 153, 255)),
    (48, 47, (255, 153, 255)), (47, 46, (255, 153, 255)), (62, 53, (102, 178, 255)),
    (53, 52, (102, 178, 255)), (52, 51, (102, 178, 255)), (51, 50, (102, 178, 255)),
    (62, 57, (255, 51, 51)),  (57, 56, (255, 51, 51)),  (56, 55, (255, 51, 51)),
    (55, 54, (255, 51, 51)),  (62, 61, (0, 255, 0)),    (61, 60, (0, 255, 0)),
    (60, 59, (0, 255, 0)),    (59, 58, (0, 255, 0)),
    (41, 24, (255, 128, 0)),  (24, 23, (255, 128, 0)),  (23, 22, (255, 128, 0)),
    (22, 21, (255, 128, 0)),  (41, 28, (255, 153, 255)), (28, 27, (255, 153, 255)),
    (27, 26, (255, 153, 255)), (26, 25, (255, 153, 255)), (41, 32, (102, 178, 255)),
    (32, 31, (102, 178, 255)), (31, 30, (102, 178, 255)), (30, 29, (102, 178, 255)),
    (41, 36, (255, 51, 51)),  (36, 35, (255, 51, 51)),  (35, 34, (255, 51, 51)),
    (34, 33, (255, 51, 51)),  (41, 40, (0, 255, 0)),    (40, 39, (0, 255, 0)),
    (39, 38, (0, 255, 0)),    (38, 37, (0, 255, 0)),
)

# Verified anatomical groups (subject's anatomical Left = image-right, Right = image-left)
GROUPS: dict[str, list[int]] = {
    "nose_bridge": [70, 71, 74, 73, 75, 72],
    "chin": [76, 77],
    "r_brow": list(range(78, 87)),
    "r_brow_upper": [78, 84, 81, 83, 80],  # inner -> outer
    "r_brow_lower": [79, 86, 82, 85],      # inner -> outer
    "l_brow": list(range(87, 96)),
    "l_brow_upper": [87, 92, 90, 93, 89],  # inner -> outer
    "l_brow_lower": [88, 94, 91, 95],      # inner -> outer
    "l_eye_corners": [96, 97, 144, 145],
    "l_eye_upper_lid": list(range(98, 113)),
    "l_eye_crease": list(range(113, 120)),
    "l_eye_lower_lid": list(range(146, 161)),
    "l_eye_all": list(range(96, 120)) + list(range(144, 161)) + list(range(272, 281)),
    "l_iris": list(range(272, 281)),
    "l_pupil": list(range(290, 299)),
    "r_eye_corners": [120, 121, 161, 162],
    "r_eye_upper_lid": list(range(122, 137)),
    "r_eye_crease": list(range(137, 144)),
    "r_eye_lower_lid": list(range(163, 178)),
    "r_eye_all": list(range(120, 144)) + list(range(161, 178)) + list(range(281, 290)),
    "r_iris": list(range(281, 290)),
    "r_pupil": list(range(299, 308)),
    "nose_base": list(range(178, 188)),
    "mouth_corners": [188, 189, 204, 205],
    "upper_outer_lip": [190, 192, 193, 196, 197, 198, 199],
    "lower_outer_lip": [191, 194, 195, 200, 201, 202, 203],
    "upper_inner_lip": [206, 208, 209, 212, 213, 214, 215],
    "lower_inner_lip": [207, 210, 211, 216, 217, 218, 219],
    "mouth_all": list(range(188, 220)) + [76, 77],
    "l_ear": list(range(220, 246)),
    "r_ear": list(range(246, 272)),
}

# Named high-level regions for routing, lag, and mixing
REGION_INDICES: dict[str, list[int]] = {
    "brows": GROUPS["r_brow"] + GROUPS["l_brow"],
    "l_brow": GROUPS["l_brow"],
    "r_brow": GROUPS["r_brow"],
    "eyes": GROUPS["l_eye_all"] + GROUPS["r_eye_all"] + GROUPS["l_pupil"] + GROUPS["r_pupil"],
    "l_eye": GROUPS["l_eye_all"] + GROUPS["l_pupil"],
    "r_eye": GROUPS["r_eye_all"] + GROUPS["r_pupil"],
    "nose": GROUPS["nose_bridge"] + GROUPS["nose_base"],
    "mouth": GROUPS["mouth_all"],
    "ears": GROUPS["l_ear"] + GROUPS["r_ear"],
    "face": list(range(70, 308)),
    "all": list(range(70, 308)),
}

# Indices that lead in feature_lag_frames (eyes & brows lead mouth/jaw for expressive acting)
UPPER_FACE_LEAD_INDICES: list[int] = sorted(set(
    GROUPS["r_brow"] + GROUPS["l_brow"] + GROUPS["l_eye_all"] + GROUPS["r_eye_all"]
    + GROUPS["l_pupil"] + GROUPS["r_pupil"]
))
LOWER_FACE_INDICES: list[int] = sorted(set(GROUPS["mouth_all"] + GROUPS["nose_base"]))

FACE_CORE_INDICES: list[int] = list(range(70, 220))
FACE_NO_EARS_INDICES: list[int] = list(range(70, 220)) + list(range(272, 308))
FACE_ALL_INDICES: list[int] = list(range(70, 308))

# Full-body Goliath-308 <-> OpenPose-18 mapping & canonical DWPose rainbow colors
# OP18 order: 0:nose, 1:neck(69), 2:R_sh(6), 3:R_el(8), 4:R_wr(41), 5:L_sh(5), 6:L_el(7), 7:L_wr(62),
#             8:R_hip(10), 9:R_kn(12), 10:R_an(14), 11:L_hip(9), 12:L_kn(11), 13:L_an(13),
#             14:R_eye(2), 15:L_eye(1), 16:R_ear(4), 17:L_ear(3)
GOLIATH_TO_OP18: tuple[int, ...] = (0, 69, 6, 8, 41, 5, 7, 62, 10, 12, 14, 9, 11, 13, 2, 1, 4, 3)

# OpenPose BODY_25 inserts MidHip at index 8 (no single Goliath slot -> -1), shifting
# hips/legs/eyes/ears by +1 relative to COCO_18 and appending 6 foot keypoints at 19..24.
GOLIATH_TO_BODY25: tuple[int, ...] = (
    0, 69, 6, 8, 41, 5, 7, 62, -1,
    10, 12, 14, 9, 11, 13,
    2, 1, 4, 3,
    15, 16, 17, 18, 19, 20,
)

DWPOSE_BODY_EDGES: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    (1, 2, (255, 0, 0)),     # neck -> R_sh
    (1, 5, (255, 85, 0)),    # neck -> L_sh
    (2, 3, (255, 170, 0)),   # R_sh -> R_el
    (3, 4, (255, 255, 0)),   # R_el -> R_wr
    (5, 6, (170, 255, 0)),   # L_sh -> L_el
    (6, 7, (85, 255, 0)),    # L_el -> L_wr
    (1, 8, (0, 255, 0)),     # neck -> R_hip
    (8, 9, (0, 255, 85)),    # R_hip -> R_kn
    (9, 10, (0, 255, 170)),  # R_kn -> R_an
    (1, 11, (0, 255, 255)),  # neck -> L_hip
    (11, 12, (0, 170, 255)), # L_hip -> L_kn
    (12, 13, (0, 85, 255)),  # L_kn -> L_an
    (1, 0, (0, 0, 255)),     # neck -> nose
    (0, 14, (85, 0, 255)),   # nose -> R_eye
    (14, 16, (170, 0, 255)), # R_eye -> R_ear
    (0, 15, (255, 0, 255)),  # nose -> L_eye
    (15, 17, (255, 0, 170)), # L_eye -> L_ear
)

DWPOSE_KP_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0),
    (85, 255, 0), (0, 255, 0), (0, 255, 85), (0, 255, 170), (0, 255, 255),
    (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
    (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85),
)


def _build_hand_edges(start: int, wrist: int) -> tuple[tuple[int, int, tuple[int, int, int]], ...]:
    edges: list[tuple[int, int, tuple[int, int, int]]] = []
    idx = 0
    for f in range(5):
        base = start + f * 4
        chain = (wrist, base + 3, base + 2, base + 1, base)
        for j in range(4):
            r, g, b = colorsys.hsv_to_rgb(idx / 20.0, 1.0, 1.0)
            edges.append((chain[j], chain[j + 1], (int(r * 255), int(g * 255), int(b * 255))))
            idx += 1
    return tuple(edges)


HAND_R_EDGES = _build_hand_edges(21, 41)
HAND_L_EDGES = _build_hand_edges(42, 62)
FOOT_EDGES_L: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    (13, 15, (0, 170, 255)),
    (13, 16, (0, 120, 255)),
    (13, 17, (0, 85, 255)),
)
FOOT_EDGES_R: tuple[tuple[int, int, tuple[int, int, int]], ...] = (
    (14, 18, (0, 255, 170)),
    (14, 19, (0, 255, 120)),
    (14, 20, (0, 255, 85)),
)

R_HAND_FINGER_IDS: list[int] = list(range(21, 41))  # 41 is right wrist
L_HAND_FINGER_IDS: list[int] = list(range(42, 62))  # 62 is left wrist
R_HAND_ALL_IDS: list[int] = list(range(21, 42))
L_HAND_ALL_IDS: list[int] = list(range(42, 63))
R_FOOT_IDS: list[int] = [18, 19, 20]                # 14 is right ankle
L_FOOT_IDS: list[int] = [15, 16, 17]                # 13 is left ankle
HEAD_AND_FACE_IDS: list[int] = [0, 1, 2, 3, 4] + list(range(70, 308))
BODY_CORE_IDS: list[int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 41, 62, 69]

# Full-body anatomical region index lookup (used by Body Morph & Pose Merge)
BODY_REGION_INDICES: dict[str, list[int]] = {
    "face": list(range(70, 308)),
    "head": HEAD_AND_FACE_IDS,
    "torso": [5, 6, 9, 10, 67, 68, 69],
    "left_arm": [5, 7, 62, 63, 65, 67] + L_HAND_FINGER_IDS,
    "right_arm": [6, 8, 41, 64, 66, 68] + R_HAND_FINGER_IDS,
    "arms": [5, 6, 7, 8, 41, 62, 63, 64, 65, 66, 67, 68] + L_HAND_FINGER_IDS + R_HAND_FINGER_IDS,
    "left_hand": L_HAND_ALL_IDS,
    "right_hand": R_HAND_ALL_IDS,
    "hands": L_HAND_ALL_IDS + R_HAND_ALL_IDS,
    "left_leg": [9, 11, 13] + L_FOOT_IDS,
    "right_leg": [10, 12, 14] + R_FOOT_IDS,
    "legs": [9, 10, 11, 12, 13, 14] + L_FOOT_IDS + R_FOOT_IDS,
    "upper_body": HEAD_AND_FACE_IDS + [5, 6, 7, 8, 41, 62, 63, 64, 65, 66, 67, 68, 69] + L_HAND_FINGER_IDS + R_HAND_FINGER_IDS,
    "body": list(range(0, 70)),
    "all": list(range(0, 308)),
}

# Face landmark subset for classic DWPose white-dot face rendering
DWPOSE_FACE_SUBSET: list[int] = sorted(set(
    GROUPS["r_brow_upper"] + GROUPS["l_brow_upper"] +
    GROUPS["nose_bridge"] + GROUPS["nose_base"] +
    [96, 97, 102, 106, 150, 155, 120, 121, 126, 130, 167, 172] +
    list(range(188, 220, 2)) + [76, 77]
))

PUPIL_MODES = ("derive_from_iris", "hide", "passthrough")


def apply_pupil_mode(kps: np.ndarray, sc: np.ndarray, mode: str = "derive_from_iris",
                     pupil_scale: float = 0.45) -> tuple[np.ndarray, np.ndarray]:
    """Handle Goliath-308 pupil channels 290..307.
    sapiens2_1b_pose outputs noisy spurious activations on 290..307; 'derive_from_iris' replaces
    them with clean concentric pupil rings anchored on the reliable irises 272..289."""
    k = np.array(kps, dtype=np.float32, copy=True)
    s = np.array(sc, dtype=np.float32, copy=True)
    if mode == "passthrough":
        return k, s
    if mode == "hide":
        s[290:308] = 0.0
        return k, s
    # Default: derive_from_iris
    for iris_start, pupil_start in ((272, 290), (281, 299)):
        ic = k[iris_start]
        k[pupil_start] = ic
        s[pupil_start] = s[iris_start]
        for j in range(1, 9):
            k[pupil_start + j] = ic + (k[iris_start + j] - ic) * float(pupil_scale)
            s[pupil_start + j] = s[iris_start + j]
    return k, s


def sync_coarse_head(kps: np.ndarray, sc: np.ndarray) -> None:
    """Keep coarse body-head points (0:nose, 1:l_eye, 2:r_eye, 3:l_ear, 4:r_ear) synced to dense face."""
    if sc[178] > 0.1:
        kps[0] = kps[178]
        sc[0] = max(sc[0], sc[178])
    if sc[272] > 0.1:
        kps[1] = kps[272]
        sc[1] = max(sc[1], sc[272])
    if sc[281] > 0.1:
        kps[2] = kps[281]
        sc[2] = max(sc[2], sc[281])
    if sc[220:246].mean() > 0.25:
        kps[3] = kps[220:246].mean(axis=0)
        sc[3] = max(sc[3], float(sc[220:246].mean()))
    if sc[246:272].mean() > 0.25:
        kps[4] = kps[246:272].mean(axis=0)
        sc[4] = max(sc[4], float(sc[246:272].mean()))


def cranial_frame(kps: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Compute canonical face-local coordinate frame:
      (origin_xy, x_axis, y_axis, iod_scale, roll_rad)
    Anchored on stable inner/outer eye corners (96, 97, 120, 121) so blinks & jaw opening
    never destabilize the head frame; falls back to coarse eyes (1, 2) if dense corners missing."""
    if sc[96] > 0.1 and sc[97] > 0.1 and sc[120] > 0.1 and sc[121] > 0.1:
        l_eye_c = 0.5 * (kps[96] + kps[97])
        r_eye_c = 0.5 * (kps[120] + kps[121])
    elif sc[1] > 0.1 and sc[2] > 0.1:
        l_eye_c = kps[1]
        r_eye_c = kps[2]
    else:
        # Degenerate fallback: use bounding box of valid face points
        valid = np.where(sc[70:220] > 0.1)[0] + 70
        if len(valid) >= 2:
            pts = kps[valid]
            origin = pts.mean(axis=0).astype(np.float32)
            span = max(20.0, float(np.ptp(pts[:, 0])) * 0.45)
            return origin, np.array([1.0, 0.0], np.float32), np.array([0.0, 1.0], np.float32), span, 0.0
        return np.array([0.0, 0.0], np.float32), np.array([1.0, 0.0], np.float32), np.array([0.0, 1.0], np.float32), 100.0, 0.0

    eye_vec = l_eye_c - r_eye_c
    iod = max(1e-3, float(np.linalg.norm(eye_vec)))
    x_ax = (eye_vec / iod).astype(np.float32)
    y_ax = np.array([-x_ax[1], x_ax[0]], dtype=np.float32)  # image +Y (downward from eye line)
    if y_ax[1] < 0 and abs(x_ax[0]) > 0.25:
        # Guard against inverted left/right swaps; preserve genuine >90 deg head roll otherwise
        pass
    origin = (0.5 * (l_eye_c + r_eye_c)).astype(np.float32)
    roll = math.atan2(float(x_ax[1]), float(x_ax[0]))
    return origin, x_ax, y_ax, iod, roll


def to_canonical(kps: np.ndarray, origin: np.ndarray, x_ax: np.ndarray, y_ax: np.ndarray, scale: float) -> np.ndarray:
    rel = kps - origin[None, :]
    u = (rel @ x_ax) / max(1e-5, float(scale))
    v = (rel @ y_ax) / max(1e-5, float(scale))
    return np.stack([u, v], axis=-1).astype(np.float32)


def from_canonical(uv: np.ndarray, origin: np.ndarray, x_ax: np.ndarray, y_ax: np.ndarray, scale: float) -> np.ndarray:
    return (origin[None, :] + (uv[:, 0:1] * x_ax[None, :] + uv[:, 1:2] * y_ax[None, :]) * float(scale)).astype(np.float32)


def estimate_head_yaw_pitch(kps: np.ndarray, sc: np.ndarray) -> tuple[float, float]:
    """Estimate head yaw and pitch (in degrees) from 2D facial landmark foreshortening.
    Positive yaw = turning toward image-right (subject's left ear moves back).
    Positive pitch = tilting chin down (looking down)."""
    o, x_ax, y_ax, s, _ = cranial_frame(kps, sc)
    uv = to_canonical(kps, o, x_ax, y_ax, s)

    # Yaw from nose-tip horizontal offset relative to inter-ocular midpoint
    if sc[178] > 0.15:
        nose_u = float(uv[178, 0])
    elif sc[0] > 0.15:
        nose_u = float(uv[0, 0])
    else:
        nose_u = 0.0
    # Because canonical scale `s` foreshortens by ~cos(yaw), nose_u ≈ 0.58 * tan(yaw)
    yaw_nose = math.degrees(math.atan2(nose_u, 0.58))

    # Refine yaw with L/R eye-width foreshortening asymmetry when all 4 eye corners are confident
    if sc[96] > 0.25 and sc[97] > 0.25 and sc[120] > 0.25 and sc[121] > 0.25:
        w_l = float(np.linalg.norm(uv[97] - uv[96]))
        w_r = float(np.linalg.norm(uv[121] - uv[120]))
        if w_l + w_r > 0.15:
            asym = (w_r - w_l) / (w_r + w_l)
            yaw_eye = asym * 62.0
            yaw_raw = 0.72 * yaw_nose + 0.28 * yaw_eye
        else:
            yaw_raw = yaw_nose
    else:
        yaw_raw = yaw_nose
    yaw_deg = float(np.clip(yaw_raw, -58.0, 58.0))

    # Pitch from vertical ratio of nose tip (178) below eye line relative to canonical neutral (~0.56 IOD)
    if sc[178] > 0.15 and sc[70] > 0.15:
        nose_v = float(uv[178, 1])
        pitch_deg = float(np.clip((nose_v - 0.56) * 58.0, -45.0, 45.0))
    elif sc[0] > 0.15:
        pitch_deg = float(np.clip((float(uv[0, 1]) - 0.56) * 58.0, -45.0, 45.0))
    else:
        pitch_deg = 0.0

    return yaw_deg, pitch_deg


def face_bbox(kps: np.ndarray, sc: np.ndarray, thresh: float = 0.25,
              indices: list[int] | None = None) -> tuple[float, float, float, float] | None:
    """Return pixel (x1, y1, x2, y2) bounding box of valid landmarks in indices, or None."""
    idxs = indices if indices is not None else FACE_CORE_INDICES
    valid = [i for i in idxs if sc[i] >= thresh]
    if len(valid) < 3:
        return None
    pts = kps[valid]
    return (
        float(pts[:, 0].min()),
        float(pts[:, 1].min()),
        float(pts[:, 0].max()),
        float(pts[:, 1].max()),
    )


def _select_person(people: list[dict], person_index: int = 0) -> dict | None:
    if not people:
        return None
    if person_index > 0:
        return people[min(len(people) - 1, int(person_index))]
    best = people[0]
    best_score = -1.0
    for p in people:
        if not isinstance(p, dict):
            continue
        raw = p.get("keypoints_2d")
        if raw is not None:
            arr = np.asarray(raw, dtype=np.float32)
            if arr.ndim == 1 and arr.size % 3 == 0:
                arr = arr.reshape(-1, 3)
            if arr.ndim == 2 and arr.shape[0] >= 308:
                v = arr[70:220, 2] > 0.1
                if np.any(v):
                    pts = arr[70:220][v]
                    area = max(1.0, float(np.ptp(pts[:, 0]) * np.ptp(pts[:, 1])))
                    score = float(pts[:, 2].mean()) * math.sqrt(area)
                    if score > best_score:
                        best_score = score
                        best = p
                    continue
        pk = p.get("pose_keypoints_2d")
        if pk:
            arr = np.asarray(pk, dtype=np.float32).reshape(-1, 3)
            score = float(arr[:, 2].mean())
            if score > best_score:
                best_score = score
                best = p
    return best


def parse_pose_keypoints(pose_keypoints: Any, person_index: int = 0) -> tuple[np.ndarray, np.ndarray, int, int, str]:
    """Parse ComfyUI POSE_KEYPOINT (list of frame dicts or single frame dict) into:
      (kps [T, 308, 2] float32, scores [T, 308] float32, canvas_w, canvas_h, fmt)
    Supports native Sapiens2 raw_308 directly, and maps OpenPose COCO_18 or BODY_25
    (with optional face/hand/foot landmarks) into Goliath-308 anchors so driving videos
    from DWPose/SDPose/OpenPose also work in Attach Head Motion."""
    if pose_keypoints is None:
        raise ValueError("pose_keypoints is None")
    if isinstance(pose_keypoints, dict):
        if "frames" in pose_keypoints:
            frames_raw = list(pose_keypoints["frames"])
        elif "people" in pose_keypoints:
            frames_raw = [pose_keypoints]
        else:
            raise ValueError("Unsupported pose dict structure (expected 'people' or 'frames')")
    elif isinstance(pose_keypoints, (list, tuple)):
        frames_raw = list(pose_keypoints)
    else:
        raise ValueError(f"Unsupported pose_keypoints type: {type(pose_keypoints).__name__}")

    if not frames_raw:
        raise ValueError("pose_keypoints contains zero frames")

    first_frame = frames_raw[0] if isinstance(frames_raw[0], dict) else {}
    cw = int(first_frame.get("canvas_width") or 512)
    ch = int(first_frame.get("canvas_height") or 512)
    T = len(frames_raw)
    kps = np.zeros((T, NUM_KEYPOINTS, 2), dtype=np.float32)
    scores = np.zeros((T, NUM_KEYPOINTS), dtype=np.float32)
    fmt = "empty"

    for t, fr in enumerate(frames_raw):
        if not isinstance(fr, dict):
            continue
        fw = float(fr.get("canvas_width") or cw)
        fh = float(fr.get("canvas_height") or ch)
        sx = cw / fw if fw > 1 else 1.0
        sy = ch / fh if fh > 1 else 1.0
        person = _select_person(fr.get("people") or [], person_index)
        if not isinstance(person, dict):
            continue

        raw308 = person.get("keypoints_2d")
        if raw308 is not None:
            arr = np.asarray(raw308, dtype=np.float32)
            if arr.ndim == 1 and arr.size % 3 == 0:
                arr = arr.reshape(-1, 3)
            if arr.ndim == 2 and arr.shape[0] >= NUM_KEYPOINTS and arr.shape[1] >= 3:
                pts = arr[:NUM_KEYPOINTS, :2].copy()
                sc = arr[:NUM_KEYPOINTS, 2].copy()
                # Detect normalized 0..1 coordinates
                v = sc > 1e-4
                if np.any(v) and float(np.max(np.abs(pts[v]))) <= 1.5:
                    pts[:, 0] *= float(cw)
                    pts[:, 1] *= float(ch)
                else:
                    pts[:, 0] *= sx
                    pts[:, 1] *= sy
                kps[t] = pts
                scores[t] = sc
                fmt = "raw_308"
                continue

        # Fallback: OpenPose / DWPose / SDPose (map full 18 body + 6 feet + 42 hands + 68 face)
        pk = person.get("pose_keypoints_2d")
        if pk:
            arr = np.asarray(pk, dtype=np.float32).reshape(-1, 3)
            v = arr[:, 2] > 1e-4
            if np.any(v) and float(np.max(np.abs(arr[v, :2]))) <= 1.5:
                arr[:, 0] *= float(cw)
                arr[:, 1] *= float(ch)
            else:
                arr[:, 0] *= sx
                arr[:, 1] *= sy
            op_map = GOLIATH_TO_BODY25 if arr.shape[0] == 25 else GOLIATH_TO_OP18
            for op_i, g_i in enumerate(op_map):
                if g_i >= 0 and op_i < arr.shape[0]:
                    kps[t, g_i] = arr[op_i, :2]
                    scores[t, g_i] = arr[op_i, 2]
            if arr.shape[0] > 0:
                kps[t, 178] = arr[0, :2]
                scores[t, 178] = arr[0, 2]
            # Derive acromion/olecranon helper slots if missing
            if scores[t, 5] > 0.1 and scores[t, 67] < 0.05:
                kps[t, 67], scores[t, 67] = kps[t, 5], scores[t, 5]
            if scores[t, 6] > 0.1 and scores[t, 68] < 0.05:
                kps[t, 68], scores[t, 68] = kps[t, 6], scores[t, 6]
            fmt = "openpose"

        ftk = person.get("foot_keypoints_2d")
        if ftk:
            ft_arr = np.asarray(ftk, dtype=np.float32).reshape(-1, 3)
            v = ft_arr[:, 2] > 1e-4
            if np.any(v) and float(np.max(np.abs(ft_arr[v, :2]))) <= 1.5:
                ft_arr[:, 0] *= float(cw)
                ft_arr[:, 1] *= float(ch)
            else:
                ft_arr[:, 0] *= sx
                ft_arr[:, 1] *= sy
            for fi_i in range(min(6, ft_arr.shape[0])):
                kps[t, 15 + fi_i] = ft_arr[fi_i, :2]
                scores[t, 15 + fi_i] = ft_arr[fi_i, 2]

        for h_key, start_g, wrist_g in (("hand_right_keypoints_2d", 21, 41), ("hand_left_keypoints_2d", 42, 62)):
            hk = person.get(h_key)
            if hk:
                h_arr = np.asarray(hk, dtype=np.float32).reshape(-1, 3)
                v = h_arr[:, 2] > 1e-4
                if np.any(v) and float(np.max(np.abs(h_arr[v, :2]))) <= 1.5:
                    h_arr[:, 0] *= float(cw)
                    h_arr[:, 1] *= float(ch)
                else:
                    h_arr[:, 0] *= sx
                    h_arr[:, 1] *= sy
                if h_arr.shape[0] >= 21:
                    if h_arr[0, 2] > scores[t, wrist_g]:
                        kps[t, wrist_g] = h_arr[0, :2]
                        scores[t, wrist_g] = h_arr[0, 2]
                    # OP hand order: 0=wrist, then 5 fingers × 4 joints (CMC->tip) -> Goliath base+3..base
                    for f_i in range(5):
                        g_base = start_g + f_i * 4
                        op_base = 1 + f_i * 4
                        for j_i, g_off in enumerate((3, 2, 1, 0)):
                            kps[t, g_base + g_off] = h_arr[op_base + j_i, :2]
                            scores[t, g_base + g_off] = h_arr[op_base + j_i, 2]

        fk = person.get("face_keypoints_2d")
        if fk:
            farr = np.asarray(fk, dtype=np.float32).reshape(-1, 3)
            v = farr[:, 2] > 1e-4
            if np.any(v) and float(np.max(np.abs(farr[v, :2]))) <= 1.5:
                farr[:, 0] *= float(cw)
                farr[:, 1] *= float(ch)
            else:
                farr[:, 0] *= sx
                farr[:, 1] *= sy
            if farr.shape[0] >= 68:
                # Map key dlib-68 eye corners & nose bridge so cranial_frame works accurately on OpenPose!
                dlib_map = [(36, 121), (39, 120), (42, 96), (45, 97), (27, 70), (30, 178), (33, 179), (48, 188), (54, 189), (51, 190), (57, 191)]
                for d_i, g_i in dlib_map:
                    kps[t, g_i] = farr[d_i, :2]
                    scores[t, g_i] = farr[d_i, 2]

    return kps, scores, cw, ch, fmt


def build_raw308_frame(kps: np.ndarray, sc: np.ndarray, canvas_w: int, canvas_h: int) -> dict[str, Any]:
    """Build one ComfyUI-Sapiens2 compatible raw_308 POSE_KEYPOINT frame dict."""
    arr = np.empty((NUM_KEYPOINTS, 3), dtype=np.float32)
    arr[:, :2] = kps[:NUM_KEYPOINTS]
    arr[:, 2] = sc[:NUM_KEYPOINTS]
    return {
        "canvas_width": int(canvas_w),
        "canvas_height": int(canvas_h),
        "people": [{"keypoints_2d": arr.tolist()}],
    }


def build_raw308_sequence(kps_seq: np.ndarray, sc_seq: np.ndarray, canvas_w: int, canvas_h: int) -> list[dict[str, Any]]:
    """Build a list of ComfyUI-Sapiens2 raw_308 POSE_KEYPOINT frame dicts from [T, 308, 2] + [T, 308]."""
    T = int(kps_seq.shape[0])
    return [build_raw308_frame(kps_seq[t], sc_seq[t], canvas_w, canvas_h) for t in range(T)]


def ensure_neck_valid(kps: np.ndarray, sc: np.ndarray) -> None:
    """Ensure neck slot (69) is populated from shoulders (5, 6) if missing/low confidence."""
    if sc[69] < 0.20 and sc[5] >= 0.20 and sc[6] >= 0.20:
        kps[69] = 0.5 * (kps[5] + kps[6])
        sc[69] = float(min(sc[5], sc[6]))


def body_frame(kps: np.ndarray, sc: np.ndarray) -> dict[str, Any]:
    """Compute canonical full-body measurements and anchor points from a Goliath-308 frame."""
    has_l_sh, has_r_sh = sc[5] >= 0.2, sc[6] >= 0.2
    has_l_hip, has_r_hip = sc[9] >= 0.2, sc[10] >= 0.2
    if has_l_sh and has_r_sh:
        chest = 0.5 * (kps[5] + kps[6])
        sh_w = max(16.0, float(np.linalg.norm(kps[5] - kps[6])))
    else:
        valid = np.where(sc[:70] >= 0.2)[0]
        pts = kps[valid] if len(valid) >= 2 else kps[70:220]
        chest = pts.mean(axis=0)
        sh_w = max(24.0, float(np.ptp(pts[:, 0])) * 0.45)

    if has_l_hip and has_r_hip:
        pelvis = 0.5 * (kps[9] + kps[10])
    else:
        pelvis = chest + np.array([0.0, sh_w * 1.45], dtype=np.float32)

    neck = kps[69].copy() if sc[69] >= 0.2 else chest.copy()
    torso_h = max(20.0, float(np.linalg.norm(chest - pelvis)))

    foot_ys = [float(kps[i, 1]) for i in (13, 14, 15, 16, 17, 18, 19, 20) if sc[i] >= 0.2]
    feet_y = max(foot_ys) if foot_ys else float(pelvis[1] + torso_h * 1.65)
    ankle_ys = [float(kps[i, 1]) for i in (13, 14) if sc[i] >= 0.2]
    ankle_y = float(np.mean(ankle_ys)) if ankle_ys else (feet_y - 0.12 * sh_w)

    face_valid = np.where(sc[70:220] >= 0.2)[0] + 70
    if len(face_valid) >= 5:
        head_y = float(np.min(kps[face_valid, 1])) - 0.15 * sh_w
    elif sc[0] >= 0.2:
        head_y = float(kps[0, 1]) - 0.28 * sh_w
    else:
        head_y = float(neck[1]) - 0.55 * sh_w

    body_h = max(60.0, feet_y - head_y)
    return {
        "pelvis": pelvis.astype(np.float32),
        "chest": chest.astype(np.float32),
        "neck": neck.astype(np.float32),
        "sh_w": sh_w,
        "torso_h": torso_h,
        "feet_y": feet_y,
        "ankle_y": ankle_y,
        "head_y": head_y,
        "body_h": body_h,
    }


def attach_rigid_group(
    kps_out: np.ndarray,
    kps0: np.ndarray,
    anchor_a: int,
    anchor_b: int,
    group_ids: list[int],
    scale_override: float | None = None,
) -> None:
    """Rigidly transform child landmarks (hands, feet, face/head) to follow bone (anchor_a -> anchor_b)."""
    v0 = kps0[anchor_b] - kps0[anchor_a]
    v1 = kps_out[anchor_b] - kps_out[anchor_a]
    l0 = float(np.linalg.norm(v0))
    l1 = float(np.linalg.norm(v1))
    if l0 < 1e-3 or l1 < 1e-3:
        delta = kps_out[anchor_b] - kps0[anchor_b]
        kps_out[group_ids] = kps0[group_ids] + delta[None, :]
        return
    da = math.atan2(float(v1[1]), float(v1[0])) - math.atan2(float(v0[1]), float(v0[0]))
    ca, sa = math.cos(da), math.sin(da)
    sc = float(scale_override) if scale_override is not None else float(np.clip(l1 / l0, 0.55, 1.85))
    rel = kps0[group_ids] - kps0[anchor_b][None, :]
    rx = (rel[:, 0] * ca - rel[:, 1] * sa) * sc
    ry = (rel[:, 0] * sa + rel[:, 1] * ca) * sc
    kps_out[group_ids, 0] = kps_out[anchor_b, 0] + rx
    kps_out[group_ids, 1] = kps_out[anchor_b, 1] + ry


def solve_2bone_ik(
    root: np.ndarray,
    mid_orig: np.ndarray,
    end_orig: np.ndarray,
    end_target: np.ndarray,
    L1: float,
    L2: float,
    pole_hint: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2D 2-bone analytic IK preserving original bend pole (knees/elbows never flip)."""
    d_vec = end_target - root
    dist = float(np.linalg.norm(d_vec))
    max_reach = max(1e-3, (L1 + L2) * 0.998)
    min_reach = max(1e-3, abs(L1 - L2) + 1e-3)
    if dist < 1e-5:
        return mid_orig.copy().astype(np.float32), end_target.copy().astype(np.float32)
    d_clamped = float(np.clip(dist, min_reach, max_reach))
    dir_u = d_vec / dist
    end_out = root + dir_u * d_clamped
    cos_a = float(np.clip((L1 * L1 + d_clamped * d_clamped - L2 * L2) / max(1e-6, 2.0 * L1 * d_clamped), -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    perp = np.array([-dir_u[1], dir_u[0]], dtype=np.float32)
    ref_v = pole_hint if pole_hint is not None else (mid_orig - root)
    side = 1.0 if float(np.dot(ref_v, perp)) >= 0.0 else -1.0
    mid_out = root + (dir_u * cos_a + perp * (side * sin_a)) * L1
    return mid_out.astype(np.float32), end_out.astype(np.float32)


def preserve_frame_meta(src_pose: Any, dst_seq: list[dict[str, Any]], keys: tuple[str, ...] = ("systms_tongue", "systms_body_3d", "systms_bone_curves")) -> None:
    """Carry forward non-breaking optional SYSTMS metadata dicts across chained pose nodes."""
    src_frames = src_pose["frames"] if (isinstance(src_pose, dict) and "frames" in src_pose) else (
        [src_pose] if isinstance(src_pose, dict) else (list(src_pose) if isinstance(src_pose, (list, tuple)) else [])
    )
    if not src_frames:
        return
    for fi, dst_fr in enumerate(dst_seq):
        src_fr = src_frames[min(fi, len(src_frames) - 1)]
        if not isinstance(src_fr, dict):
            continue
        for k in keys:
            if k in src_fr and k not in dst_fr:
                dst_fr[k] = src_fr[k]
