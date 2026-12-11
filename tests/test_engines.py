"""Pure-Python CPU unit tests for ComfyUI-SYSTMS-Pose engines (runs without ComfyUI)."""
from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PACK_ROOT = Path(__file__).resolve().parent.parent
PKG_NAME = "systms_pose_pkg"
if PKG_NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        PKG_NAME,
        PACK_ROOT / "__init__.py",
        submodule_search_locations=[str(PACK_ROOT)],
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = mod
    spec.loader.exec_module(mod)

from systms_pose_pkg.core import curves as C  # noqa: E402
from systms_pose_pkg.core import goliath308 as G  # noqa: E402
from systms_pose_pkg.core import widgets as Wg  # noqa: E402
from systms_pose_pkg import engine_ambient_face as EAmb  # noqa: E402
from systms_pose_pkg import engine_camera_motion as ECam  # noqa: E402
from systms_pose_pkg import engine_extract as EEx  # noqa: E402
from systms_pose_pkg import engine_face_morph as EMorph  # noqa: E402
from systms_pose_pkg import engine_face_mixer as EMix  # noqa: E402
from systms_pose_pkg import engine_face_rig as ERig  # noqa: E402
from systms_pose_pkg import engine_face_fx as EFX  # noqa: E402
from systms_pose_pkg import engine_head_motion as EHead  # noqa: E402
from systms_pose_pkg import engine_curve_shaper as EShape  # noqa: E402
from systms_pose_pkg import engine_music as EMus  # noqa: E402
from systms_pose_pkg import engine_lipsync as ELip  # noqa: E402
from systms_pose_pkg import engine_draw as EDraw  # noqa: E402


def _make_synthetic_face(
    w: int = 800,
    h: int = 1000,
    cx: float = 400.0,
    cy: float = 420.0,
    iod: float = 160.0,
    roll_deg: float = 0.0,
    brow_lift: float = 0.0,
    mouth_open: float = 0.0,
    smile: float = 0.0,
    eye_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a realistic synthetic 308-keypoint face in canonical proportions."""
    uv = np.zeros((G.NUM_KEYPOINTS, 2), dtype=np.float32)
    sc = np.full((G.NUM_KEYPOINTS,), 0.95, dtype=np.float32)
    sc[:70] = 0.2
    sc[0:5] = 0.95

    # Nose bridge 70..75
    for k_i, y_v in zip([70, 71, 74, 73, 75, 72], [0.0, 0.10, 0.22, 0.34, 0.45, 0.56]):
        uv[k_i] = [0.0, y_v]
    # Chin 76..77
    uv[76] = [0.0, 1.05 + mouth_open * 0.32]
    uv[77] = [0.0, 1.24 + mouth_open * 0.35]

    # Eyebrows (R: 78..86 at -x, L: 87..95 at +x)
    for seq, y_off, sgn in (
        (G.GROUPS["r_brow_upper"], -0.28, -1.0),
        (G.GROUPS["r_brow_lower"], -0.22, -1.0),
        (G.GROUPS["l_brow_upper"], -0.28, +1.0),
        (G.GROUPS["l_brow_lower"], -0.22, +1.0),
    ):
        for j, idx in enumerate(seq):
            t = j / max(1, len(seq) - 1)
            x = sgn * (0.20 + 0.58 * t)
            y = y_off - 0.04 * math.sin(t * math.pi) - brow_lift * 0.18
            uv[idx] = [x, y]

    # Eyes: L centered at (+0.50, 0.0), R centered at (-0.50, 0.0)
    ew = 0.22 * eye_scale
    eh = 0.08 * eye_scale
    for sgn, inner_i, outer_i, in_lo, out_lo, up_ids, crease_ids, lo_ids, iris_ids in (
        (+1.0, 96, 97, 144, 145, G.GROUPS["l_eye_upper_lid"], G.GROUPS["l_eye_crease"], G.GROUPS["l_eye_lower_lid"], G.GROUPS["l_iris"]),
        (-1.0, 120, 121, 161, 162, G.GROUPS["r_eye_upper_lid"], G.GROUPS["r_eye_crease"], G.GROUPS["r_eye_lower_lid"], G.GROUPS["r_iris"]),
    ):
        ex = sgn * 0.50
        uv[inner_i] = uv[in_lo] = [ex - sgn * ew, 0.0]
        uv[outer_i] = uv[out_lo] = [ex + sgn * ew, 0.0]
        for j, idx in enumerate(up_ids):
            t = (j + 1) / (len(up_ids) + 1)
            uv[idx] = [ex + sgn * (-ew + 2 * ew * t), -eh * math.sin(t * math.pi)]
        for j, idx in enumerate(crease_ids):
            t = (j + 1) / (len(crease_ids) + 1)
            uv[idx] = [ex + sgn * (-ew + 2 * ew * t), -(eh * 1.8) * math.sin(t * math.pi)]
        for j, idx in enumerate(lo_ids):
            t = (j + 1) / (len(lo_ids) + 1)
            uv[idx] = [ex + sgn * (-ew + 2 * ew * t), +eh * 0.75 * math.sin(t * math.pi)]
        uv[iris_ids[0]] = [ex, 0.0]
        for j in range(1, 9):
            ang = 2 * math.pi * (j - 1) / 8.0
            uv[iris_ids[j]] = [ex + eh * 0.85 * math.cos(ang), eh * 0.85 * math.sin(ang)]

    # Nose base 178..187
    uv[178] = [0.0, 0.54]
    uv[179] = [0.0, 0.62]
    uv[180] = [-0.22, 0.60]
    uv[181] = [+0.22, 0.60]
    for j, idx in enumerate(range(182, 188)):
        uv[idx] = [(-0.12 if j < 3 else 0.12), 0.60]

    # Mouth 188..219
    mw = 0.36
    my = 0.82
    uv[188] = uv[204] = [-mw, my - smile * 0.10]
    uv[189] = uv[205] = [+mw, my - smile * 0.10]
    uv[190] = [0.0, my - 0.06]
    uv[206] = [0.0, my - 0.02]
    uv[191] = [0.0, my + 0.07 + mouth_open * 0.40]
    uv[207] = [0.0, my + 0.03 + mouth_open * 0.36]
    for grp, y_base in (
        (G.GROUPS["upper_outer_lip"], my - 0.05),
        (G.GROUPS["upper_inner_lip"], my - 0.01),
        (G.GROUPS["lower_outer_lip"], my + 0.06 + mouth_open * 0.38),
        (G.GROUPS["lower_inner_lip"], my + 0.02 + mouth_open * 0.34),
    ):
        for j, idx in enumerate(grp):
            if idx in (190, 191, 206, 207):
                continue
            t = (j + 1) / (len(grp) + 1)
            uv[idx] = [-mw + 2 * mw * t, y_base]

    # Ears 220..271
    for ear_ids, sgn in ((G.GROUPS["l_ear"], +1.0), (G.GROUPS["r_ear"], -1.0)):
        for j, idx in enumerate(ear_ids):
            t = j / max(1, len(ear_ids) - 1)
            uv[idx] = [sgn * (1.02 + 0.08 * math.sin(t * math.pi)), -0.10 + 0.60 * t]

    ang = math.radians(roll_deg)
    x_ax = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
    y_ax = np.array([-x_ax[1], x_ax[0]], dtype=np.float32)
    origin = np.array([cx, cy], dtype=np.float32)
    kps = G.from_canonical(uv, origin, x_ax, y_ax, iod)
    kps, sc = G.apply_pupil_mode(kps, sc, mode="derive_from_iris")
    G.sync_coarse_head(kps, sc)
    return kps, sc


def _make_bank(target_kps, target_sc, ref_list, cw=800, ch=1000):
    poses = [EEx.make_pose_entry(k, s, w, h, f"ref_{i}") for i, (k, s, w, h) in enumerate(ref_list)]
    tgt = EEx.make_pose_entry(target_kps, target_sc, cw, ch, "target") if target_kps is not None else None
    return {
        "type": Wg.POSE_BANK,
        "version": 1,
        "crop_mode": "auto_pad_tight",
        "pupil_mode": "derive_from_iris",
        "score_floor": 0.3,
        "target": tgt,
        "poses": poses,
    }


class TestGoliath308(unittest.TestCase):
    def test_colors_and_pupils(self):
        self.assertEqual(len(G.KP_COLORS), 308)
        k, s = _make_synthetic_face()
        # Corrupt pupil indices 290..307 like Sapiens2 raw output
        k[290:308] = 999.0
        s[290:308] = 0.05
        k2, s2 = G.apply_pupil_mode(k, s, mode="derive_from_iris")
        # Derived left pupil center (290) matches left iris center (272)
        np.testing.assert_allclose(k2[290], k2[272], atol=1e-4)
        np.testing.assert_allclose(k2[299], k2[281], atol=1e-4)
        self.assertGreater(s2[290], 0.8)
        _, s_hide = G.apply_pupil_mode(k, s, mode="hide")
        self.assertEqual(float(s_hide[290:308].max()), 0.0)

    def test_cranial_roundtrip_and_openpose_parse(self):
        k, s = _make_synthetic_face(cx=310.0, cy=500.0, iod=140.0, roll_deg=25.0)
        o, x_ax, y_ax, iod, roll = G.cranial_frame(k, s)
        self.assertAlmostEqual(iod, 140.0, delta=0.5)
        self.assertAlmostEqual(math.degrees(roll), 25.0, delta=0.5)
        uv = G.to_canonical(k, o, x_ax, y_ax, iod)
        k_back = G.from_canonical(uv, o, x_ax, y_ax, iod)
        np.testing.assert_allclose(k_back[70:290], k[70:290], atol=1e-3)

        # OpenPose fallback parser works cleanly
        op_frame = {
            "canvas_width": 640, "canvas_height": 480,
            "people": [{"pose_keypoints_2d": [320, 240, 0.9] + [0, 0, 0] * 13 + [280, 200, 0.9, 360, 200, 0.9, 240, 210, 0.8, 400, 210, 0.8]}],
        }
        kp_p, sc_p, cw, ch, fmt = G.parse_pose_keypoints([op_frame])
        self.assertEqual((cw, ch, fmt), (640, 480, "openpose"))
        self.assertAlmostEqual(float(kp_p[0, 1, 0]), 360.0)

    def test_openpose_body25_head_landmarks(self):
        body = np.zeros((25, 3), dtype=np.float32)
        body[14] = [340, 460, 0.95]  # left ankle (BODY_25 index 14 -> Goliath 13, NOT right eye 2)
        body[15:19] = [
            [280, 200, 0.9], [360, 200, 0.8],  # right and left eyes
            [240, 210, 0.7], [400, 210, 0.6],  # right and left ears
        ]
        frame = {
            "canvas_width": 640, "canvas_height": 480,
            "people": [{"pose_keypoints_2d": body.flatten().tolist()}],
        }
        kps, scores, _, _, _ = G.parse_pose_keypoints(frame)
        head = [2, 1, 4, 3]
        np.testing.assert_array_equal(kps[0, head], body[15:19, :2])
        np.testing.assert_array_equal(scores[0, head], body[15:19, 2])
        np.testing.assert_array_equal(kps[0, 13], body[14, :2])


class TestFaceMorph(unittest.TestCase):
    def test_eases_and_frame0_anchor(self):
        for ease in EMorph.EASES:
            self.assertAlmostEqual(EMorph.ease_scalar(ease, 0.0), 0.0, places=5)
            self.assertAlmostEqual(EMorph.ease_scalar(ease, 1.0), 1.0, places=5)
        self.assertGreater(EMorph.ease_scalar("snappy_overshoot", 0.75, overshoot=0.25), 1.0)

        tk, ts = _make_synthetic_face(w=896, h=1200, cx=448, cy=500, iod=180, eye_scale=1.35)  # 2D big eyes!
        r1k, r1s = _make_synthetic_face(w=736, h=1104, cx=368, cy=480, iod=240, roll_deg=28.0, mouth_open=1.0)
        r2k, r2s = _make_synthetic_face(w=1024, h=1024, cx=512, cy=512, iod=150, brow_lift=1.0, smile=1.0)
        bank = _make_bank(tk, ts, [(r1k, r1s, 736, 1104), (r2k, r2s, 1024, 1024)], cw=896, ch=1200)

        seq, phase, st = EMorph.run_face_keypose_morph(
            bank, total_frames=41, include_target_as_first=True,
            adapt_mode="proportion_retarget", ease="snappy_overshoot",
            hold_ratio=0.25, feature_lag_frames=2.0,
        )
        self.assertEqual(len(seq), 41)
        self.assertEqual(seq[0]["canvas_width"], 896)
        self.assertEqual(seq[0]["canvas_height"], 1200)
        # Frame 0 matches target pose closely (zero frame-0 pop for Wan 2.2 I2V!)
        k_seq, s_seq, _, _, _ = G.parse_pose_keypoints(seq)
        np.testing.assert_allclose(k_seq[0, 188:220], tk[188:220], atol=1.5)
        # Target's big 2D eye width is preserved in proportion_retarget!
        tgt_eye_w = float(np.linalg.norm(tk[97] - tk[96]))
        mid_eye_w = float(np.linalg.norm(k_seq[20, 97] - k_seq[20, 96]))
        self.assertAlmostEqual(mid_eye_w, tgt_eye_w, delta=2.0)

    def test_phase_curve_custom_spline_and_chunk_parity(self):
        tk, ts = _make_synthetic_face(w=640, h=480, cx=320, cy=220, iod=110)
        r1k, r1s = _make_synthetic_face(w=640, h=480, cx=320, cy=220, iod=110, mouth_open=1.0)
        bank = _make_bank(tk, ts, [(r1k, r1s, 640, 480)], cw=640, ch=480)
        phase_c = [i / 19.0 for i in range(20)]
        spline = {"points": [[0.0, 0.0], [0.25, 0.8], [1.0, 1.0]], "interpolation": "monotone_cubic"}

        full, _, _ = EMorph.run_face_keypose_morph(
            bank, total_frames=20, phase_curve=phase_c, phase_mode="normalized_0_1",
            custom_ease_curve=spline, feature_lag_frames=0.0, start_frame=0,
        )
        part_a, _, _ = EMorph.run_face_keypose_morph(
            bank, total_frames=10, phase_curve=phase_c, phase_mode="normalized_0_1",
            custom_ease_curve=spline, feature_lag_frames=0.0, start_frame=0,
        )
        part_b, _, _ = EMorph.run_face_keypose_morph(
            bank, total_frames=10, phase_curve=phase_c, phase_mode="normalized_0_1",
            custom_ease_curve=spline, feature_lag_frames=0.0, start_frame=10,
        )
        kf, _, _, _, _ = G.parse_pose_keypoints(full)
        ka, _, _, _, _ = G.parse_pose_keypoints(part_a)
        kb, _, _, _, _ = G.parse_pose_keypoints(part_b)
        np.testing.assert_allclose(np.concatenate([ka, kb], axis=0), kf, atol=1e-4)


class TestFaceMixer(unittest.TestCase):
    def test_region_routing_isolates_features(self):
        tk, ts = _make_synthetic_face()
        r_brow_k, r_brow_s = _make_synthetic_face(brow_lift=1.0, mouth_open=1.0)
        r_mouth_k, r_mouth_s = _make_synthetic_face(brow_lift=-1.0, mouth_open=1.0)
        bank = _make_bank(tk, ts, [(r_brow_k, r_brow_s, 800, 1000), (r_mouth_k, r_mouth_s, 800, 1000)])

        # Route pose 0 ONLY to brows (weight=1), pose 1 ONLY to mouth (weight=0) -> mouth must NOT move!
        seq, _ = EMix.run_face_expression_mixer(
            bank, weights_list=[[1.0, 1.0], [0.0, 0.0]], total_frames=2,
            blend_mode="additive_deltas", region_routes="0:brows; 1:mouth",
        )
        k_out, _, _, _, _ = G.parse_pose_keypoints(seq)
        # Brows moved up (-y)
        self.assertLess(float(k_out[0, 90, 1]), float(tk[90, 1]) - 10.0)
        # Mouth stayed locked to target neutral!
        np.testing.assert_allclose(k_out[0, 188:220], tk[188:220], atol=1e-3)


class TestFaceRig(unittest.TestCase):
    def test_exact_bypass_symmetry_and_chunk_parity(self):
        tk, ts = _make_synthetic_face()
        base = [G.build_raw308_frame(tk, ts, 800, 1000)]

        # Exact bypass at mix=0
        bypass_seq, _ = ERig.run_face_feature_rig(base, total_frames=1, mix=0.0, brow_l_lift=1.0, mouth_open=1.0)
        self.assertIs(bypass_seq, base)

        # opposite_l_to_r Cadbury dancing eyebrows seesaw
        curve_l = [math.sin(t * 0.4) for t in range(16)]
        seq, _ = ERig.run_face_feature_rig(
            base, total_frames=16, brow_l_lift=curve_l, symmetry_lock="opposite_l_to_r",
            eye_l_open=-1.0, mouth_open=0.8,
        )
        k_out, s_out, _, _, _ = G.parse_pose_keypoints(seq)
        # At frame with positive curve_l (e.g. t=4, sin(1.6) ~ 1.0): left brow lifts (-y), right brow drops (+y)!
        self.assertLess(float(k_out[4, 90, 1]), float(tk[90, 1]) - 12.0)
        self.assertGreater(float(k_out[4, 81, 1]), float(tk[81, 1]) + 12.0)
        # Left eye wink closed hides iris confidence; right eye stays open!
        self.assertLess(float(s_out[4, 272]), 0.1)
        self.assertGreater(float(s_out[4, 281]), 0.8)
        # Mouth open drops lower lip & chin
        self.assertGreater(float(k_out[4, 191, 1]), float(tk[191, 1]) + 25.0)
        self.assertGreater(float(k_out[4, 77, 1]), float(tk[77, 1]) + 20.0)

        # Chunk parity with start_frame (including sub-frame timing_offset_frames!)
        seq_a, _ = ERig.run_face_feature_rig(base, total_frames=8, brow_l_lift=curve_l, timing_offset_frames=1.25, start_frame=0)
        seq_b, _ = ERig.run_face_feature_rig(base, total_frames=8, brow_l_lift=curve_l, timing_offset_frames=1.25, start_frame=8)
        seq_f, _ = ERig.run_face_feature_rig(base, total_frames=16, brow_l_lift=curve_l, timing_offset_frames=1.25, start_frame=0)
        ka, _, _, _, _ = G.parse_pose_keypoints(seq_a)
        kb, _, _, _, _ = G.parse_pose_keypoints(seq_b)
        kf, _, _, _, _ = G.parse_pose_keypoints(seq_f)
        np.testing.assert_allclose(np.concatenate([ka, kb], axis=0), kf, atol=1e-4)


class TestFaceMotionFX(unittest.TestCase):
    def test_all_12_templates_and_geometry_contracts(self):
        tk, ts = _make_synthetic_face(w=800, h=1000, cx=400, cy=420, iod=160)
        base = [G.build_raw308_frame(tk, ts, 800, 1000)]

        # 1. Exact bypass at mix=0
        byp, ph0, hint0, _ = EFX.run_face_motion_fx(base, motion="eyebrow_wave_wink", total_frames=1, mix=0.0)
        self.assertIs(byp, base)
        self.assertEqual(ph0, [0.0])
        self.assertTrue(len(hint0) > 20)

        # 2. Smoke-test all 12 templates + non-empty prompt_hint + frame-0 lock
        self.assertEqual(len(EFX.FX_MOTIONS), 12)
        for m_name in EFX.FX_MOTIONS:
            seq, ph, hint, st = EFX.run_face_motion_fx(
                base, motion=m_name, total_frames=12, cycle_frames=12.0, envelope_f0_lock=True,
            )
            self.assertEqual(len(seq), 12, m_name)
            self.assertEqual(len(ph), 12, m_name)
            self.assertTrue(len(hint) > 20, m_name)
            ko, _, _, _, _ = G.parse_pose_keypoints(seq)
            # Frame 0 is locked to base_pose when envelope_f0_lock=True
            np.testing.assert_allclose(ko[0, 70:290], tk[70:290], atol=1e-4, err_msg=m_name)
            # Motion actually moves landmarks later in the cycle
            max_disp = float(np.max(np.abs(ko[1:, 70:290] - tk[None, 70:290])))
            self.assertGreater(max_disp, 3.0, m_name)

        # 3. Eyebrow wave + synced eye wink closes eye when brow above it hits its trough + ping_pong continuity
        seq_eb, _, _, _ = EFX.run_face_motion_fx(
            base, motion="eyebrow_wave_wink", total_frames=48, cycle_frames=24.0,
            direction="left_to_right", playback="ping_pong", envelope_f0_lock=False,
        )
        k_eb, s_eb, _, _, _ = G.parse_pose_keypoints(seq_eb)
        # Right eye (iris 281) and left eye (iris 272) both wink shut (score drops < 0.25) during the wave!
        self.assertLess(float(s_eb[:, 281].min()), 0.25)
        self.assertLess(float(s_eb[:, 272].min()), 0.25)
        # Turnaround at frame 23 -> 24 -> 25 has NO discontinuous jump!
        brow_jump = float(np.max(np.abs(k_eb[24, 78:96] - k_eb[23, 78:96])))
        self.assertLess(brow_jump, 12.0)

        # 4. Strong wink: slams right eye (image-left) shut, drops right brow (+y), yanks right mouth corner (188) UP (-y)
        seq_sw, _, hint_sw, _ = EFX.run_face_motion_fx(
            base, motion="strong_wink", total_frames=13, cycle_frames=12.0,
            direction="left_to_right", envelope_f0_lock=False,
        )
        k_sw, s_sw, _, _, _ = G.parse_pose_keypoints(seq_sw)
        self.assertIn("cheekbone", hint_sw.lower())
        # Peak at frame 6 (phase=0.5)
        self.assertLess(float(s_sw[6, 281]), 0.1)  # right eye iris hidden
        self.assertGreater(float(s_sw[6, 272]), 0.8)  # opposite eye stays open
        self.assertGreater(float(k_sw[6, 81, 1]), float(tk[81, 1]) + 15.0)  # right brow drops (+y)
        self.assertLess(float(k_sw[6, 188, 1]), float(tk[188, 1]) - 20.0)  # right mouth corner yanks UP (-y)

        # 5. Crossed eyes: both irises converge INWARD (inter-iris distance shrinks dramatically!)
        seq_cx, _, _, _ = EFX.run_face_motion_fx(
            base, motion="crossed_eyes_goofy", total_frames=13, cycle_frames=12.0, envelope_f0_lock=False,
        )
        k_cx, _, _, _, _ = G.parse_pose_keypoints(seq_cx)
        base_dist = float(tk[272, 0] - tk[281, 0])
        peak_dist = float(k_cx[6, 272, 0] - k_cx[6, 281, 0])
        self.assertLess(peak_dist, base_dist - 30.0)

        # 6. Rodent chew circle: puckers mouth + orbits lips & nose
        seq_rc, _, _, _ = EFX.run_face_motion_fx(
            base, motion="rodent_chew_circle", total_frames=16, cycle_frames=16.0, envelope_f0_lock=False,
        )
        k_rc, _, _, _, _ = G.parse_pose_keypoints(seq_rc)
        lip_span_x = float(k_rc[:, 190, 0].max() - k_rc[:, 190, 0].min())
        nose_span_x = float(k_rc[:, 178, 0].max() - k_rc[:, 178, 0].min())
        self.assertGreater(lip_span_x, 30.0)
        self.assertGreater(nose_span_x, 10.0)

        # 7. driver_phase mode: beat pulse (0..1) hits peak strong_wink cleanly at driver == 1.0!
        drv = [0.0, 0.0, 0.5, 1.0, 0.5, 0.0]
        seq_dp, _, _, _ = EFX.run_face_motion_fx(
            base, motion="strong_wink", total_frames=6, playback="driver_phase", phase_driver=drv,
        )
        _, s_dp, _, _, _ = G.parse_pose_keypoints(seq_dp)
        self.assertGreater(float(s_dp[0, 281]), 0.8)
        self.assertLess(float(s_dp[3, 281]), 0.1)

        # 8. start_frame chunk parity (with envelope_f0_lock=True AND False!)
        for lock_f0 in (False, True):
            full, _, _, _ = EFX.run_face_motion_fx(
                base, motion="mouth_wave", total_frames=16, cycle_frames=12.0,
                playback="ping_pong", envelope_f0_lock=lock_f0, start_frame=0,
            )
            pa, _, _, _ = EFX.run_face_motion_fx(
                base, motion="mouth_wave", total_frames=8, cycle_frames=12.0,
                playback="ping_pong", envelope_f0_lock=lock_f0, start_frame=0,
            )
            pb, _, _, _ = EFX.run_face_motion_fx(
                base, motion="mouth_wave", total_frames=8, cycle_frames=12.0,
                playback="ping_pong", envelope_f0_lock=lock_f0, start_frame=8,
            )
            kf, _, _, _, _ = G.parse_pose_keypoints(full)
            ka, _, _, _, _ = G.parse_pose_keypoints(pa)
            kb, _, _, _, _ = G.parse_pose_keypoints(pb)
            np.testing.assert_allclose(np.concatenate([ka, kb], axis=0), kf, atol=1e-4)


class TestAttachHeadMotion(unittest.TestCase):
    def test_relative_frame0_and_bypass(self):
        tk, ts = _make_synthetic_face(roll_deg=0.0)
        face_seq = G.build_raw308_sequence(np.repeat(tk[None], 10, axis=0), np.repeat(ts[None], 10, axis=0), 800, 1000)

        # Driving video starts at 10 deg roll and rotates to 25 deg roll (+15 deg delta)
        drv_k, drv_s = [], []
        for t in range(10):
            dk, ds = _make_synthetic_face(cx=400 + t * 5.0, cy=420, roll_deg=10.0 + t * 1.5)
            drv_k.append(dk)
            drv_s.append(ds)
        drv_seq = G.build_raw308_sequence(np.stack(drv_k), np.stack(drv_s), 800, 1000)

        out, y_o, p_o, r_o, _ = EHead.run_attach_head_motion(
            face_seq, driving_pose=drv_seq, mode="relative_to_frame0", smoothing=0.0,
        )
        ko, _, _, _, _ = G.parse_pose_keypoints(out)
        # Frame 0 matches input face_seq cleanly (zero pop!)
        np.testing.assert_allclose(ko[0, 70:290], tk[70:290], atol=1.0)
        self.assertAlmostEqual(r_o[0], 0.0, delta=0.2)
        self.assertGreater(r_o[-1], 10.0)

        # Exact bypass at mix=0
        byp, _, _, _, _ = EHead.run_attach_head_motion(face_seq, driving_pose=drv_seq, mix=0.0)
        self.assertIs(byp, face_seq)

        # Far ear occlusion on strong yaw
        out_y, _, _, _, _ = EHead.run_attach_head_motion(face_seq, yaw_deg=26.0, hide_occluded_ear=True)
        _, so_y, _, _, _ = G.parse_pose_keypoints(out_y)
        self.assertLess(float(so_y[0, G.GROUPS["l_ear"]].mean()), 0.1)
        self.assertGreater(float(so_y[0, G.GROUPS["r_ear"]].mean()), 0.8)

    def test_zero_angle_continuity_no_ear_pop(self):
        """Regression guard: moving from 0.0 deg to tiny non-zero yaw/pitch/roll must NEVER pop ears or nose."""
        tk, ts = _make_synthetic_face(w=800, h=1000, cx=400, cy=420, iod=160)
        k0, _ = EHead.apply_25d_head_transform(tk, ts, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0)
        # Just above the 1e-4 threshold: must match 0.0 deg to sub-0.01px across all face & ear landmarks
        k_eps, _ = EHead.apply_25d_head_transform(tk, ts, yaw_deg=0.001, pitch_deg=0.001, roll_deg=0.001)
        np.testing.assert_allclose(k_eps[70:290], k0[70:290], atol=0.02)
        # Small real frame-1 motion (0.5 deg): ear span must stay smooth (< 2px change, not a ~28px snap!)
        k_small, _ = EHead.apply_25d_head_transform(tk, ts, yaw_deg=0.5, pitch_deg=0.2, roll_deg=0.2)
        ear_jump = float(np.max(np.abs(k_small[220:272] - k0[220:272])))
        self.assertLess(ear_jump, 2.5)

    def test_depth_map_hidden_ear_reveal_and_groove_driver(self):
        # 1. Build a 3/4-turned synthetic face where left ear (220..245) is hidden (score=0.05)
        tk, ts = _make_synthetic_face(w=640, h=800, cx=320, cy=360, iod=140)
        # Rotate face +24 deg yaw first to simulate a 3/4 portrait still with occluded left ear
        tk34, ts34 = EHead.apply_25d_head_transform(tk, ts, yaw_deg=24.0, pitch_deg=0.0, roll_deg=0.0, hide_occluded_ear=True)
        ts34[220:246] = 0.05  # left ear occluded in the input still
        face_seq = G.build_raw308_sequence(np.repeat(tk34[None], 12, axis=0), np.repeat(ts34[None], 12, axis=0), 640, 800)

        # Synthetic depth map: bright near nose, darker near ears
        yy, xx = np.mgrid[0:800, 0:640].astype(np.float32)
        nx, ny = float(tk34[178, 0]), float(tk34[178, 1])
        dm = np.exp(-(((xx - nx) / 170.0) ** 2 + ((yy - ny) / 220.0) ** 2))
        depth_t = torch.from_numpy(dm)[None, ..., None].repeat(1, 1, 1, 3)

        # Turn head back left by -28 deg -> total_yaw ~ -4 deg -> hidden left ear must REVEAL!
        yaw_turn = [0.0] + [-28.0 * (t / 11.0) for t in range(1, 12)]
        out, y_o, _, _, st = EHead.run_attach_head_motion(
            face_seq, depth_map=depth_t, depth_strength=1.0,
            reconstruct_hidden_ear=True, hide_occluded_ear=True, yaw_deg=yaw_turn,
        )
        ko, so, _, _, _ = G.parse_pose_keypoints(out)
        self.assertEqual(st["ear_synth"], "l_ear")
        self.assertTrue(str(st["depth"]).startswith("depth_map"))
        # Frame 0: hidden ear stays hidden (zero frame-0 pop!)
        self.assertLess(float(so[0, 220:246].mean()), 0.15)
        # Frame 11: after turning to expose left side, reconstructed left ear emerged cleanly!
        self.assertGreater(float(so[-1, 220:246].mean()), 0.70)

        # 2. Direct 1-wire musical groove_driver rotates head in BOTH +/- yaw directions on alternating beats!
        front_seq = G.build_raw308_sequence(np.repeat(tk[None], 32, axis=0), np.repeat(ts[None], 32, axis=0), 640, 800)
        beats = [0.0] * 32
        for pk in (6, 14, 22, 28):
            beats[pk - 1] = 0.4
            beats[pk] = 1.0
            beats[pk + 1] = 0.5
        _, gy, gp, gr, st_g = EHead.run_attach_head_motion(
            front_seq, groove_driver=beats, groove_style="nod_and_sway",
            groove_yaw_deg=15.0, groove_pitch_deg=8.0, groove_roll_deg=6.0,
        )
        self.assertAlmostEqual(gy[0], 0.0, places=4)
        self.assertGreater(max(gy), 10.0)
        self.assertLess(min(gy), -10.0)
        self.assertGreater(max(gp), 6.0)
        self.assertGreaterEqual(min(gp), -0.1)

        # 3. Single-frame face_pose automatically expands to match driving_pose / groove_driver length!
        one_frame = [G.build_raw308_frame(tk, ts, 640, 800)]
        out_exp, gy_exp, _, _, _ = EHead.run_attach_head_motion(
            one_frame, groove_driver=beats, groove_style="nod_and_sway",
        )
        self.assertEqual(len(out_exp), 32)
        self.assertEqual(len(gy_exp), 32)


class TestCurveShaper(unittest.TestCase):
    def test_bipolar_invert_and_drop_pulse(self):
        # 4 clean beat pulses at f6, f14, f22, f30
        x = [0.0] * 36
        for pk in (6, 14, 22, 30):
            x[pk - 1] = 0.45
            x[pk] = 1.0
            x[pk + 1] = 0.55
            x[pk + 2] = 0.2

        # bipolar_alternate: beats alternate +1, -1, +1, -1 and return to 0 between hits!
        out_alt, inv_alt, prev, st = EShape.shape_curve(x, mode="bipolar_alternate", strength=1.0)
        self.assertGreater(out_alt[6], 0.9)
        self.assertLess(out_alt[14], -0.9)
        self.assertGreater(out_alt[22], 0.9)
        self.assertLess(out_alt[30], -0.9)
        self.assertAlmostEqual(out_alt[0], 0.0, places=4)
        self.assertAlmostEqual(inv_alt[6], -out_alt[6], places=5)
        self.assertEqual(prev.ndim, 4)

        # bipolar_swing: starts at 0, holds +1 then swings to -1
        out_sw, _, _, _ = EShape.shape_curve(x, mode="bipolar_swing", strength=15.0)
        self.assertAlmostEqual(out_sw[0], 0.0, places=4)
        self.assertGreater(out_sw[6], 10.0)
        self.assertLess(out_sw[14], -10.0)

        # invert: 1 when input is 0, 0 when input peaks (and negative strength maps straight to eye blink -1!)
        out_inv, _, _, _ = EShape.shape_curve(x, mode="invert", strength=-1.0)
        self.assertAlmostEqual(out_inv[0], -1.0, places=4)
        self.assertAlmostEqual(out_inv[6], 0.0, places=4)

        # drop_pulse: stays 0 before first hit, fires specifically when peak drops!
        out_drop, _, _, _ = EShape.shape_curve(x, mode="drop_pulse", strength=1.0)
        self.assertAlmostEqual(out_drop[0], 0.0, places=4)
        self.assertAlmostEqual(out_drop[6], 0.0, places=4)
        self.assertGreater(max(out_drop[7:12]), 0.4)

        # Large-angle curves (e.g. 190..1080) must pass unclipped
        out_tw, inv_tw, prev_tw, _ = EShape.shape_curve(x, mode="bipolar_swing", strength=190.0)
        self.assertGreater(max(out_tw), 185.0)
        self.assertLess(min(out_tw), -185.0)
        self.assertAlmostEqual(inv_tw[6], -out_tw[6], places=4)
        self.assertEqual(prev_tw.ndim, 4)

        out_full, _, _, _ = EShape.shape_curve([0.0, 1.0], mode="scale", strength=1080.0)
        self.assertAlmostEqual(out_full[1], 1080.0, places=4)


class TestMusicBandsAndDraw(unittest.TestCase):
    def test_music_band_frequency_isolation(self):
        sr = 44100
        dur = 2.0
        t = np.arange(int(sr * dur), dtype=np.float32) / sr
        # First second: 60Hz sub kick pulse; second second: 8000Hz hi-hat shimmer
        env1 = ((t < 1.0) * (0.5 + 0.5 * np.sin(2 * math.pi * 2.0 * t))).astype(np.float32)
        env2 = ((t >= 1.0) * (0.5 + 0.5 * np.sin(2 * math.pi * 4.0 * t))).astype(np.float32)
        sig = env1 * np.sin(2 * math.pi * 60.0 * t) + env2 * np.sin(2 * math.pi * 8000.0 * t)
        audio = {"waveform": torch.from_numpy(sig).view(1, 1, -1), "sample_rate": sr}

        curves, preview, st = EMus.extract_music_bands(audio, fps=16.0, frames=32, punch=1.2, threshold=0.1, start_frame=4)
        self.assertEqual(len(curves["kick_sub"]), 36)  # 4 start_frame pad + 32 frames
        self.assertEqual(curves["kick_sub"][:4], [0.0, 0.0, 0.0, 0.0])
        # Kick dominates first half, hihat dominates second half
        kick_h1 = np.mean(curves["kick_sub"][4:20])
        kick_h2 = np.mean(curves["kick_sub"][20:36])
        hat_h1 = np.mean(curves["hihat_air"][4:20])
        hat_h2 = np.mean(curves["hihat_air"][20:36])
        self.assertGreater(kick_h1, kick_h2 * 3.0)
        self.assertGreater(hat_h2, hat_h1 * 3.0)
        self.assertEqual(preview.ndim, 4)

    def test_music_realtime_lock_peak_on_beat_and_lead(self):
        """Regression guard: long audio must never time-stretch when frames < audio_dur*fps,
        peak_on_beat must ramp UP before the hit and peak cleanly ON the beat (or earlier by lead_frames)."""
        sr = 44100
        dur = 6.0  # 96 frames @ 16 fps
        n = int(sr * dur)
        x = np.zeros(n, dtype=np.float32)
        # Exact kicks at t = 1.0s (f16), 2.0s (f32), 3.0s (f48) @ 16 fps
        for t0 in (1.0, 2.0, 3.0):
            i0 = int(t0 * sr)
            L = int(0.16 * sr)
            lt = np.arange(L) / sr
            freq = 55.0 + 45.0 * np.exp(-lt * 30.0)
            ph = 2.0 * math.pi * np.cumsum(freq) / sr
            x[i0:i0 + L] += (np.sin(ph) * np.exp(-lt * 18.0) * np.minimum(1.0, lt / 0.003)).astype(np.float32)
        audio = {"waveform": torch.from_numpy(x)[None, None, :], "sample_rate": sr}

        # Slicing a 6s song to 65 frames must keep kicks at EXACT f16, f32, f48 (NOT 11, 22, 32!)
        c0, _, _ = EMus.extract_music_bands(
            audio, fps=16.0, frames=65, envelope_mode="peak_on_beat",
            lead_frames=0.0, attack_frames=1.5, release_frames=3.5,
        )
        k0 = np.array(c0["kick_sub"])
        b0 = np.array(c0["beat_pulse"])
        self.assertEqual(int(np.argmax(k0[10:22]) + 10), 16)
        self.assertEqual(int(np.argmax(k0[26:38]) + 26), 32)
        self.assertEqual(int(np.argmax(k0[42:54]) + 42), 48)
        # Beat pulse lands dead-on f16 (no +2f ghost peak!)
        self.assertIn(int(np.argmax(b0[10:22]) + 10), (16,))
        # Anticipation already ramping UP on f15 before the f16 hit!
        self.assertGreater(k0[15], 0.25)
        self.assertLess(k0[15], k0[16])

        # lead_frames=+1.5 advances visual peak 1..2 frames BEFORE audio (f14..f15)
        c_lead, _, _ = EMus.extract_music_bands(
            audio, fps=16.0, frames=65, envelope_mode="peak_on_beat",
            lead_frames=1.5, attack_frames=1.5, release_frames=3.5,
        )
        k_lead = np.array(c_lead["kick_sub"])
        self.assertIn(int(np.argmax(k_lead[10:22]) + 10), (14, 15))

        # audio_offset_sec=1.0 puts the t=2.0s kick cleanly at f16!
        c_off, _, _ = EMus.extract_music_bands(
            audio, fps=16.0, frames=40, envelope_mode="peak_on_beat",
            lead_frames=0.0, audio_offset_sec=1.0,
        )
        k_off = np.array(c_off["kick_sub"])
        self.assertEqual(int(np.argmax(k_off[10:22]) + 10), 16)

    def test_draw_sapiens2_and_lazy_overlay(self):
        tk, ts = _make_synthetic_face(w=512, h=512, cx=256, cy=240, iod=100)
        seq = [G.build_raw308_frame(tk, ts, 512, 512)]
        bg = torch.full((1, 512, 512, 3), 0.5, dtype=torch.float32)

        pose_img, ov_img, st = EDraw.render_sapiens2_pose(
            seq, draw_region="face_only", point_radius=3.0, scale_radius_to_res=False,
            preview_bg=bg, need_overlay=True,
        )
        self.assertEqual(tuple(pose_img.shape), (1, 512, 512, 3))
        self.assertEqual(pose_img.dtype, torch.float32)
        self.assertEqual(pose_img.device.type, "cpu")
        self.assertEqual(tuple(ov_img.shape), (1, 512, 512, 3))
        self.assertGreater(st["avg_dots"], 200)

        # Unconnected preview_bg zero-copy mirrors pose_img (never returns a blank 8x8 frame!)
        pose_nobg, ov_nobg, _ = EDraw.render_sapiens2_pose(
            seq, preview_bg=None, need_overlay=True,
        )
        self.assertIs(ov_nobg, pose_nobg)
        self.assertEqual(tuple(ov_nobg.shape), (1, 512, 512, 3))

    def test_voice_lipsync_ipa_mapping_visemes_and_tongue_silhouette(self):
        # 1. IPA phoneme-to-viseme mapping accuracy (including diphthongs & multilingual tones)
        self.assertEqual(ELip.ipa_to_viseme("θ"), ("TH", None))
        self.assertEqual(ELip.ipa_to_viseme("ð"), ("TH", None))
        self.assertEqual(ELip.ipa_to_viseme("l"), ("L", None))
        self.assertEqual(ELip.ipa_to_viseme("r"), ("OH", None))  # R must never trigger L tongue!
        self.assertEqual(ELip.ipa_to_viseme("f"), ("FV", None))
        self.assertEqual(ELip.ipa_to_viseme("p"), ("MBP", None))
        self.assertEqual(ELip.ipa_to_viseme("uː"), ("OO", None))
        self.assertEqual(ELip.ipa_to_viseme("aɪ"), ("AA", "EE"))
        self.assertEqual(ELip.ipa_to_viseme("ɑ5"), ("AA", None))
        self.assertEqual(ELip.ipa_to_viseme("<pad>"), ("REST", None))

        # 2. Biomechanical viseme differentiation on Goliath-308
        tk, ts = _make_synthetic_face(w=640, h=640, cx=320, cy=300, iod=140)
        k_aa, _ = ELip.deform_mouth_viseme(tk, ts, ELip.VISEME_PARAMS[ELip.VISEME_TO_IDX["AA"]], exaggeration=1.2)
        k_oo, _ = ELip.deform_mouth_viseme(tk, ts, ELip.VISEME_PARAMS[ELip.VISEME_TO_IDX["OO"]], exaggeration=1.2)
        k_ee, _ = ELip.deform_mouth_viseme(tk, ts, ELip.VISEME_PARAMS[ELip.VISEME_TO_IDX["EE"]], exaggeration=1.2)
        k_mbp, _ = ELip.deform_mouth_viseme(tk, ts, ELip.VISEME_PARAMS[ELip.VISEME_TO_IDX["MBP"]], exaggeration=1.2)
        k_th, _ = ELip.deform_mouth_viseme(tk, ts, ELip.VISEME_PARAMS[ELip.VISEME_TO_IDX["TH"]], exaggeration=1.2)

        # AA opens jaw widest; MBP stays sealed; OO is narrower than EE
        self.assertGreater(float(k_aa[207, 1] - k_aa[206, 1]), float(k_mbp[207, 1] - k_mbp[206, 1]) + 20.0)
        self.assertLess(abs(float(k_oo[189, 0] - k_oo[188, 0])), abs(float(k_ee[189, 0] - k_ee[188, 0])) - 20.0)

        # 3. End-to-end DSP fallback + exact mix=0 bypass + animate-on-2s stepping
        sr = 16000
        t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
        wf = np.zeros_like(t)
        m = (t >= 0.5) & (t <= 1.2)
        wf[m] = 0.6 * np.sin(2.0 * np.pi * 850.0 * t[m]) + 0.3 * np.sin(2.0 * np.pi * 1600.0 * t[m])
        audio = {"waveform": torch.from_numpy(wf)[None, None, :], "sample_rate": sr}
        base = [G.build_raw308_frame(tk, ts, 640, 640)]

        seq_byp, _, _, _, _, _, _, _ = ELip.run_voice_lipsync(base, audio, fps=16.0, total_frames=1, engine="acoustic_formant", mix=0.0)
        self.assertIs(seq_byp, base)

        seq2, eng, jaw, t_out, t_up, script, prev, st = ELip.run_voice_lipsync(
            base, audio, fps=16.0, total_frames=32, engine="acoustic_formant", step_frames=2,
        )
        self.assertEqual(len(seq2), 32)
        self.assertEqual(len(eng), 32)
        self.assertEqual(tuple(prev.shape[:1]), (1,))
        self.assertGreater(max(jaw), 0.1)
        k2, _, _, _, _ = G.parse_pose_keypoints(seq2)
        np.testing.assert_allclose(k2[10], k2[11], atol=1e-4)

        # 4. Tongue silhouette rendering paints extra non-dot pixels behind open TH mouth, zero on closed MBP or off
        fr_th = G.build_raw308_frame(k_th, ts, 640, 640)
        fr_th["systms_tongue"] = {"out": 1.0, "up": 0.0, "viseme": "TH"}
        p_off, _, _ = EDraw.render_sapiens2_pose([fr_th], tongue_hint="off")
        p_crisp, _, st_c = EDraw.render_sapiens2_pose([fr_th], tongue_hint="crisp_pink", tongue_opacity=0.9)
        p_pink, _, _ = EDraw.render_sapiens2_pose([fr_th], tongue_hint="subtle_pink", tongue_opacity=0.6)
        p_gray, _, _ = EDraw.render_sapiens2_pose([fr_th], tongue_hint="gray_silhouette", tongue_opacity=0.6)
        self.assertEqual(st_c["tongue"], "crisp_pink")
        self.assertEqual(p_crisp.device.type, "cpu")
        self.assertGreater((p_crisp - p_off).abs().sum().item(), 100.0)
        self.assertGreater((p_pink - p_off).abs().sum().item(), 50.0)
        self.assertGreater((p_gray - p_off).abs().sum().item(), 50.0)
        delta_rgb = (p_crisp - p_off).clamp(min=0.0).sum(dim=(0, 1, 2))
        self.assertGreater(float(delta_rgb[0]), float(delta_rgb[1]) * 1.4)

        # Closed MBP mouth never paints a tongue even if tongue_out=1.0 is forced
        fr_mbp = G.build_raw308_frame(k_mbp, ts, 640, 640)
        fr_mbp["systms_tongue"] = {"out": 1.0, "up": 1.0, "viseme": "MBP"}
        p_mbp_off, _, _ = EDraw.render_sapiens2_pose([fr_mbp], tongue_hint="off")
        p_mbp_crisp, _, _ = EDraw.render_sapiens2_pose([fr_mbp], tongue_hint="crisp_pink", tongue_opacity=0.9)
        self.assertEqual(float((p_mbp_crisp - p_mbp_off).abs().sum().item()), 0.0)


def _make_synthetic_body(
    w: int = 512,
    h: int = 704,
    cx: float = 256.0,
    feet_y: float = 640.0,
    arm_raise_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a realistic full-body synthetic Goliath-308 standing pose (head + torso + arms + hands + legs + feet)."""
    k, s = _make_synthetic_face(w=w, h=h, cx=cx, cy=feet_y - 490.0, iod=32.0)
    s[:70] = 0.95
    # Neck, shoulders, hips
    k[69] = [cx, feet_y - 430.0]
    k[5] = [cx + 58.0, feet_y - 418.0]   # L shoulder (image-right)
    k[6] = [cx - 58.0, feet_y - 418.0]   # R shoulder (image-left)
    k[67], k[68] = k[5].copy(), k[6].copy()
    k[9] = [cx + 38.0, feet_y - 255.0]   # L hip
    k[10] = [cx - 38.0, feet_y - 255.0]  # R hip
    # Legs & feet
    k[11] = [cx + 40.0, feet_y - 130.0]  # L knee
    k[12] = [cx - 40.0, feet_y - 130.0]  # R knee
    k[13] = [cx + 42.0, feet_y - 18.0]   # L ankle
    k[14] = [cx - 42.0, feet_y - 18.0]   # R ankle
    k[15], k[16], k[17] = [cx + 50.0, feet_y], [cx + 60.0, feet_y - 4.0], [cx + 34.0, feet_y - 6.0]
    k[18], k[19], k[20] = [cx - 50.0, feet_y], [cx - 60.0, feet_y - 4.0], [cx - 34.0, feet_y - 6.0]
    # Arms (optionally raised by arm_raise_deg around shoulders)
    for sh_i, el_i, wr_i, h_start, sgn in ((5, 7, 62, 42, +1.0), (6, 8, 41, 21, -1.0)):
        ang = math.radians(90.0 - sgn * (10.0 + arm_raise_deg))
        d = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
        k[el_i] = k[sh_i] + d * 95.0
        k[wr_i] = k[el_i] + d * 88.0
        # 5 simple fingers radiating slightly from wrist
        for f in range(5):
            base = h_start + f * 4
            fa = ang + (f - 2) * 0.14
            fd = np.array([math.cos(fa), math.sin(fa)], dtype=np.float32)
            for j, g_off in enumerate((3, 2, 1, 0)):
                k[base + g_off] = k[wr_i] + fd * (10.0 + j * 7.0)
    G.sync_coarse_head(k, s)
    return k, s


class TestAmbientFaceLife(unittest.TestCase):
    def test_all_presets_frame0_lock_and_distinct_personalities(self):
        k0, s0 = _make_synthetic_face(w=640, h=800, cx=320.0, cy=360.0, iod=140.0)
        base = [G.build_raw308_frame(k0, s0, 640, 800)]

        # 1. Exact bypass at mix=0 on matching frame count
        base_16 = [G.build_raw308_frame(k0, s0, 640, 800) for _ in range(16)]
        byp, bl0, gx0, y0, p0, r0, _, prev0, st0 = EAmb.run_ambient_face(base_16, preset="twitchy", mix=0.0)
        self.assertIs(byp, base_16)
        self.assertEqual(bl0, [0.0] * 16)
        self.assertEqual(y0, [0.0] * 16)
        self.assertIsNone(prev0)
        self.assertIn("bypass", st0["mix"])

        # 2. Custom preset probability mapping is exact linear identity
        for val in (0.0, 0.25, 0.5, 0.75, 1.0):
            self.assertAlmostEqual(EAmb._effective_prob(val, 0.5, 1.0), val, places=6)
        # Any preset maps 0.0 -> 0.0 and 0.5 -> p_preset
        self.assertEqual(EAmb._effective_prob(0.0, 0.90, 2.0), 0.0)
        self.assertAlmostEqual(EAmb._effective_prob(0.5, 0.88, 1.0), 0.88, places=6)

        # 3. Smoke-test all 12 emotion presets (frame-0 lock, finite output, prompt hint, preview tensor)
        preset_stats: dict[str, dict] = {}
        preset_mouth_y: dict[str, float] = {}
        preset_nose_y: dict[str, float] = {}
        for pname in EAmb.AMBIENT_PRESETS:
            seq, bl, gx, yw, pt, rl, hint, prev, st = EAmb.run_ambient_face(
                base, preset=pname, total_frames=96, fps=16.0, seed=42,
                envelope_f0_lock=True, make_preview=(pname == "natural_calm"),
            )
            self.assertEqual(len(seq), 96, pname)
            self.assertEqual(len(bl), 96, pname)
            self.assertTrue(bool(hint), pname)
            ko, so, _, _, _ = G.parse_pose_keypoints(seq)
            self.assertTrue(np.all(np.isfinite(ko)), pname)
            # Frame 0 matches input bit-exact (zero I2V jump!)
            np.testing.assert_allclose(ko[0, 70:290], k0[70:290], atol=1e-4)
            # Subsequent frames genuinely move (face is alive!)
            self.assertGreater(float(np.abs(ko[4:, 70:290] - k0[None, 70:290]).max()), 1.0, pname)
            if pname == "natural_calm":
                self.assertIsNotNone(prev)
                self.assertEqual(prev.ndim, 4)
                self.assertEqual(int(prev.shape[-1]), 3)
            preset_stats[pname] = st
            # Track mouth corner curvature relative to lip center (negative = corners lifted into smile, positive = downturn)
            corner_y = 0.5 * (ko[10:, 188, 1] + ko[10:, 189, 1])
            midlip_y = 0.5 * (ko[10:, 190, 1] + ko[10:, 191, 1])
            preset_mouth_y[pname] = float(np.mean(corner_y - midlip_y))
            preset_nose_y[pname] = float(np.mean(ko[10:, 178, 1]))

        # Distinct emotional personalities:
        # twitchy has more twitches than natural_calm; happy smiles more upward than sad_melancholic;
        # sad_melancholic pitches chin lower (+Y) than confident_smirk!
        self.assertGreater(preset_stats["twitchy"]["twitches"], preset_stats["natural_calm"]["twitches"])
        self.assertLess(preset_mouth_y["happy"], preset_mouth_y["sad_melancholic"])
        self.assertGreater(preset_nose_y["sad_melancholic"], preset_nose_y["confident_smirk"])

    def test_probability_mutes_chunk_parity_speech_guard_and_depth(self):
        k0, s0 = _make_synthetic_face(w=640, h=800, cx=320.0, cy=360.0, iod=140.0)
        base = [G.build_raw308_frame(k0, s0, 640, 800)]

        # 1. Zeroing individual probabilities strictly mutes those channels even on intense presets!
        seq_mute, bl, gx, yw, pt, rl, _, _, _ = EAmb.run_ambient_face(
            base, preset="twitchy", total_frames=64, fps=16.0, seed=7,
            blink_prob=0.0, gaze_prob=0.0, lip_prob=0.0,
            head_yaw_prob=0.0, head_pitch_prob=0.0, head_roll_prob=0.0,
            twitch_prob=0.0, breathing=0.0,
            envelope_f0_lock=False, make_preview=False,
        )
        self.assertEqual(max(bl), 0.0)
        self.assertEqual(max(abs(v) for v in gx), 0.0)
        self.assertEqual(max(abs(v) for v in yw), 0.0)
        self.assertEqual(max(abs(v) for v in pt), 0.0)
        self.assertEqual(max(abs(v) for v in rl), 0.0)
        km, _, _, _, _ = G.parse_pose_keypoints(seq_mute)
        # Mouth stayed completely untouched when lip_prob=0 and breathing=0!
        np.testing.assert_allclose(km[:, 188:220], np.repeat(k0[None, 188:220], 64, axis=0), atol=1e-3)

        # 2. Chunk-exact determinism across start_frame split WITH animated probability curves!
        act_curve = [0.3 + 0.7 * (i / 79.0) for i in range(80)]
        bl_curve = [0.2 + 0.8 * (i / 79.0) for i in range(80)]
        full, bl_f, gx_f, y_f, p_f, r_f, _, _, _ = EAmb.run_ambient_face(
            base, preset="nervous", total_frames=80, fps=16.0, seed=123,
            blink_prob=bl_curve, activity_driver=act_curve, start_frame=0, make_preview=False,
        )
        part_a, bl_a, gx_a, y_a, p_a, r_a, _, _, _ = EAmb.run_ambient_face(
            base, preset="nervous", total_frames=40, fps=16.0, seed=123,
            blink_prob=bl_curve, activity_driver=act_curve, start_frame=0, make_preview=False,
        )
        part_b, bl_b, gx_b, y_b, p_b, r_b, _, _, _ = EAmb.run_ambient_face(
            base, preset="nervous", total_frames=40, fps=16.0, seed=123,
            blink_prob=bl_curve, activity_driver=act_curve, start_frame=40, make_preview=False,
        )
        kf, _, _, _, _ = G.parse_pose_keypoints(full)
        ka, _, _, _, _ = G.parse_pose_keypoints(part_a)
        kb, _, _, _, _ = G.parse_pose_keypoints(part_b)
        np.testing.assert_allclose(np.concatenate([ka, kb], axis=0), kf, atol=1e-4)
        np.testing.assert_allclose(bl_a + bl_b, bl_f, atol=1e-5)
        np.testing.assert_allclose(gx_a + gx_b, gx_f, atol=1e-5)
        np.testing.assert_allclose(y_a + y_b, y_f, atol=1e-5)
        np.testing.assert_allclose(p_a + p_b, p_f, atol=1e-5)
        np.testing.assert_allclose(r_a + r_b, r_f, atol=1e-5)

        # 3. Different seeds produce genuinely different takes
        _, bl_s2, _, y_s2, _, _, _, _, _ = EAmb.run_ambient_face(
            base, preset="nervous", total_frames=80, fps=16.0, seed=999,
            blink_prob=bl_curve, activity_driver=act_curve, start_frame=0, make_preview=False,
        )
        self.assertGreater(float(np.abs(np.array(y_s2) - np.array(y_f)).max()), 0.5)

        # 4. respect_existing_mouth attenuates lip presses on an open talking mouth + preserves metadata
        k_open, s_open = _make_synthetic_face(w=640, h=800, cx=320.0, cy=360.0, iod=140.0, mouth_open=0.95)
        fr_open = G.build_raw308_frame(k_open, s_open, 640, 800)
        fr_open["systms_tongue"] = {"out": 0.8, "up": 0.0, "viseme": "TH"}
        seq_guard, _, _, _, _, _, _, _, _ = EAmb.run_ambient_face(
            [fr_open], preset="angry_tense", total_frames=40, fps=16.0, seed=42,
            head_yaw_prob=0.0, head_pitch_prob=0.0, head_roll_prob=0.0,
            breathing=0.0, lip_prob=1.0, mood_bias=1.0,
            respect_existing_mouth=True, envelope_f0_lock=False, make_preview=False,
        )
        seq_noguard, _, _, _, _, _, _, _, _ = EAmb.run_ambient_face(
            [fr_open], preset="angry_tense", total_frames=40, fps=16.0, seed=42,
            head_yaw_prob=0.0, head_pitch_prob=0.0, head_roll_prob=0.0,
            breathing=0.0, lip_prob=1.0, mood_bias=1.0,
            respect_existing_mouth=False, envelope_f0_lock=False, make_preview=False,
        )
        kg, _, _, _, _ = G.parse_pose_keypoints(seq_guard)
        kn, _, _, _, _ = G.parse_pose_keypoints(seq_noguard)
        d_guard = float(np.abs(kg[:, 188:220] - k_open[None, 188:220]).mean())
        d_noguard = float(np.abs(kn[:, 188:220] - k_open[None, 188:220]).mean())
        self.assertLess(d_guard, d_noguard * 0.5)
        self.assertIn("systms_tongue", seq_guard[0])

        # 5. Optional depth_map integrates cleanly with 3D head rig
        yy, xx = np.mgrid[0:800, 0:640].astype(np.float32)
        dist = np.sqrt(((xx - 320.0) / 170.0) ** 2 + ((yy - 400.0) / 230.0) ** 2)
        dm = np.clip(0.85 - 0.55 * dist, 0.1, 0.95)
        dm_t = torch.from_numpy(np.stack([dm, dm, dm], axis=-1))[None]
        _, _, _, _, _, _, _, _, st_dm = EAmb.run_ambient_face(
            base, preset="natural_calm", total_frames=24, depth_map=dm_t, make_preview=False,
        )
        self.assertIn("depth_map(", st_dm["depth"])


class TestCameraMotion(unittest.TestCase):
    def test_all_presets_modes_bypass_and_beat_step_ladders(self):
        k0, s0 = _make_synthetic_face(w=640, h=800, cx=320.0, cy=250.0, iod=130.0)  # Upper-third rule-of-thirds portrait!
        base = [G.build_raw308_frame(k0, s0, 640, 800)]

        # 1. Exact bypass at mix=0
        base_16 = [G.build_raw308_frame(k0, s0, 640, 800) for _ in range(16)]
        byp, z0, px0, py0, r0, _, prev0, st0 = ECam.run_camera_motion(base_16, preset="handheld", mix=0.0)
        self.assertIs(byp, base_16)
        self.assertEqual(z0, [1.0] * 16)
        self.assertEqual(px0, [0.0] * 16)
        self.assertIsNone(prev0)
        self.assertIn("bypass", st0["mix"])

        # 2. Smoke-test all 13 presets (frame-0 lock, finite output, prompt hint, preview)
        for pname in ECam.CAMERA_PRESETS:
            seq, zc, pxc, pyc, rc, hint, prev, st = ECam.run_camera_motion(
                base, preset=pname, total_frames=48, fps=16.0, seed=42,
                envelope_f0_lock=True, make_preview=(pname == "handheld"),
            )
            self.assertEqual(len(seq), 48, pname)
            self.assertEqual(len(zc), 48, pname)
            self.assertTrue(bool(hint), pname)
            ko, _, _, _, _ = G.parse_pose_keypoints(seq)
            self.assertTrue(np.all(np.isfinite(ko)), pname)
            # Frame 0 matches input bit-exact (zero I2V start pop!)
            np.testing.assert_allclose(ko[0, 70:290], k0[70:290], atol=1e-4)
            self.assertAlmostEqual(zc[0], 1.0, places=5)
            # Subsequent frames genuinely move
            self.assertGreater(float(np.abs(ko[4:, 70:290] - k0[None, 70:290]).max()), 1.0, pname)
            if pname == "handheld":
                self.assertIsNotNone(prev)
                self.assertEqual(prev.ndim, 4)

        # 3. Smoke-test all 10 motion modes
        beats = [0.0] * 80
        for pk in (8, 16, 24, 32, 40, 48, 56, 64, 72):
            beats[pk - 1] = 0.45
            beats[pk] = 1.0
            beats[pk + 1] = 0.40
        for m_name in ECam.MOTION_MODES:
            seq_m, z_m, _, _, _, hint_m, _, _ = ECam.run_camera_motion(
                base, preset="custom", motion_mode=m_name, total_frames=80, cycle_frames=32.0,
                zoom_min=1.0, zoom_max=1.6, driver=beats, envelope_f0_lock=False, make_preview=False,
            )
            self.assertEqual(len(seq_m), 80, m_name)
            self.assertTrue(bool(hint_m), m_name)
            self.assertGreater(max(z_m) - min(z_m), 0.25, m_name)

        # 4. Beat-triggered step_in ladder: cycle_frames=32 vs cycle_frames=64 spread!
        _, z_32, _, _, _, _, _, _ = ECam.run_camera_motion(
            base, preset="custom", motion_mode="step_in", total_frames=80, cycle_frames=32.0,
            steps=0, zoom_min=1.0, zoom_max=1.6, step_snap_frames=0.0, overshoot=0.0,
            driver=beats, envelope_f0_lock=False, make_preview=False,
        )
        # Cycle 0 (beats at 8, 16, 24): climbs sharply in 3 steps to 1.6, then snaps back out to 1.0 at f32!
        self.assertAlmostEqual(z_32[4], 1.0, delta=0.01)
        self.assertGreater(z_32[8], 1.12)
        self.assertGreater(z_32[16], z_32[8] + 0.10)
        self.assertAlmostEqual(z_32[24], 1.6, delta=0.02)
        self.assertAlmostEqual(z_32[32], 1.0, delta=0.02)
        self.assertAlmostEqual(z_32[56], 1.6, delta=0.02)

        # With cycle_frames=64, the zoom climb spreads out across ALL 7 beats (8..56) before resetting at f64!
        _, z_64, _, _, _, _, _, _ = ECam.run_camera_motion(
            base, preset="custom", motion_mode="step_in", total_frames=80, cycle_frames=64.0,
            steps=0, zoom_min=1.0, zoom_max=1.6, step_snap_frames=0.0, overshoot=0.0,
            driver=beats, envelope_f0_lock=False, make_preview=False,
        )
        self.assertLess(z_64[24], 1.40)  # Still mid-climb at f24 because spread across 64f!
        self.assertAlmostEqual(z_64[56], 1.6, delta=0.02)
        self.assertAlmostEqual(z_64[64], 1.0, delta=0.02)

        # 5. step_out steps sharply outward from 1.6 -> 1.0 then snaps back in!
        _, z_out, _, _, _, _, _, _ = ECam.run_camera_motion(
            base, preset="custom", motion_mode="step_out", total_frames=80, cycle_frames=32.0,
            steps=0, zoom_min=1.0, zoom_max=1.6, step_snap_frames=0.0, overshoot=0.0,
            driver=beats, envelope_f0_lock=False, make_preview=False,
        )
        self.assertAlmostEqual(z_out[0], 1.6, delta=0.02)
        self.assertLess(z_out[8], z_out[0] - 0.10)
        self.assertAlmostEqual(z_out[24], 1.0, delta=0.02)
        self.assertAlmostEqual(z_out[32], 1.6, delta=0.02)

        # 6. step_ping_pong climbs IN during cycle 0 then steps back OUT during cycle 1!
        _, z_pp, _, _, _, _, _, _ = ECam.run_camera_motion(
            base, preset="custom", motion_mode="step_ping_pong", total_frames=80, cycle_frames=32.0,
            steps=0, zoom_min=1.0, zoom_max=1.6, step_snap_frames=0.0, overshoot=0.0,
            driver=beats, envelope_f0_lock=False, make_preview=False,
        )
        self.assertAlmostEqual(z_pp[24], 1.6, delta=0.02)
        self.assertLess(z_pp[32], z_pp[24] - 0.08)
        self.assertLess(z_pp[40], z_pp[32] - 0.08)
        self.assertAlmostEqual(z_pp[56], 1.0, delta=0.02)

    def test_chunk_parity_framing_anchor_dolly_and_fullbody_splines(self):
        k0, s0 = _make_synthetic_face(w=640, h=800, cx=320.0, cy=240.0, iod=130.0)
        base = [G.build_raw308_frame(k0, s0, 640, 800)]

        beats = [0.0] * 80
        for pk in (8, 16, 24, 32, 40, 48, 56, 64, 72):
            beats[pk] = 1.0

        # 1. Exact chunk parity across start_frame split WITH beat driver + handheld shake + impact shake!
        full, zf, pxf, pyf, rf, _, _, _ = ECam.run_camera_motion(
            base, preset="beat_step_zoom_in", total_frames=80, cycle_frames=32.0,
            shake_amount=0.35, driver=beats, seed=77, start_frame=0, make_preview=False,
        )
        pa, za, pxa, pya, ra, _, _, _ = ECam.run_camera_motion(
            base, preset="beat_step_zoom_in", total_frames=40, cycle_frames=32.0,
            shake_amount=0.35, driver=beats, seed=77, start_frame=0, make_preview=False,
        )
        pb, zb, pxb, pyb, rb, _, _, _ = ECam.run_camera_motion(
            base, preset="beat_step_zoom_in", total_frames=40, cycle_frames=32.0,
            shake_amount=0.35, driver=beats, seed=77, start_frame=40, make_preview=False,
        )
        kf, _, _, _, _ = G.parse_pose_keypoints(full)
        ka, _, _, _, _ = G.parse_pose_keypoints(pa)
        kb, _, _, _, _ = G.parse_pose_keypoints(pb)
        np.testing.assert_allclose(np.concatenate([ka, kb], axis=0), kf, atol=1e-4)
        np.testing.assert_allclose(za + zb, zf, atol=1e-5)
        np.testing.assert_allclose(pxa + pxb, pxf, atol=1e-5)
        np.testing.assert_allclose(pya + pyb, pyf, atol=1e-5)
        np.testing.assert_allclose(ra + rb, rf, atol=1e-5)

        # 2. face_center anchor keeps an upper-third portrait's eyes centered on a 2.0x zoom (vs frame_center pushing eyes near top edge!)
        seq_fc, _, _, _, _, _, _, _ = ECam.run_camera_motion(
            base, preset="custom", motion_mode="push_in", total_frames=8, cycle_frames=4.0,
            zoom_min=2.0, zoom_max=2.0, anchor_mode="face_center", envelope_f0_lock=False, make_preview=False,
        )
        seq_fr, _, _, _, _, _, _, _ = ECam.run_camera_motion(
            base, preset="custom", motion_mode="push_in", total_frames=8, cycle_frames=4.0,
            zoom_min=2.0, zoom_max=2.0, anchor_mode="frame_center", envelope_f0_lock=False, make_preview=False,
        )
        k_fc, _, _, _, _ = G.parse_pose_keypoints(seq_fc)
        k_fr, _, _, _, _ = G.parse_pose_keypoints(seq_fr)
        # Eye midpoint (272 & 281): frame_center pushes y=240 up to y=80, whereas face_center keeps eyes cleanly near y~218!
        eye_y_fc = 0.5 * float(k_fc[4, 272, 1] + k_fc[4, 281, 1])
        eye_y_fr = 0.5 * float(k_fr[4, 272, 1] + k_fr[4, 281, 1])
        self.assertGreater(eye_y_fc, 190.0)
        self.assertLess(eye_y_fr, 100.0)

        # 3. 2.5D dolly_perspective expands proud nose tip relatively more than recessed ears compared to flat zoom!
        seq_flat, _, _, _, _, _, _, _ = ECam.run_camera_motion(
            base, preset="custom", motion_mode="push_in", total_frames=4, cycle_frames=2.0,
            zoom_min=1.6, zoom_max=1.6, dolly_perspective=0.0, envelope_f0_lock=False, make_preview=False,
        )
        seq_vert, _, _, _, _, _, _, _ = ECam.run_camera_motion(
            base, preset="custom", motion_mode="push_in", total_frames=4, cycle_frames=2.0,
            zoom_min=1.6, zoom_max=1.6, dolly_perspective=0.85, envelope_f0_lock=False, make_preview=False,
        )
        k_fl, _, _, _, _ = G.parse_pose_keypoints(seq_flat)
        k_vt, _, _, _, _ = G.parse_pose_keypoints(seq_vert)
        # Ear span shrinks slightly relative to flat zoom while nose bridge stretches outward
        ear_span_fl = abs(float(k_fl[2, 225, 0] - k_fl[2, 251, 0]))
        ear_span_vt = abs(float(k_vt[2, 225, 0] - k_vt[2, 251, 0]))
        self.assertLess(ear_span_vt, ear_span_fl - 4.0)

        # 4. preset_use_custom_ranges keeps handheld shake while applying user zoom_max=1.8!
        _, z_cust, _, _, _, _, _, _ = ECam.run_camera_motion(
            base, preset="handheld", total_frames=64, zoom_min=1.0, zoom_max=1.8,
            preset_use_custom_ranges=True, make_preview=False,
        )
        self.assertGreater(max(z_cust), 1.45)

        # 5. Full-body pose with systms_tongue metadata transforms cleanly around body_center!
        kb0, sb0 = _make_synthetic_body()
        body_fr = G.build_raw308_frame(kb0, sb0, 512, 704)
        body_fr["systms_tongue"] = {"out": 0.9, "up": 0.0, "viseme": "TH"}
        cam_body, _, _, _, _, _, _, _ = ECam.run_camera_motion(
            [body_fr], preset="custom", motion_mode="push_in", total_frames=4, cycle_frames=2.0,
            zoom_min=1.5, zoom_max=1.5, anchor_mode="body_center", envelope_f0_lock=False, make_preview=False,
        )
        self.assertIn("systms_tongue", cam_body[2])
        k_cb, _, _, _, _ = G.parse_pose_keypoints(cam_body)
        orig_sh = float(np.linalg.norm(kb0[5] - kb0[6]))
        new_sh = float(np.linalg.norm(k_cb[2, 5] - k_cb[2, 6]))
        self.assertAlmostEqual(new_sh / max(1e-3, orig_sh), 1.5, delta=0.03)


class TestLipsyncLLMPipeline(unittest.TestCase):
    def test_brief_audio_slicing_and_draft_modes(self):
        sr = 16000
        dur_s = 6.0
        t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
        mono = np.zeros_like(t)
        # Speech burst 1 at 2.40..2.90s and burst 2 (ad-lib) at 3.50..3.90s
        m1 = (t >= 2.40) & (t <= 2.90)
        m2 = (t >= 3.50) & (t <= 3.90)
        mono[m1] = 0.65 * np.sin(2.0 * np.pi * 800.0 * t[m1])
        mono[m2] = 0.80 * np.sin(2.0 * np.pi * 900.0 * t[m2])
        # Stereo [1, 2, N]
        stereo = np.stack([mono, mono * 0.9], axis=0)[None, ...]
        audio = {"waveform": torch.from_numpy(stereo), "sample_rate": sr}

        # 1. energy_anchors_only slices cleanly to [2.0s .. 4.5s] (60f @ 24fps)
        clip, prompt, djson, prev, st = ELip.build_lipsync_llm_brief(
            audio=audio,
            fps=24.0,
            total_frames=60,
            audio_offset_sec=2.0,
            draft_mode="energy_anchors_only",
            user_instructions="Only the main rapper should trigger movement; ignore ad-libs.",
            lyrics="bad boi selecta",
        )
        self.assertEqual(tuple(clip["waveform"].shape), (1, 2, int(round(2.5 * sr))))
        self.assertEqual(clip["sample_rate"], sr)
        self.assertEqual(prev.ndim, 4)
        self.assertEqual(st["bursts"], 2)
        self.assertIn("Only the main rapper should trigger movement", prompt)
        self.assertIn("bad boi selecta", prompt)
        self.assertIn("speech_bursts", djson)
        self.assertNotIn("wav2vec_draft", djson)

        # Verify burst timestamps are clip-relative (0.00s == 2.0s of source audio!)
        import json as _json
        payload = _json.loads(djson)
        b0, b1 = payload["speech_bursts"][0], payload["speech_bursts"][1]
        self.assertAlmostEqual(b0["t0"], 0.40, delta=0.06)
        self.assertAlmostEqual(b0["t1"], 0.90, delta=0.06)
        self.assertAlmostEqual(b1["t0"], 1.50, delta=0.06)
        self.assertAlmostEqual(b1["t1"], 1.90, delta=0.06)

        # 2. wav2vec_and_energy (using offline acoustic_formant draft_engine for CPU unit test)
        _, prompt_w, djson_w, prev_w, st_w = ELip.build_lipsync_llm_brief(
            audio=audio, fps=24.0, total_frames=60, audio_offset_sec=2.0,
            draft_mode="wav2vec_and_energy", draft_engine="acoustic_formant",
        )
        self.assertIn("wav2vec_draft", djson_w)
        self.assertGreater(st_w["draft_events"], 0)
        self.assertEqual(prev_w.ndim, 4)

        # 3. audio_only skips acoustic anchors completely
        _, prompt_a, djson_a, prev_a, st_a = ELip.build_lipsync_llm_brief(
            audio=audio, fps=24.0, total_frames=60, audio_offset_sec=2.0,
            draft_mode="audio_only", user_instructions="Only lead vocal.",
        )
        self.assertNotIn("speech_bursts", djson_a)
        self.assertIn("Only lead vocal.", prompt_a)
        self.assertEqual(st_a["bursts"], 0)
        self.assertEqual(prev_a.ndim, 4)

    def test_tolerant_json_parser_and_aliases(self):
        # Markdown fenced JSON with prose, trailing comma, ARPAbet/IPA aliases, bare viseme list, and ignored ad-lib
        messy_llm_reply = """Here is the corrected viseme timeline:
```json
{
  "words": [
    {
      "w": "pressure",
      "t0": 0.20,
      "t1": 0.62,
      "e": 0.95,
      "seq": [
        ["P", 0.20, 0.27],
        ["R", 0.27, 0.35],
        ["EH", 0.35, 0.45],
        ["CH", 0.45, 0.54],
        ["OH", 0.54, 0.62],
      ]
    },
    {
      "w": "the",
      "t0": 0.70,
      "t1": 0.90,
      "seq": ["θ", "EH"]
    }
  ],
  "ignored": [
    {"w": "skrrt (ad-lib)", "t0": 1.20, "t1": 1.60}
  ],
}
```
Hope this helps!"""
        parsed = ELip.parse_viseme_json(messy_llm_reply, clip_dur_s=2.0)
        vis_seq = [e["vis"] for e in parsed["events"]]
        self.assertEqual(vis_seq, ["MBP", "OH", "EH", "SH", "OH", "TH", "EH"])
        self.assertEqual(len(parsed["ignored"]), 1)
        self.assertAlmostEqual(parsed["ignored"][0][0], 1.20, places=3)

        # Flat list schema works too
        flat_parsed = ELip.parse_viseme_json('[{"v": "AA", "start": 0.1, "end": 0.3}, {"v": "F", "start": 0.3, "end": 0.4}]', 2.0)
        self.assertEqual([e["vis"] for e in flat_parsed["events"]], ["AA", "FV"])

        # Unparseable text raises ValueError clearly
        with self.assertRaises(ValueError):
            ELip.parse_viseme_json("Sorry, I could not hear the audio.", 2.0)

    def test_llm_lipsync_adlib_muting_forced_align_and_offset_parity(self):
        sr = 16000
        dur_s = 2.5
        t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
        wf = np.zeros_like(t)
        # Main vocal burst strictly at 0.50..0.95s
        m_main = (t >= 0.50) & (t <= 0.95)
        wf[m_main] = 0.65 * np.sin(2.0 * np.pi * 850.0 * t[m_main]) + 0.30 * np.sin(2.0 * np.pi * 1550.0 * t[m_main])
        # Loud ad-lib burst at 1.55..1.95s (must stay DEAD SHUT because Gemini omitted it / put it in ignored!)
        m_adlib = (t >= 1.55) & (t <= 1.95)
        wf[m_adlib] = 0.95 * np.sin(2.0 * np.pi * 850.0 * t[m_adlib]) + 0.40 * np.sin(2.0 * np.pi * 1600.0 * t[m_adlib])
        audio = {"waveform": torch.from_numpy(wf)[None, None, :], "sample_rate": sr}

        tk, ts = _make_synthetic_face(w=640, h=640, cx=320, cy=300, iod=140)
        base = [G.build_raw308_frame(tk, ts, 640, 640)]

        # Simulate Gemini timestamps drifted +100ms LATE (0.60..1.05s instead of actual 0.50..0.95s)
        llm_json = """{
          "words": [
            {
              "w": "bath",
              "t0": 0.60,
              "t1": 1.05,
              "e": 1.0,
              "seq": [
                ["MBP", 0.60, 0.68],
                ["AA",  0.68, 0.92],
                ["TH",  0.92, 1.05]
              ]
            }
          ],
          "ignored": [
            {"w": "yeah (ad-lib)", "t0": 1.50, "t1": 2.00}
          ]
        }"""

        # 1. trust_llm mode
        seq_t, eng_t, jaw_t, tout_t, _, script_t, prev_t, st_t = ELip.run_voice_lipsync(
            base, audio, fps=24.0, total_frames=60, engine="acoustic_formant",
            lead_frames=0.0, coarticulation=0.0, viseme_json=llm_json, llm_timing_mode="trust_llm",
        )
        self.assertEqual(st_t["engine"], "llm+trust_llm")
        self.assertEqual(st_t["ignored"], 1)
        self.assertIn("[ignored: 1]", script_t)
        self.assertGreater(max(jaw_t), 0.35)
        self.assertGreater(max(tout_t), 0.50)

        # Ad-lib region (1.55..1.95s -> frames 38..46 @ 24fps) must be 100% muted REST!
        kt, _, _, _, _ = G.parse_pose_keypoints(seq_t)
        for fi in range(38, 47):
            self.assertEqual(eng_t[fi], 0.0, f"ad-lib leaked speech_energy at f{fi}")
            self.assertEqual(jaw_t[fi], 0.0, f"ad-lib leaked jaw_open at f{fi}")
            np.testing.assert_allclose(kt[fi, 188:220], tk[188:220], atol=1e-4)

        # 2. forced_align mode snaps the +100ms-late LLM timestamps back onto the real 0.50..0.95s burst
        #    while STILL keeping the ad-lib region 100% muted!
        seq_a, eng_a, jaw_a, tout_a, _, _, _, st_a = ELip.run_voice_lipsync(
            base, audio, fps=24.0, total_frames=60, engine="acoustic_formant",
            lead_frames=0.0, coarticulation=0.0, viseme_json=llm_json,
            llm_timing_mode="forced_align", llm_align_window_ms=160.0,
        )
        self.assertEqual(st_a["engine"], "llm+forced_align")
        self.assertGreater(max(jaw_a), 0.35)
        self.assertGreater(max(tout_a), 0.50)
        # Ad-lib stays strictly shut even under forced_align!
        for fi in range(38, 47):
            self.assertEqual(eng_a[fi], 0.0)
            self.assertEqual(jaw_a[fi], 0.0)
        # Center of mass of jaw opening shifted EARLIER toward the real 0.50..0.95s audio burst!
        fr_idx = np.arange(60, dtype=np.float64)
        com_trust = float(np.sum(fr_idx * np.array(jaw_t)) / max(1e-6, np.sum(jaw_t)))
        com_align = float(np.sum(fr_idx * np.array(jaw_a)) / max(1e-6, np.sum(jaw_a)))
        self.assertLess(com_align, com_trust - 0.5)

        # 3. Offset parity: full audio with 1.0s leading silence + audio_offset_sec=1.0 matches pre-sliced audio
        #    (tiny ~2e-4 amplitude delta comes only from the 0.75s pre-roll buffer in 96th-pct RMS normalization)
        pad_wf = np.concatenate([np.zeros(sr, dtype=np.float32), wf])
        audio_off = {"waveform": torch.from_numpy(pad_wf)[None, None, :], "sample_rate": sr}
        _, eng_off, jaw_off, _, _, _, _, _ = ELip.run_voice_lipsync(
            base, audio_off, fps=24.0, total_frames=60, engine="acoustic_formant",
            lead_frames=0.0, coarticulation=0.0, audio_offset_sec=1.0,
            viseme_json=llm_json, llm_timing_mode="trust_llm",
        )
        np.testing.assert_allclose(jaw_off, jaw_t, atol=2e-3)
        np.testing.assert_allclose(eng_off, eng_t, atol=2e-3)


if __name__ == "__main__":
    unittest.main()
