"""SYSTMS-POSE ComfyUI V3 schema & convention verification tests.
Skipped cleanly in plain Python outside ComfyUI; runs fully under ComfyUI's Python venv."""
from __future__ import annotations

import asyncio
import importlib.util
import inspect
import sys
import unittest
from pathlib import Path

PACK_ROOT = Path(__file__).resolve().parent.parent


def _has_comfy_api() -> bool:
    try:
        import comfy_api.latest  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(_has_comfy_api(), "comfy_api.latest not on sys.path (run under ComfyUI Python)")
class TestComfyV3Conventions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pkg_name = "systms_pose_v3_test"
        if pkg_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                pkg_name,
                PACK_ROOT / "__init__.py",
                submodule_search_locations=[str(PACK_ROOT)],
            )
            mod = importlib.util.module_from_spec(spec)
            sys.modules[pkg_name] = mod
            spec.loader.exec_module(mod)
        cls.mod = sys.modules[pkg_name]
        ext = asyncio.run(cls.mod.comfy_entrypoint())
        cls.nodes = asyncio.run(ext.get_node_list())

    def test_no_load_errors_and_all_13_nodes_registered(self):
        self.assertEqual(self.mod.LOAD_ERRORS, {})
        self.assertEqual(len(self.nodes), 13)

    def test_v010_published_backward_compatibility(self):
        """Ensure all 9 published v0.1.0 nodes keep exact node IDs, output order,
        and leading widget positional order so saved v0.1.0 workflows load without shift."""
        by_id = {n.GET_SCHEMA().node_id: n for n in self.nodes}
        expected_v010_widgets = {
            "SystmsPoseFaceBank": ["crop_mode", "pupil_mode", "score_floor"],
            "SystmsPoseFaceMorph": [
                "total_frames", "include_target_as_first", "loop_mode", "ease", "hold_ratio",
                "speed", "adapt_mode", "expression_strength", "size_mode", "overshoot",
                "feature_lag_frames", "keep_ref_roll", "width", "height", "face_scale",
                "offset_x", "offset_y", "key_timing", "phase_mode", "start_frame", "custom_ease_curve",
            ],
            "SystmsPoseFaceMixer": [
                "total_frames", "blend_mode", "region_routes", "adapt_mode", "size_mode",
                "width", "height", "response_smooth", "start_frame",
            ],
            "SystmsPoseFaceRig": [
                "total_frames", "brow_l_lift", "brow_r_lift", "brow_furrow", "brow_wave",
                "eye_l_open", "eye_r_open", "eye_squint", "gaze_x", "gaze_y",
                "mouth_open", "mouth_smile", "mouth_pucker", "mouth_shift_x", "lip_sneer",
                "nose_scrunch", "ear_wiggle", "symmetry_lock", "intensity",
                "response_smooth", "timing_offset_frames", "mix", "start_frame",
            ],
            "SystmsPoseFaceFX": [
                "motion", "total_frames", "direction", "playback", "cycle_frames", "bpm",
                "beats_per_cycle", "fps", "amplitude", "secondary", "phase_offset",
                "wave_cycles", "envelope_f0_lock", "mix", "start_frame",
            ],
            "SystmsPoseAttachHead": [
                "mode", "groove_style", "groove_yaw_deg", "groove_pitch_deg", "groove_roll_deg",
                "yaw_deg", "pitch_deg", "roll_deg", "bob_x", "bob_y",
                "roll_strength", "yaw_pitch_strength", "translation_strength", "scale_strength",
                "length_match", "smoothing", "depth_strength", "invert_depth",
                "reconstruct_hidden_ear", "hide_occluded_ear", "mix", "start_frame",
            ],
            "SystmsPoseMusicBands": [
                "fps", "frames", "envelope_mode", "lead_frames", "punch", "threshold",
                "audio_offset_sec", "attack_frames", "release_frames", "start_frame",
            ],
            "SystmsPoseCurveShaper": [
                "mode", "strength", "bias", "smooth", "gamma",
                "timing_offset_frames", "trigger_threshold", "seed",
            ],
            "SystmsPoseDrawSapiens2": [
                "draw_region", "point_radius", "scale_radius_to_res",
                "score_threshold", "pupil_mode", "bg_opacity",
            ],
        }
        widget_types = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "CURVE"}
        for nid, prefix_widgets in expected_v010_widgets.items():
            self.assertIn(nid, by_id, f"Missing published node {nid}")
            v1 = by_id[nid].GET_NODE_INFO_V1()
            actual_widgets = []
            for bucket in ("required", "optional"):
                for k, spec in v1["input"].get(bucket, {}).items():
                    typ = spec[0]
                    opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                    if (isinstance(typ, list) or typ in widget_types) and not opts.get("forceInput", False):
                        actual_widgets.append(k)
            self.assertEqual(
                actual_widgets[:len(prefix_widgets)],
                prefix_widgets,
                f"{nid} shifted v0.1.0 widgets: got {actual_widgets}",
            )

    def test_schema_inputs_match_execute_signature(self):
        for node_cls in self.nodes:
            schema = node_cls.GET_SCHEMA()
            schema_ids = {inp.id for inp in schema.inputs}
            exec_params = set(inspect.signature(node_cls.execute).parameters)
            self.assertEqual(
                schema_ids,
                exec_params,
                f"{schema.node_id} schema/execute mismatch: diff={schema_ids ^ exec_params}",
            )

    def test_systms_schema_conventions(self):
        for node_cls in self.nodes:
            schema = node_cls.GET_SCHEMA()
            self.assertTrue(schema.node_id.startswith("SystmsPose"), schema.node_id)
            self.assertTrue(schema.display_name.startswith("SYSTMS-POSE · "), schema.display_name)
            self.assertTrue(schema.category.startswith("SYSTMS-POSE/"), schema.category)
            self.assertTrue(bool(schema.description), schema.node_id)
            self.assertTrue(len(schema.search_aliases) >= 3, schema.node_id)
            # Last output must always be diagnostic 'info' STRING
            self.assertEqual(schema.outputs[-1].display_name, "info", schema.node_id)
            self.assertEqual(schema.outputs[-1].io_type, "STRING", schema.node_id)
            # Every top-level input & output must have a tooltip
            for inp in schema.inputs:
                self.assertTrue(bool(inp.tooltip), f"{schema.node_id}.{inp.id} missing tooltip")
            for out in schema.outputs:
                self.assertTrue(bool(out.tooltip), f"{schema.node_id}.{out.display_name} missing tooltip")
            # V1 compatibility info serialization succeeds cleanly
            v1_info = node_cls.GET_NODE_INFO_V1()
            self.assertEqual(v1_info["name"], schema.node_id)

    def test_nodes_2_0_advanced_inputs_defined(self):
        """Verify every node exposes a clean primary UI with secondary parameters marked advanced=True."""
        for node_cls in self.nodes:
            schema = node_cls.GET_SCHEMA()
            adv_count = sum(1 for inp in schema.inputs if getattr(inp, "advanced", False))
            self.assertGreaterEqual(adv_count, 1, f"{schema.node_id} should mark secondary inputs advanced=True")

    def test_no_frontend_migrate_widgets_values_shift(self):
        """Regression guard for ComfyUI frontend migrateWidgetsValues bug:
        Any INT input named 'seed'/'noise_seed' must explicitly set control_after_generate,
        otherwise combining it with a forceInput socket makes len(widgets) == len(o) and
        causes ComfyUI to drop widgets_values[0] (shifting fields into NaN) on duplicate/reload."""
        widget_types = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "CURVE"}
        for node_cls in self.nodes:
            v1 = node_cls.GET_NODE_INFO_V1()
            inputs = {}
            for bucket in ("required", "optional"):
                for k, spec in v1["input"].get(bucket, {}).items():
                    inputs[k] = spec
            n_widgets = 0
            o = []
            for name, spec in inputs.items():
                typ = spec[0]
                opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                force_in = bool(opts.get("forceInput", False))
                is_widget = isinstance(typ, list) or typ in widget_types
                cag_schema = opts.get("control_after_generate", None)
                if name in ("seed", "noise_seed") and typ == "INT" and not force_in:
                    self.assertIsNotNone(
                        cag_schema,
                        f"{v1['name']}.{name} must explicitly declare control_after_generate",
                    )
                cag_actual = cag_schema if cag_schema is not None else (
                    name in ("seed", "noise_seed") and typ == "INT" and not force_in
                )
                if is_widget and not force_in:
                    n_widgets += 1
                    if cag_actual:
                        n_widgets += 1
                if (is_widget and not force_in) or force_in:
                    if cag_schema:
                        o.extend([force_in, False])
                    else:
                        o.append(force_in)
            if True in o:
                self.assertNotEqual(
                    n_widgets,
                    len(o),
                    f"{v1['name']} triggers ComfyUI migrateWidgetsValues shift (widgets={n_widgets}, o={len(o)})",
                )


if __name__ == "__main__":
    unittest.main()
