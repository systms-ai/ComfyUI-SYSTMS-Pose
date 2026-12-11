"""SYSTMS-POSE nodes_motion -- Attach Head Motion (depth-guided 3D head rig, hidden-ear reveal,
driving video POSE_KEYPOINT transfer, 1-wire musical groove rotation) and Camera Motion
(independent virtual camera zoom/pan/roll, beat-stepped zoom ladders, handheld presets; Nodes 2.0 / V3)."""
from __future__ import annotations

from typing import Any

from comfy_api.latest import io

from . import engine_camera_motion as ECam
from . import engine_head_motion as EHead
from .core import widgets as Wg

CATEGORY = "SYSTMS-POSE/Motion"


def _anim_float(
    id: str,
    default: float,
    lo: float,
    hi: float,
    step: float,
    tooltip: str,
    *,
    advanced: bool = False,
    slider: bool = False,
) -> io.Float.Input:
    kwargs: dict[str, Any] = dict(
        default=float(default),
        min=float(lo),
        max=float(hi),
        step=float(step),
        tooltip=Wg.ANIM_TIP + tooltip,
    )
    if advanced:
        kwargs["advanced"] = True
    if slider:
        kwargs["display_mode"] = io.NumberDisplay.slider
    return io.Float.Input(id, **kwargs)


class SystmsPoseAttachHead(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SystmsPoseAttachHead",
            display_name="SYSTMS-POSE · Attach Head Motion",
            category=CATEGORY,
            description=(
                "Adds 3D skull-pivot head rotation (yaw, pitch, roll), translation, and foreshortening-free "
                "scale from a driving pose video, a 1-wire music groove_driver, or explicit degree curves. "
                "Optionally uses a depth_map of your portrait for subject-accurate 3D relief and reconstructs "
                "hidden ears so they emerge cleanly during head turns."
            ),
            search_aliases=Wg.pose_aliases(
                "head", "rotation", "yaw", "pitch", "roll", "attach", "video", "nod", "bob",
                "depth", "3d", "ear", "groove", "music",
            ),
            inputs=[
                io.Custom(Wg.POSE_KEYPOINT).Input(
                    "face_pose",
                    tooltip="Sapiens2 raw_308 pose stream (single-frame poses expand automatically to match driving_pose or connected curves).",
                ),
                io.Combo.Input(
                    "mode",
                    options=list(EHead.HEAD_MODES),
                    default="relative_to_frame0",
                    tooltip="relative_to_frame0 transfers only motion deltas from frame 0 (no start pop on I2V); absolute_match copies the driving pose's exact angle and position.",
                ),
                # 1-Wire Musical 3D Head Groove
                io.Combo.Input(
                    "groove_style",
                    options=list(EHead.GROOVE_STYLES),
                    default="nod_and_sway",
                    tooltip="How optional groove_driver rotates the head: nod_and_sway swings yaw/roll side-to-side while nodding pitch on every beat; bipolar_swing, bipolar_alternate, or direct.",
                ),
                io.Float.Input("groove_yaw_deg", default=12.0, min=-45.0, max=45.0, step=0.5, tooltip="Max head yaw angle (degrees) driven by groove_driver."),
                io.Float.Input("groove_pitch_deg", default=6.0, min=-35.0, max=35.0, step=0.5, tooltip="Max head pitch nod angle (degrees) driven by groove_driver."),
                io.Float.Input("groove_roll_deg", default=6.0, min=-45.0, max=45.0, step=0.5, tooltip="Max head tilt roll angle (degrees) driven by groove_driver."),
                # Direct per-axis degree & bob controls
                _anim_float("yaw_deg", 0.0, -55.0, 55.0, 0.5, "Additive 3D head yaw in degrees (+ turns face toward viewer's right). Use Curve Shaper with strength 10..25 to feed music curves here."),
                _anim_float("pitch_deg", 0.0, -45.0, 45.0, 0.5, "Additive 3D head pitch in degrees (+ nods chin down)."),
                _anim_float("roll_deg", 0.0, -60.0, 60.0, 0.5, "Additive head roll tilt in degrees."),
                _anim_float("bob_x", 0.0, -2.0, 2.0, 0.02, "Additive horizontal head sway."),
                _anim_float("bob_y", 0.0, -2.0, 2.0, 0.02, "Additive vertical head bob."),
                # Advanced controls (driving weights, 3D depth tuning, ear reveal, mix)
                _anim_float("roll_strength", 1.0, 0.0, 2.5, 0.05, "Scale factor on driving video head roll.", advanced=True),
                _anim_float("yaw_pitch_strength", 1.0, 0.0, 2.5, 0.05, "Scale factor on driving video 3D head yaw and pitch.", advanced=True),
                _anim_float("translation_strength", 0.75, 0.0, 2.5, 0.05, "Scale factor on driving video XY head translation.", advanced=True),
                _anim_float("scale_strength", 0.50, 0.0, 2.5, 0.05, "Scale factor on foreshortening-compensated driving head distance scale.", advanced=True),
                io.Combo.Input(
                    "length_match",
                    options=list(EHead.LENGTH_MATCHES),
                    default="loop",
                    advanced=True,
                    tooltip="How to match driving_pose when its frame count differs from face_pose.",
                ),
                io.Float.Input(
                    "smoothing",
                    default=0.35,
                    min=0.0,
                    max=0.95,
                    step=0.02,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Temporal smoothing on the driving head trajectory to reduce video jitter.",
                ),
                io.Float.Input(
                    "depth_strength",
                    default=1.0,
                    min=0.0,
                    max=2.5,
                    step=0.05,
                    advanced=True,
                    tooltip="3D facial depth multiplier (0 = flat card, 1.0 = natural 3D relief, >1.0 = stronger parallax).",
                ),
                io.Boolean.Input(
                    "invert_depth",
                    default=False,
                    advanced=True,
                    tooltip="Enable if your depth_map uses black=near instead of white=near (Depth Anything uses white=near, so leave off).",
                ),
                io.Boolean.Input(
                    "reconstruct_hidden_ear",
                    default=True,
                    advanced=True,
                    tooltip="Mirrors the visible ear in 3D skull space when the input portrait is turned, so the hidden ear emerges naturally when turning the other way.",
                ),
                io.Boolean.Input(
                    "hide_occluded_ear",
                    default=True,
                    advanced=True,
                    tooltip="Smoothly fades out the far ear behind the cheek on strong yaw turns (>15 deg).",
                ),
                _anim_float("mix", 1.0, 0.0, 1.0, 0.02, "Blends head motion with face_pose (0 = exact bypass).", advanced=True, slider=True),
                io.Int.Input("start_frame", default=0, min=0, max=1000000, step=1, advanced=True, tooltip="Starting frame offset for chunked renders."),
                # Optional external inputs
                io.Custom(Wg.POSE_KEYPOINT).Input(
                    "driving_pose",
                    optional=True,
                    tooltip="Optional driving video POSE_KEYPOINT (Sapiens2 raw_308 or OpenPose/DWPose) supplying head rotation and position.",
                ),
                io.Image.Input(
                    "depth_map",
                    optional=True,
                    tooltip="Optional depth map IMAGE of the target portrait (e.g. Depth Anything, MoGe-2, or Sapiens2) for subject-accurate 3D depth during head turns.",
                ),
                io.Float.Input(
                    "groove_driver",
                    optional=True,
                    force_input=True,
                    tooltip="Optional 0..1 music/beat FLOAT curve (e.g. beat_pulse or kick_sub from Music Band Drivers) for instant 1-wire 3D musical head rotation.",
                ),
            ],
            outputs=[
                io.Custom(Wg.POSE_KEYPOINT).Output(display_name="keypoints", tooltip="3D head-motion-driven raw_308 pose sequence."),
                io.Float.Output(display_name="yaw_out", tooltip="Per-frame head yaw curve (degrees)."),
                io.Float.Output(display_name="pitch_out", tooltip="Per-frame head pitch curve (degrees)."),
                io.Float.Output(display_name="roll_out", tooltip="Per-frame head roll curve (degrees)."),
                io.String.Output(display_name="info", tooltip="Summary of frame count, driving source, depth mode, synthesized ear, and angle ranges."),
            ],
        )

    @classmethod
    @Wg.node_entry("SYSTMS-POSE · Attach Head Motion")
    def execute(
        cls,
        face_pose,
        mode: str = "relative_to_frame0",
        groove_style: str = "nod_and_sway",
        groove_yaw_deg: float = 12.0,
        groove_pitch_deg: float = 6.0,
        groove_roll_deg: float = 6.0,
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        bob_x=0.0,
        bob_y=0.0,
        roll_strength=1.0,
        yaw_pitch_strength=1.0,
        translation_strength=0.75,
        scale_strength=0.50,
        length_match: str = "loop",
        smoothing: float = 0.35,
        depth_strength: float = 1.0,
        invert_depth: bool = False,
        reconstruct_hidden_ear: bool = True,
        hide_occluded_ear: bool = True,
        mix=1.0,
        start_frame: int = 0,
        driving_pose=None,
        depth_map=None,
        groove_driver=None,
    ) -> io.NodeOutput:
        seq, y_out, p_out, r_out, st = EHead.run_attach_head_motion(
            face_pose=face_pose,
            driving_pose=driving_pose,
            depth_map=depth_map,
            depth_strength=depth_strength,
            invert_depth=invert_depth,
            reconstruct_hidden_ear=reconstruct_hidden_ear,
            mode=mode,
            roll_strength=roll_strength,
            yaw_pitch_strength=yaw_pitch_strength,
            translation_strength=translation_strength,
            scale_strength=scale_strength,
            length_match=length_match,
            smoothing=smoothing,
            groove_driver=groove_driver,
            groove_style=groove_style,
            groove_yaw_deg=groove_yaw_deg,
            groove_pitch_deg=groove_pitch_deg,
            groove_roll_deg=groove_roll_deg,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            roll_deg=roll_deg,
            bob_x=bob_x,
            bob_y=bob_y,
            hide_occluded_ear=hide_occluded_ear,
            mix=mix,
            start_frame=start_frame,
        )
        info = Wg.info_string(
            "attach_head",
            [
                ("frames", st["frames"]),
                ("canvas", st["canvas"]),
                ("driving", st.get("driving")),
                ("depth", st.get("depth")),
                ("ear_synth", st.get("ear_synth")),
                ("groove", st.get("groove")),
                ("yaw", st.get("yaw_range")),
                ("pitch", st.get("pitch_range")),
                ("roll", st.get("roll_range")),
                ("mix", st["mix"]),
                ("warn", "; ".join(st["warnings"]) if st["warnings"] else None),
            ],
        )
        return io.NodeOutput(seq, y_out, p_out, r_out, info)


# ============================================================================== 2. Camera Motion
class SystmsPoseCameraMotion(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SystmsPoseCameraMotion",
            display_name="SYSTMS-POSE · Camera Motion",
            category=CATEGORY,
            description=(
                "Adds independent virtual camera movement (zoom, pan X/Y, Dutch roll, handheld shake, "
                "and optional 2.5D dolly perspective) on top of any face or full-body Sapiens2 pose sequence "
                "without coupling to head rotation. Move smoothly between min/max via bounce, beat-triggered "
                "sharp stepped zoom ladders (step_in / step_out / step_ping_pong spread over cycle_frames), "
                "punch hits, whip cuts, push-in/pull-out, or 13 cinematography presets including handheld."
            ),
            search_aliases=Wg.pose_aliases(
                "camera", "zoom", "pan", "roll", "dutch", "handheld", "shake", "dolly",
                "step", "beat", "punch", "whip", "vertigo", "push", "pull", "framing", "gimbal",
            ),
            inputs=[
                io.Custom(Wg.POSE_KEYPOINT).Input(
                    "pose",
                    tooltip="Sapiens2 raw_308 pose sequence (face-only or full-body; single-frame poses expand automatically to match total_frames or driver).",
                ),
                io.Combo.Input(
                    "preset",
                    options=list(ECam.CAMERA_PRESETS),
                    default="custom",
                    tooltip=(
                        "Choose 'custom' to use motion_mode and zoom/pan/roll min-max directly, or pick a curated camera style "
                        "(handheld, handheld_intense, beat_step_zoom_in/out/ping_pong, beat_punch_zoom, cinematic_push_in/pull_out, "
                        "whip_cut_beats, vertigo_dolly, dutch_sway, floating_gimbal). Enable preset_use_custom_ranges in Advanced to keep your own min/max bounds."
                    ),
                ),
                io.Combo.Input(
                    "motion_mode",
                    options=list(ECam.MOTION_MODES),
                    default="bounce",
                    tooltip=(
                        "How the camera travels between min and max: bounce (LFO or beat bounce), step_in/step_out/step_ping_pong "
                        "(sharp zoom steps on each beat or interval spread across cycle_frames before resetting), push_in/pull_out "
                        "(one-way dolly), punch_hit (kick-drum zoom punch + settle), whip_cut (editorial jump cuts), drift (organic wander), or direct_driver."
                    ),
                ),
                io.Int.Input(
                    "total_frames",
                    default=0,
                    min=0,
                    max=10000,
                    step=1,
                    tooltip="Output frame count (0 automatically matches pose or longest connected curve, defaulting to 81 for a single-frame pose).",
                ),
                io.Float.Input(
                    "cycle_frames",
                    default=48.0,
                    min=2.0,
                    max=2000.0,
                    step=1.0,
                    tooltip=(
                        "Frames per camera cycle: full bounce period, ramp duration for push_in/pull_out, or the window over which "
                        "step_in/step_out/step_ping_pong spreads its sharp beat zooms before resetting back out (overridden when bpm > 0)."
                    ),
                ),
                io.Int.Input(
                    "steps",
                    default=0,
                    min=0,
                    max=32,
                    step=1,
                    tooltip="Number of discrete zoom steps per cycle in step_* / whip_cut modes (0 = auto: steps on every beat inside cycle_frames when driver is wired, or 4 evenly spaced steps when free-running).",
                ),
                # Per-axis min / max ranges
                io.Float.Input("zoom_min", default=1.0, min=0.25, max=4.0, step=0.02, tooltip="Minimum camera zoom scale (1.0 = original framing, <1.0 = zoomed out, >1.0 = zoomed in)."),
                io.Float.Input("zoom_max", default=1.35, min=0.25, max=4.0, step=0.02, tooltip="Maximum camera zoom scale (e.g. 1.35 = 35% closer, 1.60 = tight close-up)."),
                io.Float.Input("pan_x_min", default=0.0, min=-1.0, max=1.0, step=0.01, tooltip="Minimum horizontal camera pan in frame widths (+ pans camera right, shifting subject left)."),
                io.Float.Input("pan_x_max", default=0.0, min=-1.0, max=1.0, step=0.01, tooltip="Maximum horizontal camera pan in frame widths."),
                io.Float.Input("pan_y_min", default=0.0, min=-1.0, max=1.0, step=0.01, tooltip="Minimum vertical camera pan in frame heights (+ pans camera down, shifting subject up)."),
                io.Float.Input("pan_y_max", default=0.0, min=-1.0, max=1.0, step=0.01, tooltip="Maximum vertical camera pan in frame heights."),
                io.Float.Input("roll_min_deg", default=0.0, min=-45.0, max=45.0, step=0.5, tooltip="Minimum camera Dutch roll tilt in degrees (+ tilts camera clockwise)."),
                io.Float.Input("roll_max_deg", default=0.0, min=-45.0, max=45.0, step=0.5, tooltip="Maximum camera Dutch roll tilt in degrees."),
                _anim_float("shake_amount", 0.0, 0.0, 2.5, 0.02, "Organic handheld camera float & micro-shake layered on top of any move or preset (0 = tripod unless preset adds handheld, 0.5 = cinema shoulder rig, 1.2+ = urgent action).", slider=True),
                _anim_float("intensity", 1.0, 0.0, 2.5, 0.05, "Global strength multiplier scaling all camera zoom, pan, roll, and shake deviation around neutral (1.0 = as configured)."),
                # Advanced cinematography, tempo lock, recoil, perspective & pivot controls
                io.Float.Input("fps", default=16.0, min=1.0, max=240.0, step=0.5, advanced=True, tooltip="Target video FPS (16 for Wan 2.2, 24 for LTX 2.5 / MiniMax H3) for BPM lock and handheld shake frequencies."),
                io.Float.Input("bpm", default=0.0, min=0.0, max=300.0, step=0.5, advanced=True, tooltip="Optional tempo lock in BPM (>0 overrides cycle_frames using beats_per_cycle and fps)."),
                io.Float.Input("beats_per_cycle", default=4.0, min=0.25, max=64.0, step=0.25, advanced=True, tooltip="Musical beats per full camera cycle when bpm > 0."),
                io.Combo.Input(
                    "ease",
                    options=list(ECam.EASE_MODES),
                    default="ease_in_out_cubic",
                    advanced=True,
                    tooltip="Easing curve between min and max (or inside step snap transitions).",
                ),
                io.Float.Input(
                    "step_snap_frames",
                    default=2.0,
                    min=0.0,
                    max=12.0,
                    step=0.5,
                    advanced=True,
                    tooltip="Transition duration in frames for sharp step_* / whip_cut jumps (0 = instant hard cut, 1.5..2.5 = crisp whip-zoom that stays clean through video VAEs).",
                ),
                io.Float.Input(
                    "overshoot",
                    default=0.08,
                    min=0.0,
                    max=0.45,
                    step=0.02,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Elastic lens settle overshoot on sharp steps and punch hits.",
                ),
                io.Float.Input(
                    "impact_shake",
                    default=0.0,
                    min=0.0,
                    max=2.0,
                    step=0.05,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Brief damped recoil jolt triggered right when each step or punch hit lands.",
                ),
                io.Float.Input(
                    "dolly_perspective",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Optional 2.5D optical dolly-zoom (Vertigo) perspective parallax where closer facial/3D features scale slightly faster during zooms.",
                ),
                io.Combo.Input(
                    "anchor_mode",
                    options=list(ECam.ANCHOR_MODES),
                    default="face_center",
                    advanced=True,
                    tooltip="Zoom & roll framing pivot: face_center (locks frame-0 portrait center so eyes stay framed while head moves independently), eyes_track (live eye-locked gimbal), mouth_center, body_center, frame_center, or custom_xy.",
                ),
                io.Float.Input("anchor_x", default=0.50, min=0.0, max=1.0, step=0.01, advanced=True, tooltip="Custom horizontal pivot (0..1) when anchor_mode is custom_xy."),
                io.Float.Input("anchor_y", default=0.42, min=0.0, max=1.0, step=0.01, advanced=True, tooltip="Custom vertical pivot (0..1) when anchor_mode is custom_xy."),
                io.Float.Input("shake_freq", default=1.0, min=0.2, max=4.0, step=0.05, advanced=True, tooltip="Speed multiplier for organic handheld float and micro-jitter."),
                io.Float.Input(
                    "trigger_threshold",
                    default=0.35,
                    min=0.05,
                    max=0.95,
                    step=0.02,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Beat-hit detection threshold when driver is wired in step_*, punch_hit, or whip_cut modes.",
                ),
                io.Float.Input("phase_offset", default=0.0, min=-4.0, max=4.0, step=0.02, advanced=True, tooltip="Starting phase offset in cycles (0..1)."),
                io.Boolean.Input(
                    "preset_use_custom_ranges",
                    default=False,
                    advanced=True,
                    tooltip="When using a named preset, enable this to keep the preset's motion style, easing, shake, and recoil while applying your own zoom/pan/roll min-max sliders.",
                ),
                io.Int.Input(
                    "seed",
                    default=42,
                    min=0,
                    max=0x7FFFFFFF,
                    step=1,
                    control_after_generate=io.ControlAfterGenerate.fixed,
                    advanced=True,
                    tooltip="Deterministic seed for handheld shake, organic drift, whip-cut stops, and impact jolts.",
                ),
                io.Boolean.Input(
                    "envelope_f0_lock",
                    default=True,
                    advanced=True,
                    tooltip="Smoothly locks frame 0 to neutral (zoom=1, pan=0, roll=0) over frames 0..3 so I2V clips start without a pop. Turn off to start already zoomed in on pull_out / step_out.",
                ),
                _anim_float("mix", 1.0, 0.0, 1.0, 0.02, "Blends camera motion with input pose (0 = exact bypass).", advanced=True, slider=True),
                io.Int.Input("start_frame", default=0, min=0, max=1000000, step=1, advanced=True, tooltip="Starting global frame offset for chunk-exact batched renders."),
                # Optional external driver curve
                io.Float.Input(
                    "driver",
                    optional=True,
                    force_input=True,
                    tooltip="Optional 0..1 FLOAT beat/LFO curve (e.g. beat_pulse or kick_sub from Music Band Drivers, or Curve Shaper) driving bounces, sharp beat zoom steps, punches, or whip cuts.",
                ),
            ],
            outputs=[
                io.Custom(Wg.POSE_KEYPOINT).Output(display_name="keypoints", tooltip="Camera-transformed Sapiens2 raw_308 pose sequence (preserving embedded tongue metadata)."),
                io.Float.Output(display_name="zoom_out", tooltip="Per-frame effective camera zoom scale curve."),
                io.Float.Output(display_name="pan_x_out", tooltip="Per-frame effective horizontal camera pan curve (frame widths)."),
                io.Float.Output(display_name="pan_y_out", tooltip="Per-frame effective vertical camera pan curve (frame heights)."),
                io.Float.Output(display_name="roll_out", tooltip="Per-frame effective camera Dutch roll curve (degrees)."),
                io.String.Output(display_name="prompt_hint", tooltip="Suggested cinematographic prompt cue matching the active preset or motion mode."),
                io.String.Output(display_name="info", tooltip="Summary of frames, preset, motion mode, cycle, driver, anchor, zoom/pan/roll ranges, shake, and mix."),
            ],
        )

    @classmethod
    @Wg.node_entry("SYSTMS-POSE · Camera Motion")
    def execute(
        cls,
        pose,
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
        shake_amount=0.0,
        intensity=1.0,
        fps: float = 16.0,
        bpm: float = 0.0,
        beats_per_cycle: float = 4.0,
        ease: str = "ease_in_out_cubic",
        step_snap_frames: float = 2.0,
        overshoot: float = 0.08,
        impact_shake: float = 0.0,
        dolly_perspective: float = 0.0,
        anchor_mode: str = "face_center",
        anchor_x: float = 0.50,
        anchor_y: float = 0.42,
        shake_freq: float = 1.0,
        trigger_threshold: float = 0.35,
        phase_offset: float = 0.0,
        preset_use_custom_ranges: bool = False,
        seed: int = 42,
        envelope_f0_lock: bool = True,
        mix=1.0,
        start_frame: int = 0,
        driver=None,
    ) -> io.NodeOutput:
        seq, z_c, px_c, py_c, r_c, hint, preview, st = ECam.run_camera_motion(
            pose=pose,
            preset=preset,
            motion_mode=motion_mode,
            total_frames=total_frames,
            cycle_frames=cycle_frames,
            steps=steps,
            zoom_min=zoom_min,
            zoom_max=zoom_max,
            pan_x_min=pan_x_min,
            pan_x_max=pan_x_max,
            pan_y_min=pan_y_min,
            pan_y_max=pan_y_max,
            roll_min_deg=roll_min_deg,
            roll_max_deg=roll_max_deg,
            shake_amount=shake_amount,
            intensity=intensity,
            fps=fps,
            bpm=bpm,
            beats_per_cycle=beats_per_cycle,
            ease=ease,
            step_snap_frames=step_snap_frames,
            overshoot=overshoot,
            impact_shake=impact_shake,
            dolly_perspective=dolly_perspective,
            anchor_mode=anchor_mode,
            anchor_x=anchor_x,
            anchor_y=anchor_y,
            shake_freq=shake_freq,
            trigger_threshold=trigger_threshold,
            phase_offset=phase_offset,
            preset_use_custom_ranges=preset_use_custom_ranges,
            seed=seed,
            envelope_f0_lock=envelope_f0_lock,
            mix=mix,
            start_frame=start_frame,
            driver=driver,
            make_preview=True,
        )
        info = Wg.info_string(
            "camera_motion",
            [
                ("frames", st["frames"]),
                ("canvas", st["canvas"]),
                ("preset", st["preset"]),
                ("mode", st["mode"]),
                ("cycle", st["cycle"]),
                ("steps", st.get("steps")),
                ("drv", st["driver"]),
                ("anchor", st["anchor"]),
                ("zoom", st["zoom_range"]),
                ("pan", st["pan_range"]),
                ("roll", st["roll_range"]),
                ("shake", st.get("shake")),
                ("dolly", st.get("dolly")),
                ("mix", st["mix"]),
                ("warn", "; ".join(st["warnings"]) if st["warnings"] else None),
            ],
        )
        return io.NodeOutput(
            seq, z_c, px_c, py_c, r_c, hint, info,
            ui=Wg.preview_ui(preview, prefix="systms_pose_camera"),
        )


V3_NODES = [SystmsPoseAttachHead, SystmsPoseCameraMotion]
