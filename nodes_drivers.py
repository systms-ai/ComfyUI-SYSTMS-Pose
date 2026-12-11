"""SYSTMS-POSE nodes_drivers -- Music Band Drivers and Curve Shaper (ComfyUI Nodes 2.0 / V3 schema)."""
from __future__ import annotations

from comfy_api.latest import io

from . import engine_curve_shaper as EShape
from . import engine_music as EMus
from .core import widgets as Wg

CATEGORY = "SYSTMS-POSE/Drivers"


class SystmsPoseMusicBands(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SystmsPoseMusicBands",
            display_name="SYSTMS-POSE · Music Band Drivers",
            category=CATEGORY,
            description=(
                "Splits an AUDIO clip into 6 real-time-locked FLOAT curves (kick_sub, bass, vocals_mid, "
                "snare_crack, hihat_air, beat_pulse). Defaults to peak_on_beat anticipation + 1-frame lead "
                "so facial hits land squarely on the beat instead of feeling late."
            ),
            search_aliases=Wg.pose_aliases("music", "audio", "bands", "stems", "beat", "kick", "snare", "vocals", "sync", "lead"),
            inputs=[
                io.Audio.Input("audio", tooltip="Input ComfyUI AUDIO clip (slices cleanly in real time without stretching long songs)."),
                io.Float.Input("fps", default=16.0, min=1.0, max=240.0, step=0.5, tooltip="Target video frame rate (16 for Wan 2.2, 24 for LTX 2.5 and MiniMax H3)."),
                io.Int.Input("frames", default=0, min=0, max=100000, step=1, tooltip="Output curve length in frames (0 matches remaining audio length; set e.g. 81 to match your clip)."),
                io.Combo.Input(
                    "envelope_mode",
                    options=list(EMus.ENVELOPE_MODES),
                    default="peak_on_beat",
                    tooltip="peak_on_beat ramps UP before each hit so movement peaks right ON the beat; causal_trigger reacts after sound arrives.",
                ),
                io.Float.Input(
                    "lead_frames",
                    default=1.0,
                    min=-8.0,
                    max=8.0,
                    step=0.25,
                    tooltip="Shifts visual hits earlier (+frames) or later (-frames). +1.0..+2.0 counters perceptual audiovisual lag and video VAE temporal smoothing.",
                ),
                io.Float.Input("punch", default=1.5, min=0.2, max=5.0, step=0.05, tooltip="Contrast gamma (>1 sharpens drum and vocal hits above background energy)."),
                io.Float.Input("threshold", default=0.15, min=0.0, max=0.90, step=0.01, display_mode=io.NumberDisplay.slider, tooltip="Noise gate floor below which curves rest at 0."),
                io.Float.Input("audio_offset_sec", default=0.0, min=0.0, max=36000.0, step=0.1, tooltip="Start time in seconds inside the audio file (drop a full song and sync to any section)."),
                # Advanced
                io.Float.Input("attack_frames", default=1.5, min=0.0, max=30.0, step=0.25, advanced=True, tooltip="In peak_on_beat mode: anticipation ramp duration before each hit. In causal_trigger: post-hit rise time."),
                io.Float.Input("release_frames", default=3.5, min=0.0, max=60.0, step=0.25, advanced=True, tooltip="Decay/settle time in frames after each hit."),
                io.Int.Input("start_frame", default=0, min=0, max=1000000, step=1, advanced=True, tooltip="Prepends this many leading zeros when rendering in chunks."),
            ],
            outputs=[
                io.Float.Output(display_name="kick_sub", tooltip="20..100 Hz sub/kick curve (0..1)."),
                io.Float.Output(display_name="bass", tooltip="100..280 Hz bassline curve (0..1)."),
                io.Float.Output(display_name="vocals_mid", tooltip="280..2200 Hz vocals/melody curve (0..1)."),
                io.Float.Output(display_name="snare_crack", tooltip="2200..5500 Hz snare/clap curve (0..1)."),
                io.Float.Output(display_name="hihat_air", tooltip="5500..16000 Hz hi-hat/sparkle curve (0..1)."),
                io.Float.Output(display_name="beat_pulse", tooltip="Single-peak beat pulse curve (0..1)."),
                io.String.Output(display_name="info", tooltip="Summary of clip duration, frames, envelope mode, lead, detected hits, and estimated BPM."),
            ],
        )

    @classmethod
    @Wg.node_entry("SYSTMS-POSE · Music Band Drivers")
    def execute(
        cls,
        audio,
        fps: float = 16.0,
        frames: int = 0,
        envelope_mode: str = "peak_on_beat",
        lead_frames: float = 1.0,
        punch: float = 1.5,
        threshold: float = 0.15,
        audio_offset_sec: float = 0.0,
        attack_frames: float = 1.5,
        release_frames: float = 3.5,
        start_frame: int = 0,
    ) -> io.NodeOutput:
        curves, preview, st = EMus.extract_music_bands(
            audio=audio,
            fps=fps,
            frames=frames,
            punch=punch,
            threshold=threshold,
            attack_frames=attack_frames,
            release_frames=release_frames,
            lead_frames=lead_frames,
            envelope_mode=envelope_mode,
            audio_offset_sec=audio_offset_sec,
            start_frame=start_frame,
        )
        info = Wg.info_string(
            "music_bands",
            [
                ("clip", f"{st['duration_s']}s/{st['audio_s']}s"),
                ("frames", st["frames"]),
                ("fps", st["fps"]),
                ("mode", st["mode"]),
                ("lead", st["lead"]),
                ("off", st["offset"]),
                ("hits", st["hits"]),
                ("bpm", st["est_bpm"]),
                ("start", st["start_frame"]),
            ],
        )
        return io.NodeOutput(
            curves["kick_sub"],
            curves["bass"],
            curves["vocals_mid"],
            curves["snare_crack"],
            curves["hihat_air"],
            curves["beat_pulse"],
            info,
            ui=Wg.preview_ui(preview, prefix="systms_pose_music"),
        )


class SystmsPoseCurveShaper(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SystmsPoseCurveShaper",
            display_name="SYSTMS-POSE · Curve Shaper",
            category=CATEGORY,
            description=(
                "Inline curve tweaker placed between Music Band Drivers (or any FLOAT curve) and Face Feature Rig, "
                "Face Motion FX, Attach Head Motion, Ambient Face Life, or Camera Motion. Scales per-feature strength, "
                "inverts or triggers on drops, and converts 0..1 pulses into bipolar (-1..+1) left/right alternation "
                "for gaze, mouth shift, and head yaw/roll."
            ),
            search_aliases=Wg.pose_aliases(
                "shaper", "tweak", "curve", "bipolar", "invert", "flip", "scale", "strength",
                "alternate", "swing", "drop", "pupil", "gaze", "head",
            ),
            inputs=[
                io.Float.Input(
                    "curve",
                    force_input=True,
                    tooltip="Input FLOAT curve (e.g. from Music Band Drivers or any curve/LFO node).",
                ),
                io.Combo.Input(
                    "mode",
                    options=list(EShape.SHAPER_MODES),
                    default="scale",
                    tooltip=(
                        "scale multiplies by strength + bias; invert flips 1-x (triggers when input drops); "
                        "drop_pulse fires on falling edges; bipolar_alternate alternates +1/-1 on hits (resting at 0); "
                        "bipolar_swing swings and holds +1/-1 like a pendulum; bipolar_centered maps 0..1 to -1..+1; "
                        "bipolar_random picks a seeded +/- direction per hit."
                    ),
                ),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=-1080.0,
                    max=1080.0,
                    step=0.05,
                    tooltip="Output multiplier (negative flips direction; use 10..25 to drive Attach Head Motion angles directly in degrees).",
                ),
                io.Float.Input(
                    "bias",
                    default=0.0,
                    min=-1080.0,
                    max=1080.0,
                    step=0.02,
                    tooltip="Resting offset added after scaling.",
                ),
                io.Float.Input(
                    "smooth",
                    default=0.0,
                    min=0.0,
                    max=0.95,
                    step=0.02,
                    display_mode=io.NumberDisplay.slider,
                    tooltip="Temporal smoothing applied to the shaped curve.",
                ),
                # Advanced
                io.Float.Input(
                    "gamma",
                    default=1.0,
                    min=0.2,
                    max=5.0,
                    step=0.05,
                    advanced=True,
                    tooltip="Contrast exponent (>1 tightens peaks, <1 widens holds).",
                ),
                io.Float.Input(
                    "timing_offset_frames",
                    default=0.0,
                    min=-12.0,
                    max=12.0,
                    step=0.25,
                    advanced=True,
                    tooltip="Shifts this branch earlier (+frames) or later (-frames) relative to other driven features.",
                ),
                io.Float.Input(
                    "trigger_threshold",
                    default=0.35,
                    min=0.05,
                    max=0.95,
                    step=0.02,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Hit detection threshold for bipolar_alternate, bipolar_swing, bipolar_random, and drop_pulse.",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0x7FFFFFFF,
                    step=1,
                    control_after_generate=io.ControlAfterGenerate.fixed,
                    advanced=True,
                    tooltip="Deterministic seed used in bipolar_random mode.",
                ),
            ],
            outputs=[
                io.Float.Output(
                    display_name="curve",
                    tooltip="Shaped FLOAT curve -> connect to any animatable rig or head motion parameter.",
                ),
                io.Float.Output(
                    display_name="inverted",
                    tooltip="Opposite companion curve (1-x for unipolar modes, -curve for bipolar modes) so one node can drive opposing features.",
                ),
                io.String.Output(
                    display_name="info",
                    tooltip="Summary of frame count, mode, strength, bias, and output value ranges.",
                ),
            ],
        )

    @classmethod
    @Wg.node_entry("SYSTMS-POSE · Curve Shaper")
    def execute(
        cls,
        curve,
        mode: str = "scale",
        strength: float = 1.0,
        bias: float = 0.0,
        smooth: float = 0.0,
        gamma: float = 1.0,
        timing_offset_frames: float = 0.0,
        trigger_threshold: float = 0.35,
        seed: int = 0,
    ) -> io.NodeOutput:
        out, inv, preview, st = EShape.shape_curve(
            curve=curve,
            mode=mode,
            strength=strength,
            bias=bias,
            gamma=gamma,
            smooth=smooth,
            timing_offset_frames=timing_offset_frames,
            trigger_threshold=trigger_threshold,
            seed=seed,
        )
        info = Wg.info_string(
            "curve_shaper",
            [
                ("frames", st["frames"]),
                ("mode", st["mode"]),
                ("str", st["strength"]),
                ("bias", st["bias"] if abs(st["bias"]) > 1e-4 else None),
                ("out", st["out_range"]),
                ("inv", st["inv_range"]),
                ("lead", st["lead"]),
            ],
        )
        return io.NodeOutput(
            out,
            inv,
            info,
            ui=Wg.preview_ui(preview, prefix="systms_pose_shaper"),
        )


V3_NODES = [SystmsPoseMusicBands, SystmsPoseCurveShaper]
