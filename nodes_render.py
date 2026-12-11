"""SYSTMS-POSE nodes_render -- Draw Sapiens2 Pose (exact coloured dots + tongue silhouette hints +
alignment overlay; ComfyUI Nodes 2.0 / V3 schema)."""
from __future__ import annotations

from comfy_api.latest import io

from . import engine_draw as EDraw
from .core import goliath308 as G
from .core import widgets as Wg

CATEGORY = "SYSTMS-POSE/Render"


class SystmsPoseDrawSapiens2(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="SystmsPoseDrawSapiens2",
            display_name="SYSTMS-POSE · Draw Sapiens2 Pose",
            category=CATEGORY,
            description=(
                "Renders Sapiens2 raw_308 POSE_KEYPOINT sequences as coloured-dot control frames ready for "
                "Wan 2.2 Fun VACE / Fun Control, LTX 2.5, or MiniMax H3, with optional TH/L tongue silhouette "
                "hints (from Voice Lipsync) and an alignment overlay."
            ),
            search_aliases=Wg.pose_aliases("draw", "render", "dots", "sapiens2", "vace", "control", "preview", "tongue"),
            inputs=[
                io.Custom(Wg.POSE_KEYPOINT).Input(
                    "keypoints",
                    tooltip="Sapiens2 raw_308 pose sequence from any SYSTMS-POSE node or Sapiens2Pose.",
                ),
                # NOTE: Keep the original 6 v0.1.0 widgets FIRST in exact positional order so saved
                # v0.1.0 workflows load with zero widgets_values shift. Append new widgets after bg_opacity.
                io.Combo.Input(
                    "draw_region",
                    options=list(EDraw.DRAW_REGIONS),
                    default="face_only",
                    tooltip="face_only renders dense face dots (70..307); face_no_ears omits ears behind hair; face_and_body and face_and_skeleton include full-body keypoints.",
                ),
                io.Float.Input(
                    "point_radius",
                    default=2.5,
                    min=1.0,
                    max=20.0,
                    step=0.5,
                    tooltip="Dot size (scales with frame resolution when scale_radius_to_res is enabled, or exact pixels when off).",
                ),
                # Advanced (v0.1.0 order preserved)
                io.Boolean.Input(
                    "scale_radius_to_res",
                    default=True,
                    advanced=True,
                    tooltip="Scales dot radius proportionally to frame resolution so low-res drafts and high-res finals keep matching dot density.",
                ),
                io.Float.Input(
                    "score_threshold",
                    default=0.25,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Minimum landmark confidence required to draw a dot.",
                ),
                io.Combo.Input(
                    "pupil_mode",
                    options=list(G.PUPIL_MODES),
                    default="derive_from_iris",
                    advanced=True,
                    tooltip="Final pupil cleanup at render time (derive_from_iris keeps crisp pupils centered inside irises).",
                ),
                io.Float.Input(
                    "bg_opacity",
                    default=0.45,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Brightness of preview_bg behind the dots in preview_overlay.",
                ),
                # v0.2.0 additions (appended after v0.1.0 widgets for backward compatibility)
                io.Combo.Input(
                    "tongue_hint",
                    options=list(EDraw.TONGUE_HINT_MODES),
                    default="off",
                    tooltip="Optional anatomical tongue silhouette painted behind mouth dots on TH and L phonemes (reads metadata from Voice Lipsync or explicit tongue curves). crisp_pink is validated for Wan 2.2 Fun VACE.",
                ),
                io.Float.Input(
                    "tongue_opacity",
                    default=0.90,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    display_mode=io.NumberDisplay.slider,
                    advanced=True,
                    tooltip="Opacity of the tongue silhouette when tongue_hint is enabled (0.90 recommended for crisp_pink).",
                ),
                # Optional external inputs (preview_bg kept first to preserve v0.1.0 slot index)
                io.Image.Input(
                    "preview_bg",
                    optional=True,
                    tooltip="Optional portrait or video frame composited behind dots in preview_overlay for checking alignment.",
                ),
                io.Float.Input(
                    "tongue_out_curve",
                    optional=True,
                    force_input=True,
                    tooltip="Optional 0..1 curve overriding embedded TH tongue-out metadata from Voice Lipsync.",
                ),
                io.Float.Input(
                    "tongue_up_curve",
                    optional=True,
                    force_input=True,
                    tooltip="Optional 0..1 curve overriding embedded L tongue-up metadata from Voice Lipsync.",
                ),
            ],
            outputs=[
                io.Image.Output(
                    display_name="pose_image",
                    tooltip="Coloured-dot Sapiens2 pose frames on pure black -> connect to your video control model or Save Video.",
                ),
                io.Image.Output(
                    display_name="preview_overlay",
                    tooltip="Pose dots overlaid on preview_bg for alignment checks (mirrors pose_image when preview_bg is unconnected).",
                ),
                io.String.Output(
                    display_name="info",
                    tooltip="Summary of frame count, canvas size, region, dot radius, and average drawn landmarks.",
                ),
            ],
        )

    @classmethod
    @Wg.node_entry("SYSTMS-POSE · Draw Sapiens2 Pose")
    def execute(
        cls,
        keypoints,
        draw_region: str = "face_only",
        point_radius: float = 2.5,
        scale_radius_to_res: bool = True,
        score_threshold: float = 0.25,
        pupil_mode: str = "derive_from_iris",
        bg_opacity: float = 0.45,
        tongue_hint: str = "off",
        tongue_opacity: float = 0.90,
        preview_bg=None,
        tongue_out_curve=None,
        tongue_up_curve=None,
    ) -> io.NodeOutput:
        pose_img, overlay_img, st = EDraw.render_sapiens2_pose(
            keypoints=keypoints,
            draw_region=draw_region,
            point_radius=point_radius,
            scale_radius_to_res=scale_radius_to_res,
            score_threshold=score_threshold,
            pupil_mode=pupil_mode,
            preview_bg=preview_bg,
            bg_opacity=bg_opacity,
            need_overlay=True,
            tongue_hint=tongue_hint,
            tongue_opacity=tongue_opacity,
            tongue_out_curve=tongue_out_curve,
            tongue_up_curve=tongue_up_curve,
        )
        info = Wg.info_string(
            "draw_sapiens2",
            [
                ("frames", st["frames"]),
                ("canvas", st["canvas"]),
                ("region", st["region"]),
                ("r_px", st["radius_px"]),
                ("avg_dots", st["avg_dots"]),
                ("tongue", st.get("tongue")),
                ("fmt", st["fmt"]),
            ],
        )
        return io.NodeOutput(pose_img, overlay_img, info)


V3_NODES = [SystmsPoseDrawSapiens2]
