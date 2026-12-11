# ComfyUI-SYSTMS-Pose

ComfyUI custom nodes for building and animating Sapiens2 (`raw_308`) facial pose rigs — covering expression keypose morphing, audio-reactive rigging, phoneme-accurate voice lipsync (local CPU ONNX or optional LLM-refined), probability-driven ambient face life, and independent virtual camera motion. Designed for driving pose-conditioned video models such as **Wan 2.2 Fun VACE / Fun Control**, **LTX 2.5**, and **MiniMax H3**, or exporting standalone Sapiens2 dot sequences to use in your own pipelines.

Built on ComfyUI's V3 / Nodes 2.0 schema — secondary parameters are tucked under each node's **Advanced** section, and every input/output carries hover tooltips.

---

## Examples

All three-panel video examples below were generated from a single still portrait using `ComfyUI-SYSTMS-Pose` + **Wan 2.2 Fun VACE** (left: Sapiens2 pose dots, middle: alignment overlay, right: generated output).

**Voice Lipsync (phoneme-accurate Preston Blair mouth shapes + `crisp_pink` TH/L tongue hint -> Wan 2.2 Fun VACE)**
![Voice lipsync Wan 2.2 Fun VACE example](assets/demo_voice_lipsync_vace.gif)

**Ambient Face Life (`nervous` preset — asymmetric blinks, saccades, micro-expressions & 3D head drift -> Wan 2.2 Fun VACE)**
![Ambient face life Wan 2.2 Fun VACE example](assets/demo_ambient_face_vace.gif)

**Camera Motion (`beat_step_ping_pong` stepped zoom ladder layered over `confident_smirk` Ambient Face Life -> Wan 2.2 Fun VACE)**
![Camera motion Wan 2.2 Fun VACE example](assets/demo_camera_motion_vace.gif)

**Ambient Face Life emotion presets (`natural_calm`, `happy`, `nervous`, `fear`, `twitchy`, `angry_tense`)**
![Ambient face life emotion presets](assets/demo_ambient_presets.gif)

**Camera Motion presets & on-node 4-lane curve preview (`handheld`, `beat_step_zoom_in`, `vertigo_dolly`, `whip_cut_beats`)**
![Camera motion presets and curves](assets/demo_camera_presets.gif)

**Keypose Morph (expression references -> target retargeting -> Wan 2.2 Fun VACE)**
![Keypose morph example](assets/demo_keypose_morph.gif)

**Face Motion FX (`eyebrow_wave_wink` ping-pong -> Wan 2.2 Fun VACE)**
![Face Motion FX Wan 2.2 Fun VACE example](assets/demo_face_fx_vace.gif)

**Audio-Reactive Face Rig + Curve Shaper + 3D Depth Head Groove -> Wan 2.2 Fun VACE**
![Audio-reactive face rig example](assets/demo_music_rig.gif)

**Face Motion FX pose templates (`eyebrow_wave_wink`, `mouth_wave`, `rodent_chew_circle`, `strong_wink`, `crossed_eyes_goofy`, `rubber_vortex`)**
![Face Motion FX templates](assets/demo_face_fx.gif)

**Depth-guided 3D head turns and Curve Shaper modes**
![3D depth head turns and curve shaper](assets/demo_3d_depth_and_shaper.png)

---

## Requirements

1. **ComfyUI** (recent build with V3 / Nodes 2.0 support).
2. **[kijai/ComfyUI-Sapiens2](https://github.com/kijai/ComfyUI-Sapiens2)** — used to load Sapiens2 pose checkpoints via `Sapiens2Loader`.
3. A **Sapiens2 Pose** checkpoint placed in `ComfyUI/models/sapiens2/`:
   - [facebook/sapiens2-pose-0.4b](https://huggingface.co/facebook/sapiens2-pose-0.4b) (lightest)
   - [facebook/sapiens2-pose-0.8b](https://huggingface.co/facebook/sapiens2-pose-0.8b)
   - [facebook/sapiens2-pose-1b](https://huggingface.co/facebook/sapiens2-pose-1b) (recommended balance of accuracy and speed)
   - [facebook/sapiens2-pose-5b](https://huggingface.co/facebook/sapiens2-pose-5b)
4. **Voice Lipsync (local CPU ONNX, 0 VRAM):** `onnxruntime` and `huggingface-hub` (listed in `requirements.txt`). On first run with `engine = wav2vec2_ipa_onnx`, the multilingual INT8 Wav2Vec2 IPA model ([onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX](https://huggingface.co/onnx-community/wav2vec2-lv-60-espeak-cv-ft-ONNX), ~318 MB) downloads automatically and runs on CPU without using GPU VRAM. Switch `engine` to `acoustic_formant` if you want zero extra downloads.
5. **Optional — LLM-guided lipsync (workflows `08` and `09`):** ComfyUI's built-in **Google Gemini** partner node (`GeminiNodeV3`) if you want to refine visemes with lyrics or directorial rules (e.g. ignoring ad-libs / backing vocals). Unlinking `viseme_json` runs `Voice Lipsync` 100% locally offline.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/systms-ai/ComfyUI-SYSTMS-Pose.git
cd ComfyUI-SYSTMS-Pose
pip install -r requirements.txt
```

> **Note for `onnxruntime-gpu` users:** If your ComfyUI environment already has `onnxruntime-gpu` installed, you do not need to overwrite it with CPU `onnxruntime` — `Voice Lipsync` works with either package and still keeps Wav2Vec2 on CPU.

Restart ComfyUI. All nodes appear under `SYSTMS-POSE/` (`Face`, `Motion`, `Drivers`, `Render`).

---

## Nodes

### Face (`SYSTMS-POSE/Face`)

- **Face Expression Bank** (`SystmsPoseFaceBank`)
  Extracts Sapiens2 `raw_308` facial landmarks from any number of expression images (auto-growing inputs, mixed resolutions/aspect ratios supported) plus an optional `target_image`. Cached by ComfyUI so downstream timing and rig edits run without re-running Sapiens2. Automatically pads tight close-ups and cleans up noisy Sapiens2 pupil points (`290..307`).
- **Face Keypose Morph** (`SystmsPoseFaceMorph`)
  Interpolates poses from `Face Expression Bank` across `total_frames`. Includes anatomical proportion retargeting (works across different identities and 2D/stylized characters), 9 easing presets, custom spline curve override, per-pose holds, and eye/brow lead stagger. Prepends `target_image` on frame 0 by default so I2V clips start without a pop.
- **Face Expression Mixer** (`SystmsPoseFaceMixer`)
  Uses extracted poses from `Face Expression Bank` as curve-driven blendshapes (`weight_0..weight_N`) with optional per-pose facial region routing (e.g. `0:brows,eyes; 1:mouth`).
- **Face Feature Rig** (`SystmsPoseFaceRig`)
  16 grouped facial controls (independent L/R brows, furrow, brow wave, L/R eye open/blink, squint, gaze X/Y, mouth open, smile/frown, pucker, mouth shift, lip sneer, nose scrunch, ear wiggle) plus `symmetry_lock` (`mirror_l_to_r` / `opposite_l_to_r`). Every slider accepts a FLOAT curve or fixed value, and layers cleanly on top of a single `target_pose` or an existing pose sequence.
- **Face Motion FX** (`SystmsPoseFaceFX`)
  12 coordinated multi-feature choreography templates that go beyond macro sliders:
  - `eyebrow_wave_wink` — Mexican-wave ripple across both eyebrows with each eye winking shut at its brow trough.
  - `mouth_wave` — traveling sine wave across the lips.
  - `rodent_chew_circle` — puckered orbiting lips with trailing nose twitch.
  - `strong_wink` — unilateral eye squeeze, low brow, lifted nostril, and mouth corner pulled up toward the cheekbone.
  - `soundwave_ripple`, `bass_shockwave`, `audio_eq_face`, `vocal_vibrato_trill` — audio/wave-inspired whole-face and rhythmic patterns.
  - `crossed_eyes_goofy`, `wall_eyed_derp`, `rubber_vortex`, `inhale_squash_pop` — surreal/exaggerated cartoon movements.
  Supports `left_to_right` / `right_to_left` / `center_out` / `outside_in`, `loop` / `ping_pong` / `once` / `driver_phase`, BPM lock, curve-driven `amplitude`/`secondary`, and outputs a `prompt_hint` string you can append to your video model prompt.
- **Lipsync LLM Brief** (`SystmsPoseLipsyncBrief`)
  Prepares a frame-0-aligned `audio_clip` and self-contained multimodal briefing `prompt` designed for ComfyUI's **Google Gemini** partner node (`GeminiNodeV3`) to generate accurate Preston Blair viseme JSON for `Voice Lipsync`. Supports three timing-anchor modes (`wav2vec_and_energy` recommended, `energy_anchors_only`, and `audio_only`), optional `user_instructions` (e.g. *"Only the main rapper should trigger movement; ignore ad-libs and backing vocals"*), and optional ground-truth `lyrics` for cleaner phoneme accuracy on fast rap, slang, or stylized accents.
- **Voice Lipsync** (`SystmsPoseVoiceLipsync`)
  Phoneme-accurate speech and vocal lipsync for Sapiens2 `raw_308` facial poses. Runs fully locally on CPU via ONNX Wav2Vec2 IPA (`wav2vec2_ipa_onnx`, 0 VRAM, multilingual) or zero-download `acoustic_formant` DSP — or consumes an optional LLM-refined `viseme_json` from **Google Gemini** with constrained 50 Hz acoustic alignment (`forced_align` locks kept syllables to the waveform while keeping ignored ad-libs strictly shut; `trust_llm` uses LLM timestamps directly). Sculpts 13 Preston Blair + tongue visemes (`REST`, `MBP`, `FV`, `TH`, `L`, `OO`, `OH`, `AA`, `EH`, `EE`, `SH`, `SZ`, `TDN`) across `animated`, `natural`, and `cartoon` articulation styles, with fps-scaled `M/B/P` plosive seals (`plosive_lock`), visual anticipation `lead_frames`, animate-on-2s `step_frames`, an on-node viseme timeline preview, curve outputs (`speech_energy`, `jaw_open`, `tongue_out`, `tongue_up`), and embedded `TH`/`L` tongue metadata for `Draw Sapiens2 Pose`.
- **Ambient Face Life** (`SystmsPoseAmbientFace`)
  Probability-driven living micro-movements that keep portraits and idle shots genuinely alive: asymmetric blinks & double-blinks (`blink_prob`), ballistic eye saccades with camera-return fixations (`gaze_prob`), eyebrow micro-expressions (`brow_prob`), subtle lip presses/partings/smirks/quivers (`lip_prob`, with automatic `respect_existing_mouth` open-mouth speech protection for chaining after `Voice Lipsync`), involuntary eyelid/cheek/nose micro-tics & flinches (`twitch_prob`), organic breathing & sighs (`breathing`), and depth-guided 3D skull-pivot head `yaw`/`pitch`/`roll` drift with eye-leads-head coupling. Includes 12 emotion/acting presets (`natural_calm`, `attentive_listening`, `happy`, `nervous`, `fear`, `twitchy`, `angry_tense`, `sad_melancholic`, `suspicious`, `sleepy_bored`, `confident_smirk`, `custom`), optional `depth_map` and `activity_driver` inputs, an on-node multi-lane timeline preview, curve outputs, and a matching `prompt_hint`.

### Motion (`SYSTMS-POSE/Motion`)

- **Attach Head Motion** (`SystmsPoseAttachHead`)
  Applies 3D skull-pivot head rotation (`yaw`, `pitch`, `roll`), translation, and foreshortening-compensated scale from a driving pose video (`Sapiens2` or `OpenPose`/`DWPose`), a single music/beat `groove_driver` (`nod_and_sway`, `bipolar_swing`, `bipolar_alternate`), or explicit degree curves. Optionally accepts a `depth_map` (`IMAGE` from Depth Anything, MoGe-2, or Sapiens2) for subject-specific 3D relief and mirrors visible ears in 3D so occluded ears emerge during head turns.
- **Camera Motion** (`SystmsPoseCameraMotion`)
  Independent virtual camera movement (zoom, pan X/Y, Dutch roll, organic handheld float & micro-shake, beat impact recoil, and optional 2.5D optical dolly perspective) layered cleanly on top of any Sapiens2 `raw_308` pose sequence without coupling to head rotation, while preserving embedded tongue metadata. Travel between `min`/`max` bounds via `bounce`, beat-triggered sharp stepped zoom ladders (`step_in`, `step_out`, `step_ping_pong` spread over `cycle_frames`), `push_in`, `pull_out`, `punch_hit`, `whip_cut`, `drift`, or `direct_driver`, with smart framing pivots (`face_center`, `eyes_track`, `mouth_center`, `body_center`, `frame_center`, `custom_xy`). Includes 13 cinematography presets (`handheld`, `handheld_intense`, `beat_step_zoom_in`, `beat_step_zoom_out`, `beat_step_ping_pong`, `beat_punch_zoom`, `cinematic_push_in`, `cinematic_pull_out`, `whip_cut_beats`, `vertigo_dolly`, `dutch_sway`, `floating_gimbal`, `custom`), `preset_use_custom_ranges` for applying your own min/max bounds to any preset, an on-node 4-lane camera preview (`ZOOM`, `PAN X`, `PAN Y`, `ROLL`), curve outputs, and a matching `prompt_hint`.

### Drivers (`SYSTMS-POSE/Drivers`)

- **Music Band Drivers** (`SystmsPoseMusicBands`)
  Splits an `AUDIO` clip into 6 real-time-locked `FLOAT` curves (`kick_sub`, `bass`, `vocals_mid`, `snare_crack`, `hihat_air`, `beat_pulse`) with an on-node multi-lane plot. Defaults to `peak_on_beat` (ramps up *before* each hit so poses peak on the beat) with a `+1.0` frame visual lead to compensate for audiovisual latency and video VAE smoothing.
- **Curve Shaper** (`SystmsPoseCurveShaper`)
  Drop-in curve tweaker placed between any driver and target input (`Face Feature Rig`, `Face Motion FX`, `Attach Head Motion`, `Ambient Face Life`, or `Camera Motion`). Supports per-feature strength scaling (up to `±1080`), `invert` (`1 - x`), `drop_pulse` (fires on falling edges), and beat-alternating bipolar modes (`bipolar_alternate`, `bipolar_swing`, `bipolar_centered`, `bipolar_random`) so gaze, mouth shift, and head rotation move on both sides of zero. Outputs both the shaped `curve` and an `inverted` companion curve.

### Render (`SYSTMS-POSE/Render`)

- **Draw Sapiens2 Pose** (`SystmsPoseDrawSapiens2`)
  Renders `raw_308` pose sequences to Sapiens2 coloured dots on pure black (`pose_image`), plus a `preview_overlay` composited over `preview_bg` for checking alignment. Supports optional `TH`/`L` tongue silhouette hints (`tongue_hint`: `off`, `crisp_pink`, `subtle_pink`, `gray_silhouette`) driven automatically by embedded metadata from `Voice Lipsync` or explicit `tongue_out_curve` / `tongue_up_curve` inputs (`crisp_pink` is validated for Wan 2.2 Fun VACE).

---

## Example Workflows

Ready-to-drop workflows live in [`examples/workflows/`](examples/workflows/):

| Workflow | Description | Models Needed |
|---|---|---|
| [`01_pose_only_keypose_morph.json`](examples/workflows/01_pose_only_keypose_morph.json) | Multi-image expression morph with retargeting & easing (pose video only) | Sapiens2 Pose |
| [`02_pose_only_music_rig_and_3d_head.json`](examples/workflows/02_pose_only_music_rig_and_3d_head.json) | Audio-reactive facial rig + Curve Shaper + 3D head groove with muxed audio (pose video only) | Sapiens2 Pose |
| [`03_pose_only_face_fx_templates.json`](examples/workflows/03_pose_only_face_fx_templates.json) | 12 multi-feature motion FX templates + `prompt_hint` preview (pose video only) | Sapiens2 Pose |
| [`04_wan22_fun_vace_face_pose.json`](examples/workflows/04_wan22_fun_vace_face_pose.json) | Full portrait-to-video pipeline using native **Wan 2.2 Fun VACE** (FP8 + 4-step LightX2V, 512×704, tiled VAE) | Sapiens2 + Wan 2.2 VACE-Fun A14B |
| [`05_ltx25_ic_lora_face_pose.json`](examples/workflows/05_ltx25_ic_lora_face_pose.json) | Single-stage distilled **LTX 2.5** + Union Control IC-LoRA (INT8 weights, 512×704, 65f @ 24fps) | Sapiens2 + LTX 2.5 + Union Control IC-LoRA |
| [`06_minimax_h3_fun_controlnet_pose.json`](examples/workflows/06_minimax_h3_fun_controlnet_pose.json) | Native **MiniMax H3** Ref2V + Fun ControlNet-Union (INT8 + 4-step Turbo, 576×768, 73f @ 24fps) | Sapiens2 + MiniMax H3 + Fun ControlNet-Union |
| [`07_voice_lipsync_local_pose.json`](examples/workflows/07_voice_lipsync_local_pose.json) | **Voice Lipsync (local CPU ONNX, no LLM)** + beat-synced brows + 3D head groove + `crisp_pink` tongue hint with muxed audio (pose video only) | Sapiens2 Pose (+ auto Wav2Vec2 ONNX) |
| [`08_voice_lipsync_gemini_llm_pose.json`](examples/workflows/08_voice_lipsync_gemini_llm_pose.json) | **Voice Lipsync (with Gemini LLM)** — `Lipsync LLM Brief` -> `Google Gemini` -> `Voice Lipsync` (`forced_align`) -> `Ambient Face Life` + `crisp_pink` tongue hint with muxed audio (pose video only) | Sapiens2 Pose + Google Gemini API node |
| [`09_wan22_fun_vace_voice_lipsync.json`](examples/workflows/09_wan22_fun_vace_voice_lipsync.json) | Full portrait-to-video **Voice Lipsync -> Wan 2.2 Fun VACE** (wired with optional Gemini LLM branch; unlink `viseme_json` to run 100% locally offline) | Sapiens2 + Wan 2.2 VACE-Fun A14B (+ optional Gemini) |
| [`10_ambient_face_and_handheld_camera_pose.json`](examples/workflows/10_ambient_face_and_handheld_camera_pose.json) | **Ambient Face Life** emotion presets (`nervous`, `fear`, `happy`, `twitchy`, `natural_calm`, etc.) + independent **`handheld` Camera Motion** + `prompt_hint` previews (pose video only) | Sapiens2 Pose |
| [`11_beat_step_camera_zoom_and_ambient_pose.json`](examples/workflows/11_beat_step_camera_zoom_and_ambient_pose.json) | Beat-triggered sharp **stepped camera zoom ladder** (`beat_step_zoom_in`, `cycle_frames` spread, kick-reactive shake) layered over independent **Ambient Face Life** with muxed audio (pose video only) | Sapiens2 Pose |
| [`12_wan22_fun_vace_ambient_and_camera.json`](examples/workflows/12_wan22_fun_vace_ambient_and_camera.json) | Full single-portrait I2V pipeline pairing **Ambient Face Life** + **Camera Motion** into native **Wan 2.2 Fun VACE** (FP8 + 4-step LightX2V, 512×704) | Sapiens2 + Wan 2.2 VACE-Fun A14B |

Each generative workflow includes a note with direct model links and lower-VRAM alternatives (e.g. GGUF / disabling optional stages).

---

## Tips

- **Chaining:** All pose nodes pass standard Sapiens2 `POSE_KEYPOINT` (`raw_308`), so you can stack them freely — for example:
  - Expressive portrait: `Face Keypose Morph -> Face Motion FX -> Face Feature Rig -> Attach Head Motion -> Camera Motion -> Draw Sapiens2 Pose`
  - Talking portrait: `Voice Lipsync -> Ambient Face Life (respect_existing_mouth = on) -> Camera Motion -> Draw Sapiens2 Pose (tongue_hint = crisp_pink)`
- **Voice Lipsync craft:** Use **24 fps** for fast speech or rap so short `M/B/P` seals and `TH`/`L` tongue shapes stay crisp. Isolated vocals give the cleanest local Wav2Vec2 detection; when working with busy tracks, ad-libs, or stylized delivery, wire `Lipsync LLM Brief -> Google Gemini -> Voice Lipsync` with `llm_timing_mode = forced_align` so kept syllables snap cleanly to the waveform while ignored voices stay shut.
- **Prompting:** Generic prompts usually work well with Wan 2.2 Fun VACE / Fun Control since the dots drive the geometry, but for cues that aren't purely landmark positions (cheekbone lift on `strong_wink`, subtle emotional tension, or handheld/dolly camera language), appending the `prompt_hint` outputs from `Face Motion FX`, `Ambient Face Life`, or `Camera Motion` helps noticeably.
- **Beat sync:** If audio-driven hits still feel a touch late in a video model with heavy temporal compression, nudge `lead_frames` on `Music Band Drivers` or `Voice Lipsync` up to `1.5–2.0`.

---

## Testing

```bash
python -m unittest discover -s tests -v
```

## License

MIT — [SYSTMS](https://github.com/systms-ai)
