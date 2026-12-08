# MiniMax H3 Long Video

One ComfyUI node that makes long MiniMax H3 videos by rendering short parts, saving each, and joining them.

## Features
- Any length (parts of 2-15 s), landscape / portrait / square / custom sizes
- 0-9 reference images, 0-3 reference videos, 0-3 reference audios, or text only
- Optional first frame and last frame
- Choose the save folder; finished parts are reused if a run is interrupted

## Requirements
- A recent ComfyUI with the MiniMax H3 nodes (`MiniMaxH3ReferenceToVideo`, `MiniMaxH3AddGuide`)
- No other custom nodes and no extra pip packages for the node itself
- MiniMax H3 ref2va model, Qwen3-VL text encoder, H3 video and audio VAE
  (see https://huggingface.co/Comfy-Org/MiniMax-H3)

## Install
Copy this folder into `ComfyUI/custom_nodes/` and restart ComfyUI.

## Example workflows
| File | Needs |
|---|---|
| `example_workflows/H3_long_video_core.json` | ComfyUI only (safetensors model) |
| `example_workflows/H3_long_video_gguf.json` | A GGUF loader node pack with MiniMax H3 support |

## Use
1. Set `num_images`, `num_videos`, `num_audios` and the first/last frame switches. Loaders turn on and off.
2. Choose files, write a prompt, set `total_seconds`, `aspect`, `quality`.
3. Test with 5 seconds at Draft quality first.

Reference tags are added automatically unless your prompt already contains `<Picture 1>`, `<Video 1>` or `<Audio 1>`.

## Output
`save_folder` empty: `ComfyUI/output/h3_long/<job_name>/`. Otherwise `<save_folder>/<job_name>/`.
Files: `part_001.mp4` ..., `<job_name>_FULL_01.mp4`, plus `state.json` and `.last.pt` files used for resuming.
Running with changed settings and the same `job_name` overwrites the parts. If you change the model, use a new `job_name`.

## Limits
- Long videos can show jumps or slow changes in the character between parts.
- First/last frame uses ComfyUI's guide node on the ref2va model, not the separate fl2va model.
- `save_folder` can point anywhere the ComfyUI process can write. Do not expose your ComfyUI to untrusted users.

## License
GPL-3.0 (Same License as Comfy-Org) 
