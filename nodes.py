"""MiniMax H3 long video: render short parts one at a time, save each, then join them.

Up to 9 images, 3 videos, 3 audios, plus first and last frame. All optional.
"""
import gc
import hashlib
import json
import logging
import math
import os
import re
import shutil
from fractions import Fraction

import av
import numpy as np
import torch

import comfy.model_management as mm
import comfy.samplers
import comfy.utils
import folder_paths
import nodes as core_nodes
from comfy_extras import nodes_custom_sampler as cs
from comfy_extras import nodes_minimax_h3 as h3
from comfy_extras.nodes_audio import vae_decode_audio

FPS = 24
MAX_IMAGES, MAX_VIDEOS, MAX_AUDIOS = 9, 3, 3
QUALITY = {  # megapixels
    "Draft 0.4MP (test first)": 0.4,
    "Standard 0.6MP": 0.6,
    "High 0.8MP": 0.8,
    "Max 0.98MP (slow, may run out of memory)": 0.98,
}
ASPECTS = {
    "16:9 landscape": (16, 9), "9:16 portrait": (9, 16), "1:1 square": (1, 1),
    "4:3": (4, 3), "3:4": (3, 4), "21:9 wide": (21, 9),
    "match reference": None, "custom width/height": None,
}


def snap32(x):
    return max(32, int(round(x / 32)) * 32)


def pick_size(aspect, quality, custom_w, custom_h, video, image):
    if aspect == "custom width/height":
        return snap32(custom_w), snap32(custom_h)
    if aspect == "match reference":
        if video is not None:
            rw, rh = video.get_dimensions()
        elif image is not None:
            rh, rw = image.shape[1], image.shape[2]
        else:
            rw, rh = 16, 9
    else:
        rw, rh = ASPECTS[aspect]
    scale = math.sqrt(QUALITY[quality] * 1024 * 1024 / (rw * rh))
    return snap32(rw * scale), snap32(rh * scale)


def plan_parts(total_frames, part_frames):
    """[(frames_to_render, frames_to_keep)]. Parts after the first repeat one frame, which is dropped."""
    parts, done = [], 0
    while done < total_frames:
        overlap = 1 if parts else 0
        left = total_frames - done
        n = h3.align_frame_count(min(part_frames, max(22, left + overlap)))
        keep = min(n - overlap, left)
        parts.append((n, keep))
        done += keep
    return parts


# ---------------------------------------------------------------- references
def video_window(video, start_frame, count, long_side, loop):
    """Read only the frames needed for this part, resampled to 24 fps. Returns (frames, audio) or (None, None)."""
    length = int(video.get_duration() * FPS)
    if length < 5:
        raise ValueError("The reference video is too short (needs at least 0.2 s).")
    if not loop:
        count = min(count, length - start_frame)
        if count < 5:
            return None, None
    pos = start_frame % length
    frames, waves, rate = [], [], None
    left = count
    while left > 0:
        take = min(left, length - pos)
        clip = video.as_trimmed(pos / FPS, take / FPS, strict_duration=False)
        if clip is None:
            raise ValueError("Could not trim the reference video.")
        comp = clip.get_components()
        src = comp.images
        if src.shape[0] == 0:
            raise ValueError("No frames could be read from the reference video.")
        idx = (torch.arange(take) * float(comp.frame_rate) / FPS).long().clamp(max=src.shape[0] - 1)
        part = src[idx][..., :3]
        h, w = part.shape[1], part.shape[2]
        s = min(1.0, long_side / max(h, w))
        if s < 1.0:
            part = comfy.utils.common_upscale(part.movedim(-1, 1), snap32(w * s), snap32(h * s),
                                              "area", "disabled").movedim(1, -1)
        else:
            part = part.clone()
        frames.append(part)
        if comp.audio is not None:
            rate = comp.audio["sample_rate"]
            waves.append(fit_wave(comp.audio["waveform"], int(round(take / FPS * rate))))
        del comp, src
        left -= take
        pos = 0
    audio = {"waveform": torch.cat(waves, dim=-1), "sample_rate": rate} if len(waves) == len(frames) else None
    return torch.cat(frames, dim=0), audio


def fit_wave(wave, samples):
    """Cut or zero-pad to an exact number of samples."""
    wave = wave[..., :samples]
    if wave.shape[-1] < samples:
        wave = torch.nn.functional.pad(wave, (0, samples - wave.shape[-1]))
    return wave


def audio_window(audio, start_sec, seconds):
    """A looping slice of an AUDIO dict."""
    rate, wave = audio["sample_rate"], audio["waveform"]
    start, count = int(round(start_sec * rate)), int(round(seconds * rate))
    idx = (torch.arange(count) + start) % wave.shape[-1]
    return {"waveform": wave[..., idx], "sample_rate": rate}


def auto_prompt(prompt, n_images, n_videos, n_video_audios, n_audios):
    """Add the reference tags for whatever is connected, unless the user wrote their own."""
    if re.search(r"<(Picture|Video|Audio) \d+>", prompt):
        return prompt
    lines = []
    if n_images:
        lines.append("<Picture 1> is the main character. Keep the face, hair, outfit and design of <Picture 1>.")
    lines += [f"<Picture {i}> is an additional visual reference." for i in range(2, n_images + 1)]
    if n_videos and n_images:
        lines.append("Replace the main person in <Video 1> with the character from <Picture 1>, keeping the same "
                     "motion, timing, camera movement and background as <Video 1>.")
    elif n_videos:
        lines.append("Follow the motion, timing, camera movement and scene of <Video 1>.")
    lines += [f"<Video {i}> is an additional motion and scene reference." for i in range(2, n_videos + 1)]
    lines += [f"Use <Audio {n_video_audios + i}> as a sound reference." for i in range(1, n_audios + 1)]
    return " ".join(lines + [prompt]).strip()


def resolve_folder(save_folder, name):
    """Empty box: ComfyUI/output/h3_long/<job>. Otherwise <your folder>/<job>."""
    folder = save_folder.strip().strip('"').strip("'").strip()
    if not folder:
        return os.path.join(folder_paths.get_output_directory(), "h3_long", name)
    folder = os.path.expanduser(folder)
    if not os.path.isabs(folder):
        folder = os.path.join(folder_paths.get_output_directory(), folder)
    return os.path.abspath(os.path.join(folder, name))


def preview_entry(path):
    """ComfyUI can only preview files in its own folders; copy to temp when saved elsewhere."""
    out = os.path.abspath(folder_paths.get_output_directory())
    path = os.path.abspath(path)
    try:
        inside = os.path.commonpath([out, path]) == out
    except ValueError:  # different drive on Windows
        inside = False
    if inside:
        sub = os.path.relpath(os.path.dirname(path), out)
        return {"filename": os.path.basename(path), "subfolder": sub, "type": "output"}
    temp = folder_paths.get_temp_directory()
    os.makedirs(temp, exist_ok=True)
    shutil.copy2(path, os.path.join(temp, os.path.basename(path)))
    return {"filename": os.path.basename(path), "subfolder": "", "type": "temp"}


# ---------------------------------------------------------------- files
def write_mp4(path, frame_batches, size, audio, crf):
    """frame_batches: iterable of [T,H,W,3] tensors in 0..1. Written to a temp file first."""
    tmp = path + ".tmp.mp4"
    with av.open(tmp, "w") as out:
        vs = out.add_stream("libx264", rate=FPS)
        vs.width, vs.height = size
        vs.pix_fmt = "yuv420p"
        vs.options = {"crf": str(crf), "preset": "medium"}
        aus = None
        if audio is not None:
            rate = int(audio["sample_rate"])
            wave = audio["waveform"][0].float().cpu()
            wave = wave[:2] if wave.shape[0] > 1 else wave.repeat(2, 1)
            aus = out.add_stream("aac", rate=rate, layout="stereo")
        index = 0
        for batch in frame_batches:
            for img in batch:
                arr = (img[..., :3].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format="rgb24")
                frame.pts = index
                frame.time_base = Fraction(1, FPS)
                index += 1
                out.mux(vs.encode(frame))
        out.mux(vs.encode(None))
        if aus is not None:
            data = np.ascontiguousarray(wave.numpy().astype(np.float32))
            for i in range(0, data.shape[1], 1024):
                chunk = np.ascontiguousarray(data[:, i:i + 1024])
                frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
                frame.sample_rate = rate
                frame.pts = i
                frame.time_base = Fraction(1, rate)
                out.mux(aus.encode(frame))
            out.mux(aus.encode(None))
    os.replace(tmp, path)


def read_frames(path):
    with av.open(path) as src:
        for frame in src.decode(video=0):
            yield torch.from_numpy(frame.to_ndarray(format="rgb24")).float().div(255.0).unsqueeze(0)


def fingerprint(settings, tensors, files):
    sha = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for t in tensors:
        if t is not None:
            sha.update(str(tuple(t.shape)).encode())
            step = max(1, t.numel() // 20000)
            sha.update(t.flatten()[::step].float().cpu().numpy().tobytes())
    for f in files:
        if isinstance(f, str) and os.path.exists(f):
            sha.update(f"{os.path.basename(f)}:{os.path.getsize(f)}".encode())
    return sha.hexdigest()


# ---------------------------------------------------------------- node
class H3LongVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "audio_vae": ("VAE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "num_images": ("INT", {"default": 0, "min": 0, "max": MAX_IMAGES}),
                "num_videos": ("INT", {"default": 0, "min": 0, "max": MAX_VIDEOS}),
                "num_audios": ("INT", {"default": 0, "min": 0, "max": MAX_AUDIOS}),
                "use_first_frame": ("BOOLEAN", {"default": False}),
                "use_last_frame": ("BOOLEAN", {"default": False}),
                "save_folder": ("STRING", {"default": "", "placeholder": "empty = ComfyUI/output/h3_long"}),
                "total_seconds": ("FLOAT", {"default": 60.0, "min": 1.0, "max": 600.0, "step": 1.0}),
                "seconds_per_part": ("FLOAT", {"default": 5.0, "min": 2.0, "max": 15.0, "step": 0.5}),
                "aspect": (list(ASPECTS), {"default": "16:9 landscape"}),
                "quality": (list(QUALITY), {"default": "Draft 0.4MP (test first)"}),
                "custom_width": ("INT", {"default": 864, "min": 256, "max": 2048, "step": 32}),
                "custom_height": ("INT", {"default": 480, "min": 256, "max": 2048, "step": 32}),
                "steps": ("INT", {"default": 25, "min": 1, "max": 100}),
                "sampler": (comfy.samplers.SAMPLER_NAMES, {"default": "res_multistep"}),
                "scheduler": (comfy.samplers.SCHEDULER_NAMES, {"default": "beta"}),
                "seed": ("INT", {"default": 704903825295473, "min": 0, "max": 0xffffffffffffffff,
                                 "control_after_generate": True}),
                "final_audio": (["auto", "original reference", "generated", "silent"], {"default": "auto"}),
                "when_ref_video_ends": (["loop it", "continue without it"], {"default": "loop it"}),
                "ref_video_size": ("INT", {"default": 640, "min": 256, "max": 1344, "step": 32}),
                "ref_image_size": (["match", "max"], {"default": "match"}),
                "smooth_joins": ("BOOLEAN", {"default": True}),
                "job_name": ("STRING", {"default": "my_video"}),
            },
            "optional": {
                **{f"image_{i}": ("IMAGE",) for i in range(1, MAX_IMAGES + 1)},
                **{f"ref_video_{i}": ("VIDEO",) for i in range(1, MAX_VIDEOS + 1)},
                **{f"ref_audio_{i}": ("AUDIO",) for i in range(1, MAX_AUDIOS + 1)},
                "first_frame": ("IMAGE",),
                "last_frame": ("IMAGE",),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "MiniMax H3"

    def run(self, model, clip, vae, audio_vae, prompt, num_images, num_videos, num_audios, use_first_frame,
            use_last_frame, save_folder, total_seconds, seconds_per_part, aspect, quality,
            custom_width, custom_height, steps, sampler, scheduler, seed, final_audio, when_ref_video_ends,
            ref_video_size, ref_image_size, smooth_joins, job_name, first_frame=None, last_frame=None, **refs):
        def take(prefix, count, label):
            found = [refs.get(f"{prefix}{i}") for i in range(1, count + 1)]
            for i, item in enumerate(found, 1):
                if item is None:
                    raise ValueError(f"{label} is {count}, but loader {i} is off or has no file. "
                                     f"Turn it on (Ctrl+B) or lower {label}.")
            return found

        images = take("image_", num_images, "num_images")
        videos = take("ref_video_", num_videos, "num_videos")
        audios = take("ref_audio_", num_audios, "num_audios")
        if use_first_frame and first_frame is None:
            raise ValueError("use_first_frame is on, but the first frame loader is off or has no image.")
        if use_last_frame and last_frame is None:
            raise ValueError("use_last_frame is on, but the last frame loader is off or has no image.")
        first_frame = first_frame[:1] if use_first_frame else None
        last_frame = last_frame[:1] if use_last_frame else None

        shape_image = first_frame if first_frame is not None else (images[0] if images else None)
        width, height = pick_size(aspect, quality, custom_width, custom_height,
                                  videos[0] if videos else None, shape_image)
        total = max(5, int(round(total_seconds * FPS)))
        parts = plan_parts(total, h3.align_frame_count(int(round(seconds_per_part * FPS))))

        name = re.sub(r"[^A-Za-z0-9_-]+", "_", job_name).strip("_") or "my_video"
        out_dir = resolve_folder(save_folder, name)
        os.makedirs(out_dir, exist_ok=True)

        settings = dict(prompt=prompt, w=width, h=height, per=seconds_per_part, steps=steps, sampler=sampler,
                        scheduler=scheduler, seed=seed, audio=final_audio, ends=when_ref_video_ends,
                        rv=ref_video_size, ri=ref_image_size, smooth=smooth_joins,
                        counts=[num_images, num_videos, num_audios], first=use_first_frame)
        key = fingerprint(settings, images + [a["waveform"] for a in audios] + [first_frame],
                          [v.get_stream_source() for v in videos])
        last_key = fingerprint({}, [last_frame], []) if last_frame is not None else ""
        state_path = os.path.join(out_dir, "state.json")
        state = {}
        if os.path.exists(state_path):
            with open(state_path) as f:
                state = json.load(f)
        if state.get("key") != key:
            state = {"key": key, "parts": {}}

        sigmas = cs.BasicScheduler.execute(model, scheduler, steps, 1.0).args[0]
        sampler_obj = cs.KSamplerSelect.execute(sampler).args[0]
        progress = comfy.utils.ProgressBar(len(parts))
        done, tail, files, resumed = 0, None, [], True

        logging.info(f"[H3 long] {width}x{height}, {total / FPS:.1f}s in {len(parts)} parts -> {out_dir}")
        for i, (n, keep) in enumerate(parts):
            mm.throw_exception_if_processing_interrupted()
            overlap = 1 if i else 0
            end_image = last_frame if i == len(parts) - 1 else None
            entry = [n, keep, last_key if end_image is not None else ""]
            path = os.path.join(out_dir, f"part_{i + 1:03d}.mp4")
            tail_path = os.path.join(out_dir, f"part_{i + 1:03d}.last.pt")
            # Reuse a finished part only while every part before it was also reused
            if resumed and state["parts"].get(str(i)) == entry and os.path.exists(path) and os.path.exists(tail_path):
                logging.info(f"[H3 long] part {i + 1}/{len(parts)} already done, skipping")
                tail = torch.load(tail_path, weights_only=True)
            else:
                resumed = False
                logging.info(f"[H3 long] rendering part {i + 1}/{len(parts)} ({n} frames)")
                tail = self._render_part(
                    model, clip, vae, audio_vae, prompt, width, height, n, keep, overlap, done, tail,
                    images, videos, audios, first_frame if i == 0 else None, end_image, sigmas, sampler_obj, (seed + i) % (2 ** 64), final_audio,
                    when_ref_video_ends, ref_video_size, ref_image_size, smooth_joins, path)
                torch.save(tail, tail_path)
                state["parts"][str(i)] = entry
                with open(state_path, "w") as f:
                    json.dump(state, f)
            files.append((path, done, keep))
            done += keep
            progress.update(1)
            gc.collect()
            mm.soft_empty_cache()

        final_path = self._join(out_dir, name, files, (width, height), done)
        logging.info(f"[H3 long] finished: {final_path}")
        return {"ui": {"images": [preview_entry(final_path)], "animated": (True,)}}

    def _render_part(self, model, clip, vae, audio_vae, prompt, width, height, n, keep, overlap, done, tail,
                     images, videos, audios, first_image, end_image, sigmas, sampler_obj, seed, final_audio, ends,
                     ref_video_size, ref_image_size, smooth_joins, path):
        start = done - overlap  # global frame number of this part's first rendered frame
        seconds = n / FPS
        ref_videos, ref_sounds = {}, {}
        for k, video in enumerate(videos):
            frames, sound = video_window(video, start, n, ref_video_size, ends == "loop it")
            if frames is None:
                continue
            ref_videos[f"ref_video_{k}"] = frames
            if sound is not None:
                ref_sounds[f"ref_video_audio_{k}"] = sound
        audio_refs = [audio_window(a, start / FPS, seconds) for a in audios]

        text = auto_prompt(prompt, len(images), len(ref_videos), len(ref_sounds), len(audio_refs))
        positive, latent = h3.MiniMaxH3ReferenceToVideo.execute(
            clip, text, width, height, n, ref_image_size, vae=vae, audio_vae=audio_vae,
            ref_images={f"ref_image_{k}": img for k, img in enumerate(images)},
            ref_videos=ref_videos,
            ref_video_audios=ref_sounds,
            ref_audios={f"ref_audio_{k}": a for k, a in enumerate(audio_refs)},
        ).args
        if first_image is not None:
            positive = h3.MiniMaxH3AddGuide.execute(positive, latent, 0, vae=vae, image=first_image).args[0]
        if end_image is not None:
            # the last frame that is kept, not the last one rendered (extra frames are cut off)
            positive = h3.MiniMaxH3AddGuide.execute(positive, latent, overlap + keep - 1, vae=vae,
                                                    image=end_image).args[0]
        if smooth_joins and tail is not None:
            # start this part on the previous part's last frame
            positive = h3.MiniMaxH3AddGuide.execute(positive, latent, 0, vae=vae, image=tail).args[0]
        del ref_videos

        guider = cs.BasicGuider.execute(model, positive).args[0]
        noise = cs.RandomNoise.execute(seed).args[0]
        samples = cs.SamplerCustomAdvanced.execute(noise, guider, sampler_obj, sigmas, latent).args[0]
        del positive, latent, guider

        video = core_nodes.VAEDecode().decode(vae, samples)[0]
        video = video[overlap:overlap + keep]
        new_tail = video[-1:].clone().cpu()

        original = audio_refs[0] if audio_refs else next(iter(ref_sounds.values()), None)
        if final_audio == "silent":
            sound = None
        elif final_audio == "generated" or (final_audio == "auto" and original is None):
            sound = vae_decode_audio(audio_vae, samples)
        else:
            sound = original
            if sound is None:
                logging.warning("[H3 long] no reference audio available for this part, it will be silent")
        if sound is not None:
            rate = sound["sample_rate"]
            first = int(round(overlap / FPS * rate))
            sound = {"waveform": fit_wave(sound["waveform"][..., first:], int(round(keep / FPS * rate))).cpu(),
                     "sample_rate": rate}
        del samples
        write_mp4(path, [video], (width, height), sound, crf=16)
        return new_tail

    def _join(self, out_dir, name, files, size, total):
        # audio is gathered from the parts on one sample rate, each cut to its exact slot
        rate = 48000
        track = torch.zeros(1, 2, int(round(total / FPS * rate)))
        has_sound = False
        for path, offset, keep in files:
            with av.open(path) as src:
                if not src.streams.audio:
                    continue
                resampler = av.AudioResampler(format="fltp", layout="stereo", rate=rate)
                chunks = []
                for frame in src.decode(audio=0):
                    chunks += [f.to_ndarray() for f in resampler.resample(frame)]
                chunks += [f.to_ndarray() for f in resampler.resample(None)]
            if chunks:
                begin, end = int(round(offset / FPS * rate)), int(round((offset + keep) / FPS * rate))
                end = min(end, track.shape[-1])
                track[0, :, begin:end] = fit_wave(torch.from_numpy(np.concatenate(chunks, axis=1)), end - begin)
                has_sound = True
        index = 1
        while os.path.exists(os.path.join(out_dir, f"{name}_FULL_{index:02d}.mp4")):
            index += 1
        final_path = os.path.join(out_dir, f"{name}_FULL_{index:02d}.mp4")
        frames = (f for path, _, _ in files for f in read_frames(path))
        write_mp4(final_path, frames, size, {"waveform": track, "sample_rate": rate} if has_sound else None, crf=16)
        return final_path


NODE_CLASS_MAPPINGS = {"H3LongVideo": H3LongVideo}
NODE_DISPLAY_NAME_MAPPINGS = {"H3LongVideo": "MiniMax H3 Long Video (all-in-one)"}
