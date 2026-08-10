"""PRIMEdit: zero-shot multi-instance video editing.

Edits every video under --frames_path, using one mask directory and one target
caption per instance. All model weights are fetched from the Hugging Face Hub
on first run; see download_weights.py to warm the cache ahead of time.
"""

import argparse
import json
import os
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F
from controlnet_aux.processor import ZoeDetector
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDIMInverseScheduler,
    DDIMScheduler,
    MotionAdapter,
)
from diffusers.utils import export_to_gif
from PIL import Image

from download_weights import (
    ANNOTATOR_ID,
    BASE_MODEL_ID,
    CONTROLNET_ID,
    MOTION_ADAPTER_ID,
    VAE_ID,
)
from primedit import PRIMEditPipeline, get_captions, get_masks

MAX_FRAMES = 32
RESOLUTION = 512


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    # data
    parser.add_argument("--frames_path", type=str, default="MIVE-Dataset/frames",
                        help="directory of <video_id>/*.png input frames")
    parser.add_argument("--masks_path", type=str, default="MIVE-Dataset/instance_mask",
                        help="directory of <video_id>/<tag>-<class>-<id>/*.png instance masks")
    parser.add_argument("--source_caption_json", type=str, default="MIVE-Dataset/caption/source/caption.json",
                        help="JSON list of {video_id, text} with <tag>...</tag> markup")
    parser.add_argument("--target_caption_json", type=str, default="MIVE-Dataset/caption/target/caption.json",
                        help="JSON list of {video_id, text} with the same tags, edited nouns")
    parser.add_argument("--output_dir", type=str, default="outputs/primedit",
                        help="directory to write results to")
    parser.add_argument("--edited_frames_path", type=str, default="edited_frames",
                        help="name of the per-video subdirectory holding edited frames")
    parser.add_argument("--video_ids", type=str, nargs="*", default=None,
                        help="optional subset of video ids to edit (default: all)")

    # models
    parser.add_argument("--model_id", type=str, default=BASE_MODEL_ID,
                        help="base text-to-image model")

    # sampling
    parser.add_argument("--num_inversion_steps", type=int, default=100, help="number of inversion steps")
    parser.add_argument("--num_inference_steps", type=int, default=50,
                        help="number of denoising steps (T in the paper)")
    parser.add_argument("--guidance_scale", type=float, default=12.5,
                        help="classifier-free guidance scale; must stay above 1.0")
    parser.add_argument("--controlnet_scale", type=float, default=0.4, help="controlnet conditioning scale")
    parser.add_argument("--strength", type=float, default=1.0, help="sampling strength")
    parser.add_argument("--a_prompt", type=str, default="realistic, best quality, extremely detailed")
    parser.add_argument("--negative_prompt", type=str,
                        default="longbody, lowres, bad anatomy, bad hands, missing fingers, extra digit, "
                                "fewer digits, cropped, worst quality, low quality")

    # IPR - Instance-centric Probability Redistribution
    parser.add_argument("--ipr_steps_ratio", type=float, default=0.1,
                        help="fraction of the first denoising steps that apply IPR (0.0 disables IPR)")
    parser.add_argument("--lambda_warmup", type=float, default=0.5,
                        help="lambda: warm-up amplitude W, decayed to 0 over the early steps")
    parser.add_argument("--lambda_r", type=float, default=0.5,
                        help="lambda_r: share of lambda_S redistributed to the text tokens; "
                             "the remainder goes to the end token")
    parser.add_argument("--lambda_decay_exponent", type=int, default=1,
                        help="exponent on the (t/T) decay factor of lambda_S")

    # DMS - Disentangled Multi-instance Sampling
    parser.add_argument("--sns_steps_ratio", type=float, default=0.4,
                        help="fraction of the denoising steps that use Series Noise Sampling "
                             "before switching to PNS")
    parser.add_argument("--reinversion_steps", type=int, default=2,
                        help="l: number of re-inversion steps")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")

    args = parser.parse_args()
    args.sns_steps = round(args.sns_steps_ratio * args.num_inference_steps)
    if args.sns_steps <= args.reinversion_steps:
        parser.error(
            f"--sns_steps_ratio {args.sns_steps_ratio} gives {args.sns_steps} SNS step(s), which must "
            f"exceed --reinversion_steps {args.reinversion_steps}"
        )
    if args.guidance_scale <= 1.0:
        parser.error("--guidance_scale must be greater than 1.0; the pipeline requires CFG")
    return args


def build_pipeline(opt, device, weight_dtype):
    """Build the editing pipeline and the depth annotator."""
    motion_adapter = MotionAdapter.from_pretrained(MOTION_ADAPTER_ID, torch_dtype=weight_dtype)
    try:
        controlnet = ControlNetModel.from_pretrained(
            CONTROLNET_ID, torch_dtype=weight_dtype, variant="fp16"
        )
    except Exception:
        controlnet = ControlNetModel.from_pretrained(CONTROLNET_ID, torch_dtype=weight_dtype)
    vae = AutoencoderKL.from_pretrained(VAE_ID, torch_dtype=weight_dtype)
    scheduler = DDIMScheduler.from_pretrained(opt.model_id, subfolder="scheduler")
    inverse_scheduler = DDIMInverseScheduler.from_pretrained(opt.model_id, subfolder="scheduler")

    pipe = PRIMEditPipeline.from_pretrained(
        opt.model_id,
        motion_adapter=motion_adapter,
        controlnet=controlnet,
        vae=vae,
        scheduler=scheduler,
        inverse_scheduler=inverse_scheduler,
    ).to(device=device, dtype=weight_dtype)

    depth_detector = ZoeDetector.from_pretrained(ANNOTATOR_ID).to(device)
    return pipe, depth_detector


def resolve_device(spec):
    """Return a single explicit torch.device and make it the active CUDA device."""
    device = torch.device(spec)
    if device.type != "cuda":
        raise SystemExit(f"--device {spec}: this pipeline requires a CUDA device (fp16 only)")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.index >= torch.cuda.device_count():
        raise SystemExit(f"--device {spec}: only {torch.cuda.device_count()} CUDA device(s) visible")
    torch.cuda.set_device(device)
    return device


def main():
    opt = parse_args()
    device = resolve_device(opt.device)
    weight_dtype = torch.float16

    with open(opt.source_caption_json) as f:
        source_data = json.load(f)
    with open(opt.target_caption_json) as f:
        target_data = json.load(f)

    if opt.video_ids:
        input_videos = list(opt.video_ids)
    else:
        input_videos = sorted(
            d for d in os.listdir(opt.frames_path)
            if os.path.isdir(os.path.join(opt.frames_path, d))
        )
    print(f"Found {len(input_videos)} video(s) to edit.")

    pipe, depth_detector = build_pipeline(opt, device, weight_dtype)
    assert pipe.hf_device_map is None, "pipeline was sharded across devices"
    placed = {p.device for m in pipe.components.values() if isinstance(m, torch.nn.Module)
              for p in m.parameters()}
    assert placed <= {device}, f"pipeline spans multiple devices: {placed}"
    print(f"Running on {device}")

    tokenizer_max_length = pipe.tokenizer.model_max_length

    for idx, input_video in enumerate(input_videos):
        print(f"[{idx + 1}/{len(input_videos)}] editing {input_video} ...")

        exp_path = os.path.join(opt.output_dir, input_video)
        edited_frames_path = os.path.join(exp_path, opt.edited_frames_path)
        os.makedirs(edited_frames_path, exist_ok=True)

        _, _, _, target_captions, target_tags = get_captions(input_video, source_data, target_data)

        input_video_path = os.path.join(opt.frames_path, input_video)
        input_frames_paths = sorted(glob(input_video_path + "/*.png"))
        if len(input_frames_paths) > MAX_FRAMES:
            print(f"  clip has {len(input_frames_paths)} frames, truncating to {MAX_FRAMES}")
            input_frames_paths = input_frames_paths[:MAX_FRAMES]
        clip_length = len(input_frames_paths)
        if clip_length == 0:
            print(f"  no .png frames found in {input_video_path}, skipping")
            continue

        input_frames_list = [
            Image.open(p).convert("RGB").resize((RESOLUTION, RESOLUTION)) for p in input_frames_paths
        ]
        export_to_gif(input_frames_list, os.path.join(exp_path, f"{input_video}.gif"), fps=4)

        conditioning_frames = []
        with pipe.progress_bar(total=len(input_frames_list)) as progress_bar:
            for frame in input_frames_list:
                conditioning_frames.append(depth_detector(frame))
                progress_bar.update()

        input_masks_list = get_masks(opt.masks_path, input_video, clip_length, target_tags)

        if len(input_masks_list) != len(target_captions):
            print(f"  SKIPPING: {len(target_captions)} target caption(s) but "
                  f"{len(input_masks_list)} mask directory match(es) for tags {[t[0] for t in target_tags]}")
            continue
        short = [i for i, m in enumerate(input_masks_list) if len(m) < clip_length]
        if short:
            print(f"  SKIPPING: instance(s) {short} have fewer mask frames than the {clip_length}-frame clip")
            continue

        sample_size = RESOLUTION // pipe.vae_scale_factor
        instances_layouts = []
        for instance_mask_list in input_masks_list:
            layouts = [(np.array(m.convert("L")) / 255.0).astype(np.uint8) for m in instance_mask_list]
            layouts = [
                torch.FloatTensor(l).unsqueeze(0).unsqueeze(0).to(device=device, dtype=weight_dtype)
                for l in layouts
            ]
            layouts = F.interpolate(torch.cat(layouts), size=(sample_size, sample_size), mode="nearest")
            instances_layouts.append(layouts)

        local_text_input = pipe.tokenizer(
            target_captions,
            padding="max_length",
            return_length=True,
            return_overflowing_tokens=False,
            max_length=tokenizer_max_length,
            truncation=True,
            return_tensors="pt",
        )

        local_cross_attn_map = [
            torch.zeros(clip_length, tokenizer_max_length, sample_size, sample_size).to(
                device=device, dtype=weight_dtype
            )
            for _ in range(len(target_captions))
        ]
        for i in range(len(target_captions)):
            phrase_length = local_text_input["length"][i] - 2
            local_cross_attn_map[i][:, [0], :, :] = 1 - instances_layouts[i]
            local_cross_attn_map[i][:, 1 : 1 + phrase_length, :, :] = instances_layouts[i]
            local_cross_attn_map[i][:, [1 + phrase_length], :, :] = instances_layouts[i]

        cross_attn_reg_map = {}
        for i in range(len(target_captions)):
            cross_attn_reg_map[i] = {}
            for scale in range(4):
                spatial_res = int(sample_size / np.power(2, scale))
                flatten_res = np.power(spatial_res, 2)
                resized = F.interpolate(local_cross_attn_map[i], (spatial_res, spatial_res), mode="nearest")
                resized = resized.view(clip_length, tokenizer_max_length, -1).permute(0, 2, 1)
                cross_attn_reg_map[i][flatten_res] = resized

        vowels = ["a", "e", "i", "o", "u"]
        prompts = [
            ("an" if c[0].lower() in vowels else "a") + " " + c for c in target_captions if c
        ]
        negative_prompts = len(prompts) * [opt.negative_prompt]

        video = pipe(
            video=input_frames_list,
            input_masks=input_masks_list,
            prompts=prompts,
            a_prompt=opt.a_prompt,
            negative_prompts=negative_prompts,
            num_inference_steps=opt.num_inference_steps,
            num_inversion_steps=opt.num_inversion_steps,
            guidance_scale=opt.guidance_scale,
            controlnet_conditioning_scale=opt.controlnet_scale,
            conditioning_frames=conditioning_frames,
            strength=opt.strength,
            generator=torch.Generator().manual_seed(opt.seed),
            lambda_warmup=opt.lambda_warmup,
            lambda_r=opt.lambda_r,
            lambda_decay_exponent=opt.lambda_decay_exponent,
            ipr_steps_ratio=opt.ipr_steps_ratio,
            cross_attn_reg_map=cross_attn_reg_map,
            local_text_input=local_text_input,
            sns_steps=opt.sns_steps,
            reinversion_steps=opt.reinversion_steps,
        ).frames[0]

        for i, frame in enumerate(video):
            frame.save(os.path.join(edited_frames_path, f"{i:08d}.png"))
        export_to_gif(video, os.path.join(exp_path, f"{input_video}_edited.gif"), fps=4)

    print(f"Done. Results in {opt.output_dir}")


if __name__ == "__main__":
    main()
