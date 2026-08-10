"""Pre-fetch the models PRIMEdit needs into the Hugging Face cache (~8.5 GB)."""

import argparse

from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDIMScheduler,
    MotionAdapter,
    StableDiffusionPipeline,
)

BASE_MODEL_ID = "SG161222/Realistic_Vision_V5.1_noVAE"
MOTION_ADAPTER_ID = "guoyww/animatediff-motion-adapter-v1-5-3"
CONTROLNET_ID = "lllyasviel/control_v11f1p_sd15_depth"
VAE_ID = "stabilityai/sd-vae-ft-mse"
ANNOTATOR_ID = "lllyasviel/Annotators"


def download_all(fp16: bool = True) -> None:
    variant = "fp16" if fp16 else None

    print(f"[1/5] base model + scheduler  {BASE_MODEL_ID}  (~4.0 GB)")
    DDIMScheduler.from_pretrained(BASE_MODEL_ID, subfolder="scheduler")
    StableDiffusionPipeline.from_pretrained(BASE_MODEL_ID, safety_checker=None)

    print(f"[2/5] motion adapter          {MOTION_ADAPTER_ID}  (~1.7 GB)")
    MotionAdapter.from_pretrained(MOTION_ADAPTER_ID)

    print(f"[3/5] depth ControlNet        {CONTROLNET_ID}  (~0.7 GB fp16)")
    try:
        ControlNetModel.from_pretrained(CONTROLNET_ID, variant=variant)
    except Exception:
        ControlNetModel.from_pretrained(CONTROLNET_ID)

    print(f"[4/5] VAE                     {VAE_ID}  (~0.3 GB)")
    AutoencoderKL.from_pretrained(VAE_ID)

    print(f"[5/5] ZoeDepth annotator      {ANNOTATOR_ID}  (~1.4 GB)")
    from controlnet_aux.processor import ZoeDetector

    ZoeDetector.from_pretrained(ANNOTATOR_ID)

    print("\nAll weights cached.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="fetch the full-precision ControlNet instead of the fp16 variant",
    )
    args = parser.parse_args()
    download_all(fp16=not args.fp32)
