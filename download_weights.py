"""Pre-fetch every model PRIMEdit needs into the Hugging Face cache.

Running this is optional: `inference.py` pulls the same weights on first use.
It exists so you can warm the cache on a login node, or fail fast on a bad
network, instead of discovering a problem an hour into a run.

Set HF_HOME (whole HF directory) or HF_HUB_CACHE (blobs only) to relocate the
cache; the default is ~/.cache/huggingface.

Total download is roughly 8.5 GB.
"""

import argparse

from diffusers import AutoencoderKL, ControlNetModel, DDIMScheduler, MotionAdapter

# Kept in one place so inference.py and this script can never drift apart.
BASE_MODEL_ID = "SG161222/Realistic_Vision_V5.1_noVAE"
MOTION_ADAPTER_ID = "guoyww/animatediff-motion-adapter-v1-5-3"
CONTROLNET_ID = "lllyasviel/control_v11f1p_sd15_depth"
VAE_ID = "stabilityai/sd-vae-ft-mse"
ANNOTATOR_ID = "lllyasviel/Annotators"


def download_all(fp16: bool = True) -> None:
    variant = "fp16" if fp16 else None

    print(f"[1/5] base model + scheduler  {BASE_MODEL_ID}  (~4.0 GB)")
    # Pulling the scheduler also primes the repo's config files. The UNet and
    # text encoder come down with the pipeline on first inference; we avoid
    # snapshot_download here because that repo also holds ~25 GB of
    # single-file .ckpt/.safetensors monoliths the pipeline never reads.
    DDIMScheduler.from_pretrained(BASE_MODEL_ID, subfolder="scheduler")

    print(f"[2/5] motion adapter          {MOTION_ADAPTER_ID}  (~1.7 GB)")
    MotionAdapter.from_pretrained(MOTION_ADAPTER_ID)

    print(f"[3/5] depth ControlNet        {CONTROLNET_ID}  (~0.7 GB fp16)")
    try:
        ControlNetModel.from_pretrained(CONTROLNET_ID, variant=variant)
    except Exception:
        # Not every mirror carries the fp16 variant; fall back to fp32.
        ControlNetModel.from_pretrained(CONTROLNET_ID)

    print(f"[4/5] VAE                     {VAE_ID}  (~0.3 GB)")
    AutoencoderKL.from_pretrained(VAE_ID)

    print(f"[5/5] ZoeDepth annotator      {ANNOTATOR_ID}  (~1.4 GB)")
    # Imported here so the first four downloads are not blocked by
    # controlnet_aux's heavy import chain (timm, einops, ...).
    from controlnet_aux.processor import ZoeDetector

    ZoeDetector.from_pretrained(ANNOTATOR_ID)

    print("\nAll weights cached. You can now run inference.py offline.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fp32",
        action="store_true",
        help="fetch the full-precision ControlNet instead of the fp16 variant",
    )
    args = parser.parse_args()
    download_all(fp16=not args.fp32)
