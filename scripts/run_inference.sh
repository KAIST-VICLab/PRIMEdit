#!/usr/bin/env bash
# Multi-instance editing on the MIVE dataset with the paper's default settings.
set -e

python inference.py \
  --frames_path MIVE-Dataset/frames \
  --masks_path MIVE-Dataset/instance_mask \
  --source_caption_json MIVE-Dataset/caption/source/caption.json \
  --target_caption_json MIVE-Dataset/caption/target/caption.json \
  --output_dir outputs/primedit
