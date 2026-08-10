#!/usr/bin/env bash
# Multi-instance editing on the MIVE dataset with the paper's default settings.
set -e

python inference.py \
  --frames_path data/frames \
  --masks_path data/instance_mask \
  --source_caption_json data/caption/source/caption.json \
  --target_caption_json data/caption/target/caption.json \
  --output_dir outputs/primedit
