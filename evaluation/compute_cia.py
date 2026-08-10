"""Cross-Instance Accuracy (CIA) Score.

For each frame, every edited instance is cropped by its ground-truth mask and
scored with CLIP against the target captions of *all* edited instances in that
video, giving an m x m similarity matrix. Each row is binarised winner-takes-all,
and CIA is the mean of the diagonal: the fraction of instances whose best
matching caption is its own. Scores are averaged over frames, then over videos.

Usage:
    python evaluation/compute_cia.py --edited_frames_root outputs/primedit
"""

import argparse
import json
import os
import re
from glob import glob

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn

import clip

PHRASE_TAG_EXTRACTOR = re.compile(r"<[0-9]+>(.+?)<\/[0-9]+>")
PHRASE_ELEMENT_EXTRACTOR = re.compile(r">([^<]+)<")
PHRASE_SEGMENT_ID_EXTRACTOR = re.compile(r"<[0-9]+>")


class ClipTextualFaithfulness(nn.Module):
    def __init__(self, name="ViT-L/14@336px", download_root="."):
        super().__init__()
        self.size = {"RN50x4": 288, "RN50x16": 384, "RN50x64": 448, "ViT-L/14@336px": 336}.get(name, 224)
        self.model, _ = clip.load(name, device="cpu", download_root=download_root)
        self.model.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor((0.48145466, 0.4578275, 0.40821073)))
        self.register_buffer("std", torch.tensor((0.26862954, 0.26130258, 0.27577711)))

    def encode_text(self, text):
        text = clip.tokenize(text, truncate=True).to(next(self.parameters()).device)
        features = self.model.encode_text(text)
        return features / features.norm(dim=1, keepdim=True)

    def encode_image(self, image):
        image = F.interpolate(image.float(), size=self.size, mode="bicubic", align_corners=False)
        image = (image - self.mean.view(1, 3, 1, 1)) / self.std.view(1, 3, 1, 1)
        features = self.model.encode_image(image)
        return features / features.norm(dim=1, keepdim=True)

    def forward(self, image, text):
        return self.encode_image(image) @ self.encode_text(text).T


def pad_to_square(image):
    width, height = image.size
    side = max(width, height)
    left = (side - width) // 2
    top = (side - height) // 2
    return ImageOps.expand(image, (left, top, side - width - left, side - height - top), fill=0)


def first_nonzero(mask, axis, invalid_val=-1):
    return np.where(mask.any(axis=axis), mask.argmax(axis=axis), invalid_val)


def last_nonzero(mask, axis, invalid_val=-1):
    val = mask.shape[axis] - np.flip(mask, axis=axis).argmax(axis=axis) - 1
    return np.where(mask.any(axis=axis), val, invalid_val)


def get_mask_corner(crop_mask):
    top = first_nonzero(crop_mask, axis=0)
    top = np.min(top[top >= 0]) if len(top[top >= 0]) > 0 else 0
    bottom = last_nonzero(crop_mask, axis=0)
    bottom = np.max(bottom[bottom >= 0]) if len(bottom[bottom >= 0]) > 0 else 0
    left = first_nonzero(crop_mask, axis=1)
    left = np.min(left[left >= 0]) if len(left[left >= 0]) > 0 else 0
    right = last_nonzero(crop_mask, axis=1)
    right = np.max(right[right >= 0]) if len(right[right >= 0]) > 0 else 0
    return (left, top, right, bottom)


def load_mask_paths(panoptic_gt, instance_mask_root):
    """video_id -> frame index -> segment id -> mask path."""
    categories = {c["id"]: c for c in panoptic_gt["categories"]}
    all_video_mask_path = {}
    for video_annotation in panoptic_gt["annotations"]:
        video_id = video_annotation["video_id"]
        per_frame = {}
        for idx_frame, frame_annotation in enumerate(video_annotation["annotations"]):
            filename = frame_annotation["file_name"]
            per_segment = {}
            for info in frame_annotation["segments_info"]:
                category = categories[info["category_id"]]
                directory = f"{info['id']}-{category['name'].lower()}-{info['category_id']}"
                per_segment[info["id"]] = os.path.join(instance_mask_root, video_id, directory, filename)
            per_frame[idx_frame] = per_segment
        all_video_mask_path[video_id] = per_frame
    return all_video_mask_path


def load_instance_captions(caption_path):
    """video_id -> segment id -> instance caption."""
    with open(caption_path) as f:
        caption_data = json.load(f)
    per_video = {}
    for caption in caption_data:
        per_segment = {}
        for phrase in re.finditer(PHRASE_TAG_EXTRACTOR, caption["text"]):
            tagged = phrase.group()
            segment_id = int(re.findall(PHRASE_SEGMENT_ID_EXTRACTOR, tagged)[0][1:-1])
            per_segment[segment_id] = re.findall(PHRASE_ELEMENT_EXTRACTOR, tagged)[0]
        per_video[caption["video_id"]] = per_segment
    return per_video


def crop_instance(frame, mask_path):
    mask = np.array(Image.open(mask_path).convert("L")) == 255
    cropped = pad_to_square(frame.crop(get_mask_corner(mask)))
    cropped = torch.from_numpy(np.array(cropped, dtype=np.uint8, copy=False)).permute(2, 0, 1)
    return cropped.float() / 255


def compute_video_cia(frame_paths, mask_paths, source_captions, target_captions, clip_model, device):
    """Mean over frames of the per-frame diagonal hit rate."""
    edited_segments = [
        segment_id
        for segment_id, caption in target_captions.items()
        if caption != source_captions.get(segment_id)
    ]
    if not edited_segments:
        return None
    instance_captions = [target_captions[segment_id] for segment_id in edited_segments]

    frame_scores = []
    for idx_frame, frame_path in enumerate(frame_paths):
        frame = Image.open(frame_path).convert("RGB")
        rows = []
        for segment_id in edited_segments:
            cropped = crop_instance(frame, mask_paths[idx_frame][segment_id])
            if cropped.shape[1] > 0 and cropped.shape[2] > 0:
                with torch.no_grad():
                    rows.append(clip_model(cropped[None].to(device), instance_captions))
            else:
                rows.append(torch.zeros(1, len(instance_captions), device=device))
        similarity = torch.cat(rows, dim=0).softmax(dim=-1)
        winners = torch.zeros_like(similarity)
        winners.scatter_(1, similarity.argmax(dim=-1, keepdim=True), 1)
        frame_scores.append(torch.diag(winners).mean().item())
    return sum(frame_scores) / len(frame_scores)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edited_frames_root", type=str, default="outputs/primedit",
                        help="directory of <video_id>/<frames_subdir>/*.png edited frames")
    parser.add_argument("--frames_subdir", type=str, default="edited_frames",
                        help="per-video subdirectory holding the edited frames ('' if none)")
    parser.add_argument("--dataset_root", type=str, default="MIVE-Dataset",
                        help="MIVE dataset root holding instance_mask/, caption/ and panoptic_gt.json")
    parser.add_argument("--clip_model", type=str, default="ViT-L/14@336px")
    parser.add_argument("--clip_download_root", type=str, default=".",
                        help="directory holding (or receiving) the CLIP checkpoint")
    parser.add_argument("--output_json", type=str, default=None,
                        help="optional path to write per-video and aggregate scores")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--video_ids", type=str, nargs="*", default=None)
    return parser.parse_args()


def main():
    opt = parse_args()

    with open(os.path.join(opt.dataset_root, "panoptic_gt.json")) as f:
        panoptic_gt = json.load(f)
    all_video_mask_path = load_mask_paths(panoptic_gt, os.path.join(opt.dataset_root, "instance_mask"))
    source_captions = load_instance_captions(os.path.join(opt.dataset_root, "caption/source/caption.json"))
    target_captions = load_instance_captions(os.path.join(opt.dataset_root, "caption/target/caption.json"))

    clip_model = ClipTextualFaithfulness(opt.clip_model, opt.clip_download_root).to(opt.device)

    video_ids = opt.video_ids or sorted(
        d for d in os.listdir(opt.edited_frames_root)
        if os.path.isdir(os.path.join(opt.edited_frames_root, d))
    )

    per_video = {}
    for i, video_id in enumerate(video_ids, start=1):
        frame_dir = os.path.join(opt.edited_frames_root, video_id, opt.frames_subdir)
        frame_paths = sorted(glob(frame_dir + "/*.png") + glob(frame_dir + "/*.jpg"))
        if not frame_paths:
            print(f"[{i}/{len(video_ids)}] {video_id}: no frames found, skipping")
            continue
        score = compute_video_cia(
            frame_paths, all_video_mask_path[video_id],
            source_captions[video_id], target_captions[video_id], clip_model, opt.device,
        )
        if score is None:
            print(f"[{i}/{len(video_ids)}] {video_id}: no edited instances, skipping")
            continue
        per_video[video_id] = score
        print(f"[{i}/{len(video_ids)}] {video_id}: CIA = {score:.10f}")

    if not per_video:
        raise SystemExit(f"No videos scored under {opt.edited_frames_root}")
    cia = sum(per_video.values()) / len(per_video)
    print(f"\nCIA Score over {len(per_video)} videos: {cia:.10f}")

    if opt.output_json:
        os.makedirs(os.path.dirname(opt.output_json) or ".", exist_ok=True)
        with open(opt.output_json, "w") as f:
            json.dump({"cia": cia, "num_videos": len(per_video), "per_video": per_video}, f, indent=2)
        print(f"Wrote {opt.output_json}")


if __name__ == "__main__":
    main()
