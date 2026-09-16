"""Pieces shared by compute_metrics.py and compute_cia.py."""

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

TAG_CLEANER = re.compile(r"<.*?>")
PHRASE_TAG_EXTRACTOR = re.compile(r"<[0-9]+>(.+?)<\/[0-9]+>")
PHRASE_ELEMENT_EXTRACTOR = re.compile(r">([^<]+)<")
PHRASE_SEGMENT_ID_EXTRACTOR = re.compile(r"<[0-9]+>")

CLIP_INPUT_SIZE = {"RN50x4": 288, "RN50x16": 384, "RN50x64": 448, "ViT-L/14@336px": 336}


class ClipScorer(nn.Module):
    """Normalised CLIP embeddings, and similarities between them."""

    def __init__(self, name="ViT-L/14@336px", download_root="."):
        super().__init__()
        self.size = CLIP_INPUT_SIZE.get(name, 224)
        self.model, _ = clip.load(name, device="cpu", download_root=download_root)
        self.model.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor((0.48145466, 0.4578275, 0.40821073)))
        self.register_buffer("std", torch.tensor((0.26862954, 0.26130258, 0.27577711)))

    def encode_text(self, text):
        text = clip.tokenize(text, truncate=True).to(next(self.parameters()).device)
        features = self.model.encode_text(text)
        return features / features.norm(dim=1, keepdim=True)

    def encode_image(self, image):  # input images in range [0, 1]
        image = F.interpolate(image.float(), size=self.size, mode="bicubic", align_corners=False)
        image = (image - self.mean.view(1, 3, 1, 1)) / self.std.view(1, 3, 1, 1)
        features = self.model.encode_image(image)
        return features / features.norm(dim=1, keepdim=True)

    def image_similarity(self, image_0, image_1):
        return self.encode_image(image_0) @ self.encode_image(image_1).T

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


def load_binary_mask(mask_path):
    return np.array(Image.open(mask_path).convert("L")) == 255


def crop_instance(frame, mask_path):
    """Crop to the mask bounding box, then pad back to square."""
    cropped = pad_to_square(frame.crop(get_mask_corner(load_binary_mask(mask_path))))
    cropped = torch.from_numpy(np.array(cropped, dtype=np.uint8)).permute(2, 0, 1)
    return cropped.float() / 255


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


def load_global_captions(caption_path):
    """video_id -> whole-video caption, with the instance tags stripped out."""
    with open(caption_path) as f:
        caption_data = json.load(f)
    return {c["video_id"]: re.sub(TAG_CLEANER, "", c["text"]) for c in caption_data}


def edited_segment_ids(source_captions, target_captions):
    """Segment ids whose target phrase differs from the source one."""
    return [
        segment_id
        for segment_id, caption in target_captions.items()
        if caption != source_captions.get(segment_id)
    ]


def find_frame_paths(directory):
    return sorted(glob(os.path.join(directory, "*.png")) + glob(os.path.join(directory, "*.jpg")))
