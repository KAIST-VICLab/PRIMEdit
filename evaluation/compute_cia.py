"""Cross-Instance Accuracy (CIA) Score.

For each frame, every edited instance is cropped by its ground-truth mask and
scored with CLIP against the target captions of *all* edited instances in that
video, giving an m x m similarity matrix. Each row is binarised winner-takes-all,
and CIA is the mean of the diagonal: the fraction of instances whose best
matching caption is its own. Scores are averaged over frames, then over videos.

For CIA alongside the other eight metrics, use compute_metrics.py.

Usage:
    python evaluation/compute_cia.py --edited_frames_root outputs/primedit
"""

import argparse
import json
import os

import torch
from PIL import Image

from metrics_common import (
    ClipScorer,
    crop_instance,
    edited_segment_ids,
    find_frame_paths,
    load_instance_captions,
    load_mask_paths,
)


def compute_video_cia(frame_paths, mask_paths, source_captions, target_captions, clip_model, device):
    """Mean over frames of the per-frame diagonal hit rate."""
    edited_segments = edited_segment_ids(source_captions, target_captions)
    if not edited_segments:
        return None
    instance_captions = [target_captions[segment_id] for segment_id in edited_segments]
    with torch.no_grad():
        caption_embeddings = clip_model.encode_text(instance_captions)

    frame_scores = []
    for idx_frame, frame_path in enumerate(frame_paths):
        frame = Image.open(frame_path).convert("RGB")
        rows = []
        for segment_id in edited_segments:
            cropped = crop_instance(frame, mask_paths[idx_frame][segment_id])
            if cropped.shape[1] > 0 and cropped.shape[2] > 0:
                with torch.no_grad():
                    rows.append(clip_model.encode_image(cropped[None].to(device)) @ caption_embeddings.T)
            else:
                # empty mask on this frame
                rows.append(torch.zeros(1, len(instance_captions), device=device, dtype=caption_embeddings.dtype))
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
    parser.add_argument("--max_frames", type=int, default=32,
                        help="score at most this many frames per video, matching inference.py")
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

    clip_model = ClipScorer(opt.clip_model, opt.clip_download_root).to(opt.device)

    video_ids = opt.video_ids or sorted(
        d for d in os.listdir(opt.edited_frames_root)
        if os.path.isdir(os.path.join(opt.edited_frames_root, d))
    )

    per_video = {}
    for i, video_id in enumerate(video_ids, start=1):
        frame_paths = find_frame_paths(os.path.join(opt.edited_frames_root, video_id, opt.frames_subdir))
        if not frame_paths:
            print(f"[{i}/{len(video_ids)}] {video_id}: no frames found, skipping")
            continue
        score = compute_video_cia(
            frame_paths[: opt.max_frames], all_video_mask_path[video_id],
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
