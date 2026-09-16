"""The nine metrics reported in the paper.

GTC, GTF and FA score whole frames; LTC, LTF, IA and CIA score each edited
instance cropped to its ground-truth mask; SSIM and LPIPS compare the edited
and source frames with the edited instances masked out. Scores are averaged
over frames, then over videos, matching the paper's protocol.

Usage:
    python evaluation/compute_metrics.py --edited_frames_root outputs/primedit \
        --output_dir outputs/scores/primedit
"""

import argparse
import json
import os

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity as ssim

from metrics_common import (
    ClipScorer,
    crop_instance,
    edited_segment_ids,
    find_frame_paths,
    load_binary_mask,
    load_global_captions,
    load_instance_captions,
    load_mask_paths,
)

# key, column name, acronym. The first two match the paper's score files.
METRICS = [
    ("clip_global_frame_consistency", "CLIP Global Temporal Consistency", "GTC"),
    ("clip_global_textual_faithfulness", "CLIP Global Textual Faithfulness", "GTF"),
    ("clip_frame_accuracy_scores", "CLIP Frame Accuracy", "FA"),
    ("clip_local_frame_consistency", "CLIP Local Temporal Consistency", "LTC"),
    ("clip_local_textual_faithfulness", "CLIP Local Textual Faithfulness", "LTF"),
    ("clip_instance_accuracy_scores", "CLIP Instance Accuracy", "IA"),
    ("clip_cia_scores", "CLIP Cross-Instance Accuracy", "CIA"),
    ("background_ssim", "SSIM", "SSIM"),
    ("background_lpips", "LPIPS", "LPIPS"),
]


def mean_or_none(scores):
    return sum(scores) / len(scores) if scores else None


def load_frames(frame_paths):
    """Frames as PIL images, and as (3, H, W) float tensors in [0, 1]."""
    frames_pil, frames = [], []
    for frame_path in frame_paths:
        image = Image.open(frame_path).convert("RGB")
        frames_pil.append(image)
        array = torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1)
        frames.append(array.float() / 255)
    return frames_pil, frames


def embed_frames(frames, clip_model, device):
    """One embedding per frame, shared by GTC, GTF and FA."""
    embeddings = []
    for frame in frames:
        with torch.no_grad():
            embeddings.append(clip_model.encode_image(frame[None].to(device)))
    return embeddings


def embed_instance_crops(frames_pil, mask_paths, segment_ids, clip_model, device):
    """frame index -> segment id -> embedding of the cropped instance.

    An empty mask crops to a degenerate box, stored as None.
    """
    embeddings = []
    for idx_frame, frame in enumerate(frames_pil):
        per_segment = {}
        for segment_id in segment_ids:
            cropped = crop_instance(frame, mask_paths[idx_frame][segment_id])
            if cropped.shape[1] > 0 and cropped.shape[2] > 0:
                with torch.no_grad():
                    per_segment[segment_id] = clip_model.encode_image(cropped[None].to(device))
            else:
                per_segment[segment_id] = None
        embeddings.append(per_segment)
    return embeddings


def background_scores(frames_pil, source_frames_pil, mask_paths, segment_ids, lpips_fn, lpips_device):
    """SSIM and LPIPS with every edited instance blacked out in both frames."""
    ssim_scores, lpips_scores = [], []
    for idx_frame, edited_frame in enumerate(frames_pil):
        edited_image = np.array(edited_frame)
        source_image = np.array(source_frames_pil[idx_frame])

        edited_mask = np.zeros(edited_image.shape[:2], dtype=bool)
        for segment_id in segment_ids:
            edited_mask |= load_binary_mask(mask_paths[idx_frame][segment_id])

        edited_image[edited_mask] = 0
        source_image[edited_mask] = 0

        # uint8 inputs, so the full 0-255 span
        ssim_scores.append(ssim(source_image, edited_image, channel_axis=-1, data_range=255))

        edited_tensor = torch.tensor(edited_image, dtype=torch.float32) / 255.0 * 2 - 1
        source_tensor = torch.tensor(source_image, dtype=torch.float32) / 255.0 * 2 - 1
        with torch.no_grad():
            distance = lpips_fn(
                edited_tensor.permute(2, 0, 1)[None].to(lpips_device),
                source_tensor.permute(2, 0, 1)[None].to(lpips_device),
            )
        lpips_scores.append(distance.item())
    return ssim_scores, lpips_scores


def compute_video_metrics(
    frame_paths,
    source_frame_paths,
    mask_paths,
    source_captions,
    target_captions,
    global_source_caption,
    global_target_caption,
    clip_model,
    lpips_fn,
    device,
    lpips_device,
):
    """All nine metrics for one video, or None if nothing in it is edited."""
    segment_ids = edited_segment_ids(source_captions, target_captions)
    if not segment_ids:
        return None

    frames_pil, frames = load_frames(frame_paths)
    source_frames_pil, _ = load_frames(source_frame_paths)

    frame_embeddings = embed_frames(frames, clip_model, device)
    crop_embeddings = embed_instance_crops(frames_pil, mask_paths, segment_ids, clip_model, device)

    with torch.no_grad():
        global_source_embedding = clip_model.encode_text([global_source_caption])
        global_target_embedding = clip_model.encode_text([global_target_caption])
        local_source_embeddings = {
            segment_id: clip_model.encode_text([source_captions[segment_id]]) for segment_id in segment_ids
        }
        local_target_embeddings = {
            segment_id: clip_model.encode_text([target_captions[segment_id]]) for segment_id in segment_ids
        }
        # CIA needs every crop scored against all the target captions
        cia_caption_embeddings = clip_model.encode_text([target_captions[s] for s in segment_ids])

    # GTC: consecutive whole frames
    gtc = [
        (frame_embeddings[i] @ frame_embeddings[i + 1].T).item()
        for i in range(len(frames) - 1)
    ]

    # GTF and FA: whole frames against the global captions
    gtf, frame_accuracy = [], []
    for embedding in frame_embeddings:
        gtf.append((embedding @ global_target_embedding.T).item())
        source_score = (embedding @ global_source_embedding.T).item()
        frame_accuracy.append(1 if gtf[-1] > source_score else 0)

    # LTC: consecutive crops of the same instance
    ltc = []
    for idx_frame in range(len(frames) - 1):
        for segment_id in segment_ids:
            current = crop_embeddings[idx_frame][segment_id]
            following = crop_embeddings[idx_frame + 1][segment_id]
            if current is not None and following is not None:
                ltc.append((current @ following.T).item())

    # LTF and IA: each crop against its own source and target caption
    ltf, instance_accuracy = [], []
    for per_segment in crop_embeddings:
        for segment_id in segment_ids:
            embedding = per_segment[segment_id]
            if embedding is None:
                continue
            target_score = (embedding @ local_target_embeddings[segment_id].T).item()
            source_score = (embedding @ local_source_embeddings[segment_id].T).item()
            ltf.append(target_score)
            instance_accuracy.append(1 if target_score > source_score else 0)

    # CIA: winner-takes-all per row of the instance-by-caption matrix
    cia = []
    for per_segment in crop_embeddings:
        rows = []
        for segment_id in segment_ids:
            embedding = per_segment[segment_id]
            if embedding is not None:
                rows.append(embedding @ cia_caption_embeddings.T)
            else:
                rows.append(torch.zeros(1, len(segment_ids), device=device, dtype=cia_caption_embeddings.dtype))
        similarity = torch.cat(rows, dim=0).softmax(dim=-1)
        winners = torch.zeros_like(similarity)
        winners.scatter_(1, similarity.argmax(dim=-1, keepdim=True), 1)
        cia.append(torch.diag(winners).mean().item())

    ssim_scores, lpips_scores = background_scores(
        frames_pil, source_frames_pil, mask_paths, segment_ids, lpips_fn, lpips_device
    )

    return {
        "clip_global_frame_consistency": mean_or_none(gtc),
        "clip_global_textual_faithfulness": mean_or_none(gtf),
        "clip_frame_accuracy_scores": mean_or_none(frame_accuracy),
        "clip_local_frame_consistency": mean_or_none(ltc),
        "clip_local_textual_faithfulness": mean_or_none(ltf),
        "clip_instance_accuracy_scores": mean_or_none(instance_accuracy),
        "clip_cia_scores": mean_or_none(cia),
        "background_ssim": mean_or_none(ssim_scores),
        "background_lpips": mean_or_none(lpips_scores),
    }


def write_scores(output_dir, per_video, aggregate):
    """Write the score files in the layout used for the paper."""
    name = os.path.basename(os.path.normpath(output_dir))
    os.makedirs(os.path.join(output_dir, "per_video_results"), exist_ok=True)

    for video_id, scores in per_video.items():
        with open(os.path.join(output_dir, "per_video_results", f"{video_id}.txt"), "w") as f:
            for key, _, _ in METRICS:
                f.write(f"{key}\t:\t{scores[key]}\n")

    with open(os.path.join(output_dir, f"{name}.txt"), "w") as f:
        f.write("".join(f"{column}\t" for _, column, _ in METRICS) + "\n")
        f.write("".join(f"{aggregate[key]}\t" for key, _, _ in METRICS) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--edited_frames_root", type=str, default="outputs/primedit",
                        help="directory of <video_id>/<frames_subdir>/*.png edited frames")
    parser.add_argument("--frames_subdir", type=str, default="edited_frames",
                        help="per-video subdirectory holding the edited frames ('' if none)")
    parser.add_argument("--dataset_root", type=str, default="MIVE-Dataset",
                        help="MIVE dataset root holding frames/, instance_mask/, caption/ and panoptic_gt.json")
    parser.add_argument("--max_frames", type=int, default=32,
                        help="score at most this many frames per video, matching inference.py")
    parser.add_argument("--clip_model", type=str, default="ViT-L/14@336px")
    parser.add_argument("--clip_download_root", type=str, default=".",
                        help="directory holding (or receiving) the CLIP checkpoint")
    parser.add_argument("--lpips_net", type=str, default="alex")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="optional directory for the aggregate and per-video score files")
    parser.add_argument("--output_json", type=str, default=None,
                        help="optional path to write per-video and aggregate scores as JSON")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--lpips_device", type=str, default="cpu",
                        help="LPIPS ran on CPU for the reported numbers; keep it there to reproduce them")
    parser.add_argument("--video_ids", type=str, nargs="*", default=None)
    return parser.parse_args()


def main():
    opt = parse_args()

    with open(os.path.join(opt.dataset_root, "panoptic_gt.json")) as f:
        panoptic_gt = json.load(f)
    all_video_mask_path = load_mask_paths(panoptic_gt, os.path.join(opt.dataset_root, "instance_mask"))
    source_captions = load_instance_captions(os.path.join(opt.dataset_root, "caption/source/caption.json"))
    target_captions = load_instance_captions(os.path.join(opt.dataset_root, "caption/target/caption.json"))
    global_source_captions = load_global_captions(os.path.join(opt.dataset_root, "caption/source/caption.json"))
    global_target_captions = load_global_captions(os.path.join(opt.dataset_root, "caption/target/caption.json"))

    clip_model = ClipScorer(opt.clip_model, opt.clip_download_root).to(opt.device)
    lpips_fn = lpips.LPIPS(net=opt.lpips_net).to(opt.lpips_device)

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
        frame_paths = frame_paths[: opt.max_frames]
        source_frame_paths = find_frame_paths(os.path.join(opt.dataset_root, "frames", video_id))[: len(frame_paths)]

        scores = compute_video_metrics(
            frame_paths,
            source_frame_paths,
            all_video_mask_path[video_id],
            source_captions[video_id],
            target_captions[video_id],
            global_source_captions[video_id],
            global_target_captions[video_id],
            clip_model,
            lpips_fn,
            opt.device,
            opt.lpips_device,
        )
        if scores is None:
            print(f"[{i}/{len(video_ids)}] {video_id}: no edited instances, skipping")
            continue
        missing = [key for key, _, _ in METRICS if scores[key] is None]
        if missing:
            print(f"[{i}/{len(video_ids)}] {video_id}: no samples for {', '.join(missing)}, skipping")
            continue

        per_video[video_id] = scores
        summary = "  ".join(f"{acronym} {scores[key]:.4f}" for key, _, acronym in METRICS)
        print(f"[{i}/{len(video_ids)}] {video_id}: {summary}")

    if not per_video:
        raise SystemExit(f"No videos scored under {opt.edited_frames_root}")

    aggregate = {
        key: sum(scores[key] for scores in per_video.values()) / len(per_video)
        for key, _, _ in METRICS
    }

    print(f"\nScores over {len(per_video)} videos:")
    for key, _, acronym in METRICS:
        print(f"  {acronym:<6} {aggregate[key]:.10f}")

    if opt.output_dir:
        write_scores(opt.output_dir, per_video, aggregate)
        print(f"Wrote {opt.output_dir}")
    if opt.output_json:
        os.makedirs(os.path.dirname(opt.output_json) or ".", exist_ok=True)
        with open(opt.output_json, "w") as f:
            json.dump({"aggregate": aggregate, "num_videos": len(per_video), "per_video": per_video}, f, indent=2)
        print(f"Wrote {opt.output_json}")


if __name__ == "__main__":
    main()
