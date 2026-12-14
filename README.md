<div align="center">

  <h1>
    <picture><source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg"><img src="assets/logo.svg" alt="PRIMEdit" width="440"></picture><br>
    Probability Redistribution for Instance-aware Multi-object Video Editing with a New Benchmark Dataset<br>
    IEEE TPAMI
  </h1>

  <h4 style="margin: 15px 0; color: #2c3e50;">
    🚀 A zero-shot multi-instance video editing framework: one mask and one caption per object, no training, no global edit caption.
  </h4>

  [![ArXiv](https://img.shields.io/badge/arXiv-2412.12877-b31b1b.svg)](https://arxiv.org/abs/2412.12877)
  [![Project Page](https://img.shields.io/badge/Project-Page-green)](https://kaist-viclab.github.io/primedit-site/)
  [![Dataset](https://img.shields.io/badge/Dataset-Google%20Drive-blue)](https://drive.google.com/file/d/1JByzWLx2U0ezr8GOMUkqcOv0Tr3Wcka-/view?usp=sharing)
  [![Previous Version](https://img.shields.io/badge/Previous-MIVE-blue)](https://kaist-viclab.github.io/mive-site/)

</div>

<div align="center">
  <b>
    <a href="https://sateodoro.github.io">Samuel Teodoro</a><sup>1*</sup>,
    <a href="https://agusgun.github.io">Agus Gunawan</a><sup>1*</sup>,
    <a href="https://sites.google.com/view/sooyekim">Soo Ye Kim</a><sup>2</sup>,
    <a href="https://sites.google.com/view/ozbro">Jihyong Oh</a><sup>3&dagger;</sup>,
    <a href="https://viclab.kaist.ac.kr/professor">Munchurl Kim</a><sup>1&dagger;</sup>
  </b>
  <br>
  <span style="font-size: 1em; color: #555;"><sup>1</sup>KAIST, <sup>2</sup>Adobe Research, <sup>3</sup>Chung-Ang University</span>
  <br>
  <span style="font-size: 0.9em; color: #777;"><sup>*</sup>Equal Contribution, <sup>&dagger;</sup>Co-Corresponding Authors</span>
</div>

<br>

## 💿 Introduction

PRIMEdit edits **multiple objects in a single video at once**. You supply one mask and one
caption per instance; each instance changes as asked and the rest of the frame does not.

Two modules do the work:

- **IPR** (Instance-centric Probability Redistribution) keeps each edit inside its own mask.
- **DMS** (Disentangled Multi-instance Sampling) stops one instance's edit from leaking onto another.

Neither requires training or per-video optimization, and unlike prior multi-instance methods,
PRIMEdit needs no global edit caption describing the whole scene.

## 📑 Table of Contents

- [🔥 News](#-news)
- [🔧 Quick Start](#-quick-start)
- [🗂 Repository Layout](#-repository-layout)
- [📁 Data Format](#-data-format)
- [🚀 Inference](#-inference)
- [📊 Evaluation](#-evaluation)
- [🩺 Troubleshooting](#-troubleshooting)
- [🚧 TODO](#-todo)
- [🙏 Acknowledgments](#-acknowledgments)
- [📜 License](#-license)
- [📮 Contact](#-contact)
- [📄 Citation](#-citation)

## 🔥 News

- **2026.11**: 📄 PRIMEdit is published in **IEEE TPAMI**, vol. 48, no. 11! Read it [here](https://doi.org/10.1109/TPAMI.2026.3722239).
- **2026.09.16**: 📊 We released the evaluation code for all nine metrics reported in the paper. See [Evaluation](#-evaluation).
- **2026.08.10**: 📚 We released the **MIVE Dataset**! Download it [here](https://drive.google.com/file/d/1JByzWLx2U0ezr8GOMUkqcOv0Tr3Wcka-/view?usp=sharing).
- **2026.08.10**: 🎉 We released the PRIMEdit inference code.
- **2026.08.07**: 🎉 PRIMEdit was accepted to **IEEE TPAMI**!

## 🔧 Quick Start

1.  **Clone the repository:**

    ```bash
    git clone https://github.com/KAIST-VICLab/PRIMEdit.git
    cd PRIMEdit
    ```

2.  **Install dependencies:**

    ```bash
    # 1. Create and activate a conda environment
    conda create -n primedit python=3.10
    conda activate primedit

    # 2. Install PyTorch (choose the build matching your CUDA)
    pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121

    # 3. Install the remaining dependencies
    pip install -r requirements.txt
    ```

3.  **Download models:**

    ```bash
    python download_weights.py
    ```

    This fetches about 8.5 GB into `~/.cache/huggingface`:

    | Model | Used for |
    |---|---|
    | [Realistic Vision V5.1](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE) | Base text-to-image model |
    | [AnimateDiff motion adapter v1.5.3](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-3) | Temporal layers |
    | [ControlNet v1.1 depth](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth) | Depth conditioning |
    | [sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) | VAE |
    | [Annotators](https://huggingface.co/lllyasviel/Annotators) | ZoeDepth depth maps |

    To store them somewhere else, set `HF_HOME` before downloading, and keep it set when you run
    `inference.py`:

    ```bash
    export HF_HOME=/path/to/cache
    ```

4.  **Download the MIVE dataset:**

    ```bash
    python download_dataset.py
    ```

    This fetches `MIVE-Dataset.zip` (1.1 GB) and extracts it to `PRIMEdit/MIVE-Dataset/`, which
    is where `inference.py` and the `evaluation/` scripts look by default. The archive holds
    200 videos: 3,633 frames and 27,741 instance masks.

    Options: `--output_dir` extracts it somewhere else, `--keep_archive` keeps the zip, and `--force`
    downloads it again. If you move the dataset, pass its paths to `inference.py` and
    `--dataset_root` to the evaluation scripts.

    To download it by hand instead, grab
    [`MIVE-Dataset.zip`](https://drive.google.com/file/d/1JByzWLx2U0ezr8GOMUkqcOv0Tr3Wcka-/view?usp=sharing)
    and unzip it in the repository root.

## 🗂 Repository Layout

```bash
PRIMEdit/
├─ inference.py                      # Entry point: edits every video in a directory
├─ download_weights.py               # Optional cache warm-up; single source of model ids
├─ download_dataset.py               # Fetches and unpacks MIVE-Dataset/
├─ primedit/
│  ├─ pipeline.py                    # PRIMEditPipeline: DMS sampling loop, re-inversion, latent fusion
│  ├─ attention_processor.py         # IPR: cross-attention probability redistribution
│  └─ utils.py                       # Caption tag parsing and per-instance mask loading
├─ evaluation/
│  ├─ compute_metrics.py             # All nine metrics reported in the paper
│  ├─ compute_cia.py                 # Cross-Instance Accuracy (CIA) Score on its own
│  └─ metrics_common.py              # CLIP scorer, instance crop, caption and mask readers
├─ scripts/
│  └─ run_inference.sh               # Multi-instance editing with paper defaults
├─ MIVE-Dataset/                     # Unzipped MIVE dataset (see Quick Start step 4)
└─ requirements.txt
```

## 📁 Data Format

`inference.py` reads the dataset from `MIVE-Dataset/` by default:

```bash
MIVE-Dataset/
├─ frames/
│  └─ <video_id>/                    # 00000000.png, 00000001.png, ... (sorted order matters)
├─ instance_mask/
│  └─ <video_id>/
│     └─ <tag>-<class>-<id>/         # e.g. 13158411-person-60, one .png per frame
├─ caption/
│  ├─ source/caption.json            # source captions with instance tags
│  └─ target/caption.json            # target captions, same tags, edited nouns
└─ panoptic_gt.json                  # panoptic ground truth, used for evaluation
```

### Dataset Statistics

- **Videos:** 200
- **Frames:** 3,633 (12 to 46 per video)
- **Instance masks:** 27,741
- **Objects per video:** 3 to 25
- **Edited objects per video:** 1 to 20

The paper groups the videos by number of edited objects:

- **Easy:** all 200 videos, editing only the largest object
- **Medium:** 116 videos with 1 to 3 edited objects
- **Hard:** 66 videos with 4 to 7
- **eXtreme:** 18 videos with more than 7

### Using Your Own Data

To use your own data, keep this layout and pass `--frames_path`, `--masks_path`,
`--source_caption_json` and `--target_caption_json`.

Both caption files are JSON lists of `{"video_id": ..., "text": ...}`. Instances are marked
inline with numeric tags, and the **same tag numbers must appear in both files**:

```json
[
  {"video_id": "1014_rzVzaDhIkzo",
   "text": "A <13158411>man</13158411> plays an <13958912>electric guitar</13958912>."}
]
```

The target file repeats those tags with the edited nouns, e.g. `<13158411>statue</13158411>`.
A tag is matched to its mask directory by substring, so each tag number must appear in exactly
one directory name under that video. Instances whose target phrase equals their source phrase
are treated as unedited and skipped.

```bash
python inference.py \
  --frames_path my_data/frames \
  --masks_path my_data/instance_mask \
  --source_caption_json my_data/caption/source/caption.json \
  --target_caption_json my_data/caption/target/caption.json \
  --output_dir outputs/my_data
```

Before running, check that:

- frames and masks are `.png` files; other formats are ignored
- frames are square, since they are resized to 512x512 without cropping
- masks are white (255) on the object and black (0) elsewhere
- every edited object has a mask for every frame used (up to 32); otherwise the video is skipped

## 🚀 Inference

```bash
sh scripts/run_inference.sh
```

or directly. With the dataset unzipped at `MIVE-Dataset/`, every data path is already the
default:

```bash
python inference.py --output_dir outputs/primedit
```

To try a single video first:

```bash
python inference.py --video_ids 1014_rzVzaDhIkzo --output_dir outputs/primedit
```

In this clip, the man becomes a statue, the electric guitar an acoustic guitar, and the woman a
princess, among other edits.

Each video gets its own folder:

```bash
outputs/primedit/
└─ <video_id>/
   ├─ edited_frames/                 # 00000000.png, 00000001.png, ... (512x512)
   ├─ <video_id>.gif                 # source clip
   └─ <video_id>_edited.gif          # edited clip
```

Clips longer than 32 frames are cut to the first 32.

Useful arguments:

| Argument | Default | Meaning |
|---|---|---|
| `--video_ids` | all | Edit only the listed video ids |
| `--ipr_steps_ratio` | `0.1` | Fraction of denoising steps applying **IPR**. `0.0` disables IPR |
| `--lambda_warmup` | `0.5` | λ: warm-up amplitude for the SOS probability moved onto the instance phrase |
| `--lambda_r` | `0.5` | λ_r: share of λ_S redistributed to the text tokens vs the end token |
| `--sns_steps_ratio` | `0.4` | Fraction of denoising steps using Series Noise Sampling before switching to PNS |
| `--reinversion_steps` | `2` | *l*: re-inversion steps in **DMS** |
| `--guidance_scale` | `12.5` | Classifier-free guidance; must be `> 1.0` |
| `--controlnet_scale` | `0.4` | Depth ControlNet conditioning strength |
| `--num_inference_steps` | `50` | Denoising steps (*T* in the paper) |
| `--num_inversion_steps` | `100` | Inversion steps |
| `--seed` | `42` | Random seed |
| `--device` | `cuda:0` | GPU to run on; CPU is not supported |

To use several GPUs, start one process per GPU and give each a different set of videos:

```bash
python inference.py --device cuda:0 --video_ids 1014_rzVzaDhIkzo 1019_OfA5_-Seg_c &
python inference.py --device cuda:1 --video_ids 1020_Pf2hmFeUsbY &
wait
```

Finished videos are not skipped: running a video again overwrites its results.

## 📊 Evaluation

`evaluation/compute_metrics.py` computes every metric reported in the paper on a directory of
edited videos:

```bash
python evaluation/compute_metrics.py \
  --edited_frames_root outputs/primedit \
  --output_dir outputs/scores/primedit
```

| | Metric | What it measures |
|---|---|---|
| GTC ↑ | Global Temporal Consistency | CLIP similarity between consecutive edited frames. |
| GTF ↑ | Global Textual Faithfulness | CLIP similarity between each frame and the global target caption. |
| FA ↑ | Frame Accuracy | Fraction of frames closer to the global target caption than to the source caption. |
| LTC ↑ | Local Temporal Consistency | Same as GTC, on each edited instance cropped to its mask. |
| LTF ↑ | Local Textual Faithfulness | CLIP similarity between each cropped instance and its target instance caption. |
| IA ↑ | Instance Accuracy | Fraction of instances closer to their target instance caption than to their source caption. |
| CIA ↑ | **Cross-Instance Accuracy (ours)** | Fraction of instances whose best-matching caption is their own. |
| SSIM ↑ | Background structural similarity | Structural similarity outside the edited instances. |
| LPIPS ↓ | Background perceptual distance | Perceptual distance outside the edited instances. |

Only instances whose target phrase differs from their source phrase are scored; the rest were
never asked to change. The local metrics crop each instance to the bounding box of its
ground-truth mask and pad it back to square, while SSIM and LPIPS compare the edited and source
frames with all edited instances blacked out. Every metric is averaged within a video and then
over videos, matching the paper's protocol. The script writes the aggregate and per-video score
files to `--output_dir`, and `--output_json` gives the same numbers as JSON.

```bash
outputs/scores/primedit/
├─ primedit.txt                      # average over all videos, one column per metric
└─ per_video_results/
   └─ <video_id>.txt                 # the nine scores of one video
```

The aggregate file is named after the `--output_dir` folder.

Useful arguments:

| Argument | Default | Meaning |
|---|---|---|
| `--edited_frames_root` | `outputs/primedit` | Folder holding the edited videos |
| `--video_ids` | all | Score only the listed video ids |
| `--max_frames` | `32` | Score at most this many frames per video |
| `--clip_download_root` | `.` | Where the CLIP checkpoint is stored |
| `--lpips_net` | `alex` | LPIPS backbone |
| `--device` | `cuda:0` | Device for CLIP |
| `--lpips_device` | `cpu` | Device for LPIPS; keep `cpu` to match the paper |

To score another method, save its edited frames as `<root>/<video_id>/*.png`, using the MIVE video
ids and the same frame order as the source, then pass an empty `--frames_subdir`. Frames must be
512x512, the size of the dataset's frames and masks; the script does not resize them.

```bash
python evaluation/compute_metrics.py \
  --edited_frames_root outputs/other_method \
  --frames_subdir "" \
  --output_dir outputs/scores/other_method
```

To compute only the **CIA Score**, run the command below. This work introduces the metric to
penalize editing leakage: each cropped instance is scored against the target captions of *all*
edited instances in the video, and counts as correct only when the best match is its own caption.

```bash
python evaluation/compute_cia.py \
  --edited_frames_root outputs/primedit \
  --output_json outputs/cia.json
```

The CLIP ViT-L/14@336px checkpoint (934 MB) is downloaded on first use into `--clip_download_root`,
which is the current folder by default. Point it at an existing copy to skip the download.

Both scripts read the ground-truth masks and captions from `--dataset_root` and score at most
`--max_frames` frames per video (32, as `inference.py` edits). `compute_metrics.py` also runs LPIPS
on `--lpips_device` (CPU, which is what the reported numbers were computed on).

## 🩺 Troubleshooting

- **`SKIPPING: N target caption(s) but M mask directory match(es)`**: each edited tag must appear
  in exactly one mask folder name. Check for a missing folder, or a tag number contained in another.
- **`SKIPPING: instance(s) ... have fewer mask frames`**: add a mask for every frame used, up to 32.
- **`--sns_steps_ratio ... must exceed --reinversion_steps`**: raise `--sns_steps_ratio` or
  `--num_inference_steps`, or lower `--reinversion_steps`.
- **`CUDA is not available`**: install the PyTorch build that matches your CUDA version.
- **A video was edited, but some objects did not change**: objects whose source and target phrases
  are the same are left alone on purpose.

## 🚧 TODO

- [x] Release paper.
- [x] Release inference code.
- [x] Release the MIVE dataset.
- [x] Release evaluation code for the CIA Score.
- [x] Release evaluation code for all the metrics reported in the paper.

## 🙏 Acknowledgments

We thank the open-source community, in particular
[AnimateDiff](https://github.com/guoyww/AnimateDiff),
[ControlNet](https://github.com/lllyasviel/ControlNet),
[Diffusers](https://github.com/huggingface/diffusers),
[ZoeDepth](https://github.com/isl-org/ZoeDepth),
[CLIP](https://github.com/openai/CLIP),
[LPIPS](https://github.com/richzhang/PerceptualSimilarity) and
[DenseDiffusion](https://github.com/naver-ai/DenseDiffusion),
whose work this implementation builds on.

## 📜 License

This project is licensed under the [Apache License 2.0](LICENSE).

## 📮 Contact

For any questions, please feel free to reach out to Samuel Teodoro
[@sateodoro](https://github.com/sateodoro), email: sateodoro@kaist.ac.kr

## 📄 Citation

If you find our work useful, please consider citing:

```bibtex
@article{teodoro2026primedit,
  title={{PRIMEdit}: Probability Redistribution for Instance-aware Multi-object Video Editing with a New Benchmark Dataset},
  author={Teodoro, Samuel and Gunawan, Agus and Kim, Soo Ye and Oh, Jihyong and Kim, Munchurl},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume={48},
  number={11},
  pages={15571--15588},
  year={2026},
  doi={10.1109/TPAMI.2026.3722239}
}
```
