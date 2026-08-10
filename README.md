<div align="center">

  <h1 style="margin: 0; font-size: 2.4em;">
    IEEE TPAMI 2026<br>
    PRIMEdit: Probability Redistribution for Instance-aware Multi-object Video Editing with a New Benchmark Dataset
  </h1>

  <h4 style="margin: 15px 0; color: #2c3e50;">
    🎯 Edit every instance &rarr; 🚫 leak into none
  </h4>

  <h4 style="margin: 15px 0; color: #2c3e50;">
    🚀 A zero-shot multi-instance video editing framework: one mask and one caption per object, no training, no global edit caption.
  </h4>

  [![ArXiv](https://img.shields.io/badge/arXiv-2412.12877-b31b1b.svg)](https://arxiv.org/abs/2412.12877)
  [![Project Page](https://img.shields.io/badge/Project-Page-green)](https://kaist-viclab.github.io/primedit-site/)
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

Neither requires training or per-video optimisation, and unlike prior multi-instance methods
PRIMEdit needs no global edit caption describing the whole scene.

## 📑 Table of Contents

- [🔥 News](#-news)
- [🔧 Quick Start](#-quick-start)
- [🗂 Repository Layout](#-repository-layout)
- [📁 Data Format](#-data-format)
- [🚀 Inference](#-inference)
- [🏆 Model Zoo](#-model-zoo)
- [🍭 Results](#-results)
- [🚧 TODO](#-todo)
- [🙏 Acknowledgments](#-acknowledgments)
- [📜 License](#-license)
- [📮 Contact](#-contact)
- [📄 Citation](#-citation)

## 🔥 News

- **2026.08.10**: 🎉 PRIMEdit was accepted to **IEEE TPAMI**!
- **2024.12.17**: 📄 The previous version, [MIVE](https://kaist-viclab.github.io/mive-site/), appeared on arXiv.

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

    **Note on timm:** the ZoeDepth annotator used for depth conditioning needs `timm==0.6.7`.
    Newer timm releases changed the BEiT backbone API and will fail at load time.

3.  **Download models:**

    Nothing to do — every weight is pulled from the Hugging Face Hub the first time you run
    inference. To warm the cache in advance (recommended on a cluster, ~8.5 GB total):

    ```bash
    python download_weights.py
    ```

    Weights land in `~/.cache/huggingface`. Set `HF_HOME` to relocate the whole Hugging Face
    directory, or `HF_HUB_CACHE` to move only the model blobs.

## 🗂 Repository Layout

```bash
PRIMEdit/
├─ inference.py                      # Entry point: edits every video in a directory
├─ download_weights.py               # Optional cache warm-up; single source of model ids
├─ primedit/
│  ├─ pipeline.py                    # PRIMEditPipeline: DMS sampling loop, re-inversion, latent fusion
│  ├─ attention_processor.py         # IPR: cross-attention probability redistribution
│  └─ utils.py                       # Caption tag parsing and per-instance mask loading
├─ scripts/
│  └─ run_inference.sh               # Multi-instance editing with paper defaults
└─ requirements.txt
```

## 📁 Data Format

`inference.py` expects frames, per-instance masks and two caption files:

```bash
data/
├─ frames/
│  └─ <video_id>/                    # 00000000.png, 00000001.png, ... (sorted order matters)
├─ instance_mask/
│  └─ <video_id>/
│     └─ <tag>-<class>-<id>/         # e.g. 13158411-person-60, one .png per frame
└─ caption/
   ├─ source/caption.json
   └─ target/caption.json
```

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

Clips are resized to 512×512 and truncated to 32 frames.

## 🚀 Inference

```bash
sh scripts/run_inference.sh
```

or directly:

```bash
python inference.py \
  --frames_path data/frames \
  --masks_path data/instance_mask \
  --output_dir outputs/primedit
```

Useful arguments:

| Argument | Default | Meaning |
|---|---|---|
| `--video_ids` | all | Edit only the listed video ids |
| `--attn_modulation_steps_percentage` | `0.1` | Fraction of steps applying **IPR**. `0.0` disables IPR |
| `--sos_factor` / `--mos_factor` | `0.5` / `0.5` | Probability moved off the start token and onto the instance phrase |
| `--cut` | `20` | Series noise sampling steps in **DMS** (must exceed `--travel_length`) |
| `--travel_length` | `2` | Re-inversion steps in **DMS** |
| `--guidance_scale` | `12.5` | Classifier-free guidance; must be `> 1.0` |
| `--controlnet_scale` | `0.4` | Depth ControlNet conditioning strength |
| `--single_instance` | off | Edit only the largest instance (ablation) |

Editing runs at 512×512 on a single GPU. The pipeline holds two UNets and two ControlNets
during IPR, so budget accordingly.

## 🏆 Model Zoo

PRIMEdit is **zero-shot** — there is no PRIMEdit checkpoint to train or download. It composes
these public models, all fetched automatically:

| Component | Hugging Face repo | Size |
|---|---|---|
| Base T2I model | [SG161222/Realistic_Vision_V5.1_noVAE](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE) | ~4.0 GB |
| Motion adapter | [guoyww/animatediff-motion-adapter-v1-5-3](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5-3) | ~1.7 GB |
| Depth ControlNet | [lllyasviel/control_v11f1p_sd15_depth](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth) | ~0.7 GB (fp16) |
| VAE | [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse) | ~0.3 GB |
| ZoeDepth annotator | [lllyasviel/Annotators](https://huggingface.co/lllyasviel/Annotators) | ~1.4 GB |

## 🍭 Results

> Please refer to our [Project Page](https://kaist-viclab.github.io/primedit-site/) for the full gallery.

*   **Multi-Instance Editing**: edit several objects in one pass, each from its own caption.
*   **Single-Instance Editing**: faithful edits without touching the background.
*   **Partial Instance Editing**: edit a region of an object, such as clothing.
*   **Videos in the Wild**: works beyond the benchmark on unconstrained footage.

## 🚧 TODO

- [x] Release paper.
- [ ] Release inference code.
- [ ] Release the MIVE dataset.
- [ ] Release evaluation code for the CIA Score.

## 🙏 Acknowledgments

We thank the open-source community, in particular
[AnimateDiff](https://github.com/guoyww/AnimateDiff),
[ControlNet](https://github.com/lllyasviel/ControlNet),
[Diffusers](https://github.com/huggingface/diffusers) and
[DenseDiffusion](https://github.com/naver-ai/DenseDiffusion),
whose work this implementation builds on.

## 📜 License

This project is licensed under the [Apache License 2.0](LICENSE).

## 📮 Contact

For any questions, please feel free to reach out to
Samuel Teodoro [@sateodoro](https://github.com/sateodoro).

## 📄 Citation

If you find our work useful, please consider citing:

```bibtex
@article{teodoro2026primedit,
  title={PRIMEdit: Probability Redistribution for Instance-aware Multi-object Video Editing with a New Benchmark Dataset},
  author={Teodoro, Samuel and Gunawan, Agus and Kim, Soo Ye and Oh, Jihyong and Kim, Munchurl},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year={2026}
}
```

<div align="center">

⭐ **If you find this project helpful, please consider giving it a star!** ⭐

</div>

## ⭐️ Star History

[![Star History Chart](https://api.star-history.com/svg?repos=KAIST-VICLab/PRIMEdit&type=Date&legend=top-left)](https://star-history.com/#KAIST-VICLab/PRIMEdit&Date)
