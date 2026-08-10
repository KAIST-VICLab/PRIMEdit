"""Download and unpack the MIVE dataset (1.1 GB)."""

import argparse
import os
import zipfile

# https://drive.google.com/file/d/1JByzWLx2U0ezr8GOMUkqcOv0Tr3Wcka-/view
FILE_ID = "1JByzWLx2U0ezr8GOMUkqcOv0Tr3Wcka-"
ARCHIVE_NAME = "MIVE-Dataset.zip"
DATASET_DIR = "MIVE-Dataset"
EXPECTED = ["frames", "instance_mask", "caption/source/caption.json",
            "caption/target/caption.json", "panoptic_gt.json"]


def download(archive_path):
    try:
        import gdown
    except ImportError:
        raise SystemExit(
            "gdown is required to fetch the dataset from Google Drive.\n"
            "  pip install gdown\n"
            f"Or download it manually from\n"
            f"  https://drive.google.com/file/d/{FILE_ID}/view\n"
            f"and place it at {archive_path}"
        )
    gdown.download(id=FILE_ID, output=archive_path, quiet=False)


def verify(dataset_path):
    missing = [p for p in EXPECTED if not os.path.exists(os.path.join(dataset_path, p))]
    if missing:
        raise SystemExit(f"Dataset at {dataset_path} is missing: {missing}")
    videos = len([
        d for d in os.listdir(os.path.join(dataset_path, "frames"))
        if os.path.isdir(os.path.join(dataset_path, "frames", d))
    ])
    print(f"Dataset ready at {dataset_path} ({videos} videos)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=str, default=".",
                        help="directory to extract MIVE-Dataset/ into")
    parser.add_argument("--keep_archive", action="store_true",
                        help="keep the downloaded .zip instead of deleting it")
    parser.add_argument("--force", action="store_true",
                        help="re-download and re-extract even if the dataset is already present")
    args = parser.parse_args()

    dataset_path = os.path.join(args.output_dir, DATASET_DIR)
    archive_path = os.path.join(args.output_dir, ARCHIVE_NAME)

    if os.path.isdir(dataset_path) and not args.force:
        print(f"{dataset_path} already exists, skipping download (use --force to redo)")
        verify(dataset_path)
        return

    os.makedirs(args.output_dir, exist_ok=True)
    if os.path.exists(archive_path) and not args.force:
        print(f"Using existing archive {archive_path}")
    else:
        print(f"Downloading {ARCHIVE_NAME} (1.1 GB) ...")
        download(archive_path)

    print(f"Extracting into {args.output_dir} ...")
    with zipfile.ZipFile(archive_path) as zf:
        zf.extractall(args.output_dir)

    if not args.keep_archive:
        os.remove(archive_path)
        print(f"Removed {archive_path}")

    verify(dataset_path)


if __name__ == "__main__":
    main()
