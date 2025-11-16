# Automated Image Curation Pipeline

This project is a robust Python pipeline designed to clean and prepare large-scale image datasets for computer vision tasks. It automgatically identifies and segregates low-quality images (e.g., blurry, poor exposure), flags potential occlusions, removes duplicates, and standardizes file structures, outputting a clean, model-ready dataset and detailed audit reports.

This pipeline was built to ensure that machine learning models are trained on high-quality, unique data, which is a critical step for improving model performance and reliability.

## 🚀 Key Features

* **Image Quality Analysis**: Checks for common issues like blur (using variance of Laplacian), improper exposure (too dark or bright), and low content (e.g., small objects, occlusions).
* **Duplicate Removal**: Identifies and removes both exact byte-for-byte duplicates and near-duplicates using perceptual hashing (optional).
* **File Standardization**: Cleans and "slugifies" filenames to remove special characters and ensure cross-system compatibility.
* **Data Splitting**: Includes a utility to create training and validation splits from a source CSV.
* **Detailed Reporting**: Generates a `manifest.csv` with a row for every image and its quality scores, and a `summary.json` with pipeline statistics.
* **Audit Trail**: Non-compliant images are not deleted but moved to a `data/review` directory, sorted by the reason they were flagged.

## 🛠️ Technology Stack

This pipeline uses the following core libraries:

* **OpenCV (`opencv-python`)**: Primary tool for image I/O, resizing, and quality checks (blur, exposure, masking).
* **Pillow (`PIL`)**: Safely opens images, handles EXIF rotation, and manages color modes.
* **NumPy**: Used for all numerical operations and array manipulation.
* **Pandas**: Manages the creation and filtering of data manifests and split CSVs.
* **scikit-image**: Provides additional image processing utilities for quality checks.
* **scikit-learn**: Used for creating data splits.
* **ImageHash**: Generates perceptual hashes to detect near-duplicate images.
* **tqdm**: Provides progress bars for long-running operations.
* **python-slugify**: Cleans and standardizes all filenames.


------
1. Create a Virtual Environment

It is highly recommended to run this project in a dedicated virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
(On Windows, activate with .venv\Scripts\activate)

2. Install Dependencies
Install all required packages using the requirements.txt (if you have one) or directly with pip:

Bash

pip install opencv-python pillow numpy pandas scikit-image ImageHash tqdm python-slugify scikit-learn
⚙️ Usage
The pipeline consists of two main scripts: one to create data splits and the main script to run the cleaning process.

1. Make Validation Splits (Optional)
This script creates a 5,000-image validation set from the main training data.

Bash

python3 make_splits.py \
  --csv data/images/trainLabels.csv \
  --images data/images/train \
  --outdir data/images \
  --val-size 5000
2. Run the Cleaning Pipeline
This is the main script. It scans the root directory, processes all images, and generates the clean output, review buckets, and reports.

Bash

python3 clean_cifar.py \
  --root data/images \
  --out data/clean \
  --reports data/reports \
  --check-near-dups 0
--root: Path to the source dataset (containing train and test folders).

--out: Path to write the cleaned train and test folders.

--reports: Path to save the manifest and summary files.

--check-near-dups: Set to 1 to enable perceptual hashing (slower) or 0 to disable it (only checks for exact duplicates).

📊 Pipeline Output
After running the pipeline, you will have the following directory structure:

data/clean/:

train/: Contains all "keep" images from the original training set.

test/: Contains all "keep" images from the original test set.

data/review/:

blur/: Images flagged for being too blurry.

exposure/: Images flagged for being too dark or bright.

occlusion/: Images flagged for low content or occlusions.

too_small/: Images below the minimum resolution.

duplicates/: Images flagged as exact or near-duplicates.

data/reports/:

manifest.csv: A CSV file with one row per image, detailing all quality scores and the final action taken ("keep", "drop_exact_dup", "review_blur", etc.).

summary.json: A high-level summary of the run, with counts for all actions.

train_split_clean.csv: The original training split CSV with all dropped/flagged files removed.

val_split_clean.csv: The original validation split CSV with all dropped/flagged files removed.

Example Console Output
$ python clean_cifar.py --root data/images --out data/clean --reports data/reports --check-near-dups 0

Scanning files...
100%|█████████████████████████████████| 350000/350000 [05:11<00:00, 1122.35it/s]
Writing cleaned folders and review buckets...
100%|█████████████████████████████████| 350000/350000 [01:03<00:00, 5525.64it/s]
Updating split CSVs...
Done.
Example summary.json
JSON

{
  "total": 350000,
  "kept": 316539,
  "by_action": {
    "keep": 316539,
    "drop_exact_dup": 33417,
    "review_exposure": 33,
    "review_low_content": 11
  }
}

💡 Pipeline Rationale
What We Cleaned
Bad Files: Removed zero-byte (corrupted) and unreadable images.

Odd File Names: Converted all file names to safe "slugs" (letters, numbers, and dashes) for compatibility.

Duplicates: Removed exact (byte-for-byte) and near-duplicates (perceptual hash).

Low Quality: Flagged images that were very blurry, noisy, too dark, or too bright.

Low Content: Flagged images where the primary object coverage was too small (as a proxy for occlusion).

Audit Trail: Kept a complete record of all actions in the manifest.csv and sorted all flagged images into data/review.

Why We Did It
Clean data and proper preprocessing are essential for improving model reliability and performance in computer vision tasks. Removing duplicates and low-quality data before training is a known best practice that prevents the model from learning from "garbage" inputs and ensures that the validation set provides a true measure of performance.