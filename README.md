<strong> **DO NOT DISTRIBUTE OR PUBLICLY POST SOLUTIONS TO THESE LABS. MAKE ALL FORKS OF THIS REPOSITORY WITH SOLUTION CODE PRIVATE. PLEASE REFER TO THE STUDENT CODE OF CONDUCT AND ETHICAL EXPECTATIONS FOR COLLEGE OF INFORMATION TECHNOLOGY STUDENTS FOR SPECIFICS. ** </strong>

# WESTERN GOVERNORS UNIVERSITY

## D802 - DEEP LEARNING

## B1.

Tools and libraries:

Read images, resize them, check blur (variance of Laplacian), check exposure (too dark/bright), make simple masks to flag occlusions, and write cleaned files.
opencv-python (cv2)

Safely open images from disk (JPEG/PNG), fix EXIF rotation, and convert color modes before analysis.
pillow (PIL)

Fast number crunching on image arrays. We use it for thresholds, stats, and simple math.
numpy

Build and save our manifest.csv and summary.json. Easy filtering and reporting (e.g., which images to keep or review).
pandas

Extra image utilities for quality checks (e.g., denoise helpers, metrics) when OpenCV is not enough.
scikit-image

Create perceptual hashes so we can find near duplicate images across the dataset. Might not need this.
imagehash

Progress bars so long runs show status and do not feel stuck.
tqdm

Clean up file names (remove odd characters, spaces). Helps standardize names across systems.
python-slugify

## Getting Started

### Creating our environment
python3 -m venv .venv

### Activate our environment
source .venv/bin/activate

### Install packages
pip install opencv-python pillow numpy pandas scikit-image ImageHash tqdm python-slugify scikit-learn

### Makes a 5k image validation set 
python3 make_splits.py --csv data/images/trainLabels.csv --images data/images/train --outdir data/images --val-size 5000

### Runs the cleaner
python clean_cifar.py --root data/images --out data/clean --reports data/reports --check-near-dups 0

What this creates:
data/clean/train and data/clean/test with “keep” images
data/review/... holding flagged images by reason (blur, noise, exposure, occlusion, too small, duplicates)
data/reports/manifest.csv (one row per image, with scores and final action)
data/reports/summary.json (counts by reason)
data/reports/train_split_clean.csv and val_split_clean.csv (your splits with dropped files removed).

Output:
python clean_cifar.py --root data/images --out data/clean --reports data/reports --check-near-dups 0
Scanning files...
100%|█████████████████████████████████| 350000/350000 [05:11<00:00, 1122.35it/s]
Writing cleaned folders and review buckets...
100%|█████████████████████████████████| 350000/350000 [01:03<00:00, 5525.64it/s]
Updating split CSVs...
Done.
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

## B1 Write UP
What we cleaned
- Removed bad files: zero byte(corrupted) and unreadable images.
- Fixed odd file names: converted names to safe slugs (letters, numbers, dashes).
- Removed duplicates: exact (same bytes) and near duplicates.
- Flagged low quality: very blurry, very noisy, too dark or too bright, too small.
- Flagged low content: leaf/object coverage too small (proxy for occlusion).
- Kept an audit trail: saved all flags to data/review and a manifest CSV.
Why we did it
- Clean data and proper pre-processing improve model reliability and performance in plant and general vision tasks.
- Removing repeats and cross-class duplicates before training is a known best practice in classification datasets.
- When data are small, careful augmentation and curation matter even more 
Where the results live
- Clean images: data/clean/train, data/clean/test
- Review buckets: "data/review/{reason}/"
- Reports: data/reports/manifest.csv and summary.json
- Clean splits: data/reports/train_split_clean.csv, data/reports/val_split_clean.csv