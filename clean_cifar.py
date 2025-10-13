#!/usr/bin/env python3

"""
CIFAR-10/CIFAR-10-C 

What this script does:
- Walk the train/ and test/ folders under a given root (like data/images).
- Try to open every image. If an image is broken or 0 bytes, we flag it.
- Normalize weird file names to safe names (lowercase, no spaces, no special chars).
- Measure basic quality: blur, noise, too dark/bright, and low content (almost empty).
- Mark exact duplicates (same file bytes) and optional near-duplicates (very similar).
- Copy “keep” images to a clean folder. Copy flagged images to review folders.
- Write a manifest.csv with one row per image and what action we took.
- Write a summary.json with simple counts.
- Update your train_split.csv and val_split.csv to remove any images we dropped.

Who should use this:
- If you got CIFAR-10 as flat PNG files (Option A: flat folder + CSV).
- If your train images live in data/images/train and test in data/images/test.
- If your labels are in data/images/train_split.csv and data/images/val_split.csv
  (two-column CSV with id,label; id is the filename without .png).

How to run:
  python clean_cifar.py --root data/images --out data/clean --reports data/reports
Optional near-duplicate detection (slower):
  python clean_cifar.py --root data/images --out data/clean --reports data/reports --check-near-dups 1

What gets created:
- data/clean/train and data/clean/test: the “keep” images
- data/review/...: folders with images we flagged by reason (blur, exposure, noise, etc.)
- data/reports/manifest.csv: detailed info per image
- data/reports/summary.json: simple counters
- data/reports/train_split_clean.csv, val_split_clean.csv: splits that only include kept files

Notes:
- We NEVER delete your originals. We only copy to clean/ or review/.
- Thresholds here are set for tiny 32×32 CIFAR images. They are conservative.
- You can tweak thresholds at the top if you want to be more or less strict.
"""

import os
import cv2
import sys
import json
import glob
import shutil
import argparse
import hashlib
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# Optional: only needed if you enable near-duplicate check with --check-near-dups 1
# If you don’t want it, keep the flag at 0 and you don’t need this package.
import imagehash

# Simple thresholds for CIFAR-10 (32x32) images
# You can change these if you want the checks to be looser or tighter.

# If the short side < 16 px, it’s probably not a valid CIFAR image
MIN_SIDE = 16

# Blur score (variance of Laplacian). Very low means very blurry.
# For 32x32, values are small. We set a low bar so we only catch very blurry cases.
BLUR_VAR_MIN = 5.0

# Simple noise estimate (std of a high pass residual). Very high = too noisy.
NOISE_SIGMA_MAX = 30.0

# Exposure check: percent of pixels near black or white. If too many, it’s bad.
DARK_PCT_MAX = 0.85
BRIGHT_PCT_MAX = 0.85

# A quick “is there something here?” check: largest connected blob as % of image.
# Very low means almost empty or mostly background. For CIFAR, we keep this simple.
LOW_CONTENT_MIN = 0.20

# Near duplicate distance: smaller means “stricter sameness”.
PHASH_NEAR_DUP_DIST = 4

# Allowed file extensions
VALID_EXTS = {".png", ".jpg", ".jpeg"}


# Helper functions

def ensure_dir(p):
    """
    Make sure a folder exists. Create it if it does not.
    This prevents errors when we try to write files later.
    """
    os.makedirs(p, exist_ok=True)


def sha1_file(path):
    """
    Make a strong fingerprint (SHA1) of a file’s bytes.
    If two files have the same SHA1, they are the exact same file.
    We use this to catch exact duplicates.
    """
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def is_image_ok(path):
    """
    Check if the image can be opened and is not zero bytes.
    This helps us catch broken files early.
    Returns: (ok, reason). If ok=False, reason tells you what went wrong.
    """
    # zero-byte or missing file
    try:
        if os.path.getsize(path) == 0:
            return False, "zero_byte"
    except OSError:
        return False, "stat_fail"
    # can PIL open it?
    try:
        with Image.open(path) as im:
            im.verify()  # quick check: verifies file structure, does not decode entire image
        return True, ""
    except Exception:
        return False, "cannot_open"


def load_rgb(path):
    """
    Open an image and convert it to RGB numpy array (H, W, 3).
    We do this once so we can compute all quality checks from the same data.
    """
    with Image.open(path) as im:
        im = im.convert("RGB")
        return np.array(im)


def variance_of_laplacian(gray):
    """
    Blur score: variance of Laplacian. Low value means blurry.
    We keep it simple because CIFAR images are very small.
    """
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def estimate_noise_sigma(gray):
    """
    Simple noise estimate: blur the image a bit, subtract, and measure std.
    Higher std of the high-pass image means more noise.
    """
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    high = cv2.absdiff(gray, blur)
    return float(np.std(high))


def estimate_exposure(gray):
    """
    Count how many pixels are very dark or very bright.
    If too many are at the extremes, the image is not useful.
    """
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    total = hist.sum() if hist.sum() > 0 else 1.0
    dark = hist[:16].sum() / total     # roughly 0..15
    bright = hist[240:].sum() / total  # roughly 240..255
    return float(dark), float(bright)


def largest_component_coverage(gray):
    """
    Quick “content” test:
    - Turn the image into a binary mask using Otsu threshold (auto).
    - Compute the largest blob (connected component) size.
    - Return largest blob area divided by total pixels.
    If this is tiny, the image is mostly empty or background.
    """
    # Otsu threshold
    # Otsu's threshold is an automated method for image segmentation that 
    # uses a grayscale histogram to find the optimal threshold for separating an image into two classes, foreground and background.
    thr, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    fg1 = (mask > 0).astype(np.uint8)
    fg2 = (mask == 0).astype(np.uint8)

    def max_comp_ratio(fg):
        num, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=4)
        if num <= 1:
            return 0.0
        areas = stats[1:, cv2.CC_STAT_AREA]  # skip background
        return float(areas.max()) / float(fg.size)

    # Try both “white as foreground” and “black as foreground”, keep the bigger one.
    return max(max_comp_ratio(fg1), max_comp_ratio(fg2))


def clean_filename(name):
    """
    Make a simple, safe file name:
    - Lowercase extension.
    - Keep letters, numbers, dashes only.
    - Remove spaces and special characters.
    """
    root, ext = os.path.splitext(name)
    ext = ext.lower()
    # very simple slugify: keep alnum and replace others with dash
    safe = []
    for ch in root:
        if ch.isalnum():
            safe.append(ch.lower())
        elif ch in (" ", ".", "_"):
            safe.append("-")
        else:
            safe.append("-")
    # collapse multiple dashes
    base = "".join(safe).strip("-")
    while "--" in base:
        base = base.replace("--", "-")
    if not base:
        base = "img"
    return base + ext


def copy_to(src, dst):
    """
    Copy a file, but make sure the destination folder exists.
    We always copy, never move, to keep your originals safe.
    """
    ensure_dir(os.path.dirname(dst))
    shutil.copy2(src, dst)


def update_split_csv(split_csv, kept_set, out_csv):
    """
    Re-write your split CSV (train_split.csv or val_split.csv) so it only includes kept images.
    We match by filename (id + ".png").
    """
    if not os.path.exists(split_csv):
        return False
    df = pd.read_csv(split_csv)
    if "id" not in df.columns:
        return False
    df["__fname"] = df["id"].astype(str) + ".png"
    df_clean = df[df["__fname"].isin(kept_set)].drop(columns=["__fname"])
    ensure_dir(os.path.dirname(out_csv))
    df_clean.to_csv(out_csv, index=False)
    return True


# Main script
def main():
    # Parse command line options in plain language
    ap = argparse.ArgumentParser(description="Clean CIFAR-10-style flat images with simple checks.")
    ap.add_argument("--root", required=True, help="Folder with train/ and test/ subfolders (e.g., data/images)")
    ap.add_argument("--out", default="data/clean", help="Destination folder for cleaned images")
    ap.add_argument("--reports", default="data/reports", help="Folder to write manifest.csv and summary.json")
    ap.add_argument("--check-near-dups", type=int, default=0, help="1 = also flag near-duplicates (slower)")
    args = ap.parse_args()

    root = args.root
    out_root = args.out
    rep_root = args.reports
    ensure_dir(out_root)
    ensure_dir(rep_root)

    # We will scan train and test
    splits = ["train", "test"]

    rows = []           # one dict per image for manifest.csv
    renames = []        # record file renames we did (safe slugs)
    sha_to_list = {}    # map sha1 -> list of (split, path, fname) to find exact dups

    # Collect all files
    all_files = []
    for sp in splits:
        img_dir = os.path.join(root, sp)
        files = [p for p in glob.glob(os.path.join(img_dir, "*")) if os.path.isfile(p)]
        all_files.extend([(sp, p) for p in files])

    # Scan and measure each image
    print("Scanning files...")
    for sp, path in tqdm(all_files):
        ok, reason = is_image_ok(path)
        fname = os.path.basename(path)
        ext = os.path.splitext(fname)[1].lower()

        # If it fails basic open or has weird extension, mark for review
        if not ok or ext not in VALID_EXTS:
            rows.append({
                "split": sp, "path": path, "fname": fname, "action": f"review_{reason}",
                "w": None, "h": None, "sha1": None, "phash": None,
                "blur_var": None, "noise_sigma": None, "dark_pct": None, "bright_pct": None,
                "largest_comp_cov": None
            })
            continue

        # Normalize filename to a simple safe slug
        clean_name = clean_filename(fname)
        if clean_name != fname:
            # We copy to a new safe name to avoid clobbering the original
            new_path = os.path.join(os.path.dirname(path), clean_name)
            if not os.path.exists(new_path):
                shutil.copy2(path, new_path)
            renames.append({"split": sp, "old": fname, "new": clean_name})
            fname = clean_name
            path = new_path

        # Compute exact SHA-1 to catch exact duplicates anywhere (train or test)
        sha = sha1_file(path)
        sha_to_list.setdefault(sha, []).append((sp, path, fname))

        # Load image once, then compute all checks
        rgb = load_rgb(path)
        h, w = rgb.shape[:2]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        blur_var = variance_of_laplacian(gray)
        noise_sigma = estimate_noise_sigma(gray)
        dark_pct, bright_pct = estimate_exposure(gray)
        largest_cov = largest_component_coverage(gray)

        # Optional near-duplicate (only if user asked for it)
        ph = None
        if args.check_near_dups:
            ph = str(imagehash.phash(Image.fromarray(rgb)))

        rows.append({
            "split": sp, "path": path, "fname": fname,
            "w": w, "h": h, "sha1": sha, "phash": ph,
            "blur_var": blur_var, "noise_sigma": noise_sigma,
            "dark_pct": dark_pct, "bright_pct": bright_pct,
            "largest_comp_cov": largest_cov,
            "action": "keep"  # default; we may change this below
        })

    # Turn rows into a DataFrame so we can filter and add flags
    df = pd.DataFrame(rows)

    # Mark exact duplicates: keep the first time we see a SHA1, drop the rest
    if not df.empty:
        df = df.sort_values(["sha1", "split", "fname"]).reset_index(drop=True)
        df["is_exact_dup"] = df.duplicated(subset=["sha1"], keep="first")
    else:
        df["is_exact_dup"] = False

    # Mark near duplicates within each split using perceptual hash (optional)
    df["is_near_dup"] = False
    if args.check_near_dups and not df.empty:
        for sp, g in df.groupby("split"):
            g = g.dropna(subset=["phash"])
            idxs = list(g.index)
            # Convert hex string to hash object for distance
            hashes = [imagehash.hex_to_hash(h) for h in g["phash"]]
            used = set()
            for i in range(len(idxs)):
                if idxs[i] in used:
                    continue
                for j in range(i + 1, len(idxs)):
                    if idxs[j] in used:
                        continue
                    dist = hashes[i] - hashes[j]
                    if dist <= PHASH_NEAR_DUP_DIST:
                        df.loc[idxs[j], "is_near_dup"] = True
                        used.add(idxs[j])

    # Decide final action for each image based on checks
    def decide(row):
        # If basic info is missing, keep the earlier action (e.g., review_cannot_open)
        if pd.isna(row["w"]) or pd.isna(row["h"]):
            return row["action"]

        # Exact and near duplicates first
        if row["is_exact_dup"]:
            return "drop_exact_dup"
        if row["is_near_dup"]:
            return "drop_near_dup"

        # Simple quality checks
        if min(row["w"], row["h"]) < MIN_SIDE:
            return "review_too_small"
        if row["blur_var"] < BLUR_VAR_MIN:
            return "review_blur"
        if row["noise_sigma"] > NOISE_SIGMA_MAX:
            return "review_noise"
        if row["dark_pct"] > DARK_PCT_MAX or row["bright_pct"] > BRIGHT_PCT_MAX:
            return "review_exposure"
        if row["largest_comp_cov"] < LOW_CONTENT_MIN:
            return "review_low_content"

        # If nothing is wrong, keep it
        return "keep"

    df["action"] = df.apply(decide, axis=1)

    # Copy files to clean/ or review/ folders
    print("Writing cleaned folders and review buckets...")
    kept_sets = {"train": set(), "test": set()}
    for _, r in tqdm(df.iterrows(), total=len(df)):
        sp = r["split"]
        src = r["path"]
        fname = r["fname"]
        act = r["action"]

        if act == "keep":
            dst = os.path.join(out_root, sp, fname)
            copy_to(src, dst)
            kept_sets[sp].add(fname)
        else:
            # Put flagged images into a reason folder so you can inspect later
            if act in ("drop_exact_dup", "drop_near_dup"):
                bucket = "duplicates"
            else:
                bucket = act.replace("review_", "")
            dst = os.path.join("data", "review", bucket, sp, fname)
            copy_to(src, dst)

    # Save detailed manifest and simple summary
    manifest_path = os.path.join(rep_root, "manifest.csv")
    df.to_csv(manifest_path, index=False)

    if renames:
        pd.DataFrame(renames).to_csv(os.path.join(rep_root, "renames.csv"), index=False)

    summary = {
        "total": int(len(df)),
        "kept": int((df["action"] == "keep").sum()),
        "by_action": df["action"].value_counts().to_dict()
    }
    with open(os.path.join(rep_root, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Update your split CSVs (only keep rows whose files we kept)
    print("Updating split CSVs...")
    updated_train = update_split_csv(
        os.path.join(root, "train_split.csv"),
        kept_sets["train"],
        os.path.join(rep_root, "train_split_clean.csv")
    )
    updated_val = update_split_csv(
        os.path.join(root, "val_split.csv"),
        kept_sets["train"],  # val images live under train/ too
        os.path.join(rep_root, "val_split_clean.csv")
    )

    print("Done.")
    print(json.dumps(summary, indent=2))
    if not updated_train or not updated_val:
        print("Note: Could not find train_split.csv or val_split.csv to update. Skipped.")

if __name__ == "__main__":
    main()
