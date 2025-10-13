import argparse
import os
import sys
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to trainLabels.csv")
    ap.add_argument("--images", required=True, help="Folder with training images (e.g., data/images/train)")
    ap.add_argument("--outdir", required=True, help="Where to write train_split.csv and val_split.csv")
    ap.add_argument("--val-size", type=int, default=None, help="Absolute val count (e.g., 5000). If not set, uses 10% of rows.")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    args = ap.parse_args()

    # Load labels
    if not os.path.exists(args.csv):
        print(f"ERROR: CSV not found: {args.csv}")
        sys.exit(1)
    df = pd.read_csv(args.csv)

    # Basic checks
    for col in ("id", "label"):
        if col not in df.columns:
            print(f"ERROR: CSV must have columns: id,label. Missing: {col}")
            sys.exit(1)

    # Build filename column and check missing files
    df["__fname"] = df["id"].astype(str) + ".png"
    missing = []
    img_root = args.images
    for fname in df["__fname"].sample(min(1000, len(df)), random_state=args.seed):  # spot check up to 1000
        path = os.path.join(img_root, fname)
        if not os.path.exists(path):
            missing.append(fname)
            if len(missing) >= 10:
                break
    if missing:
        print("WARNING: Some files listed in CSV are not in the images folder.")
        for m in missing:
            print("  Missing:", m)
        print("Continue anyway...")

    # Decide val size
    n = len(df)
    if args.val_size is None:
        val_size = max(1, int(round(0.10 * n)))  # default 10%
    else:
        val_size = args.val_size
    if val_size >= n:
        print("ERROR: val-size must be smaller than total rows.")
        sys.exit(1)

    # Stratified split
    y = df["label"].values
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_size, random_state=args.seed)
    train_idx, val_idx = next(sss.split(df.index, y))
    df_train = df.iloc[train_idx].drop(columns=["__fname"]).reset_index(drop=True)
    df_val   = df.iloc[val_idx].drop(columns=["__fname"]).reset_index(drop=True)

    # Make sure outdir exists
    os.makedirs(args.outdir, exist_ok=True)
    train_out = os.path.join(args.outdir, "train_split.csv")
    val_out   = os.path.join(args.outdir, "val_split.csv")
    df_train.to_csv(train_out, index=False)
    df_val.to_csv(val_out, index=False)

    # Print simple stats
    print(f"Wrote: {train_out} rows={len(df_train)}")
    print(f"Wrote: {val_out} rows={len(df_val)}")
    print("\nSample class counts (train):")
    print(df_train["label"].value_counts().sort_index().head(10))
    print("\nSample class counts (val):")
    print(df_val["label"].value_counts().sort_index().head(10))

if __name__ == "__main__":
    main()
