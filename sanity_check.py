# This file checks if all files are in the correct place before moving onto to B2.
import os, pandas as pd

root = "data/images"
csv_path = os.path.join(root, "trainLabels.csv")
assert os.path.exists(csv_path), "trainLabels.csv not found"
df = pd.read_csv(csv_path)
assert set(["id","label"]).issubset(df.columns), "CSV must have id,label columns"

# Check a few files exist
missing = []
for i, row in df.sample(min(5, len(df))).iterrows():
    f = os.path.join(root, "train", f"{row['id']}.png")
    if not os.path.exists(f):
        missing.append(f)
print("Sample missing files:", missing[:3])
print("Unique classes:", sorted(df['label'].unique())[:5], "... total:", df['label'].nunique())
print("Rows:", len(df))
