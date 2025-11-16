# Task 3 — Part A: Training and Evaluation (Jupyter)

This folder contains:
- Task3_A_Training_and_Eval.ipynb (executed notebook)
- Task3_A_Training_and_Eval.html (export of the executed notebook)
- train.py (runs without errors)
- dataloaders.py
- data/reports/class_to_idx.json
- data/reports/train_split_clean.csv
- data/reports/val_split_clean.csv
- data/reports/manifest.csv
- data/reports/summary.json
- requirements.txt
- README.md (this file)

Quick start
1) Create and activate a virtual environment
- macOS/Linux:
  python3 -m venv .venv
  source .venv/bin/activate
- Windows (PowerShell):
  python -m venv .venv
  .venv\Scripts\Activate

2) Install PyTorch first (pick ONE)

CPU only: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

NVIDIA GPU CUDA 12.1 (Linux/Windows): pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

If unsure, see the PyTorch “Get Started” page for your OS and CUDA

3) Install dependencies
pip install -r requirements.txt

4) Smoke test the training script (very fast)
python3 train.py --epochs 1 --limit-steps 2 --no-save

5) Open the notebook
jupyter notebook
- Open Task3_A_Training_and_Eval.ipynb
- Run all cells top to bottom
  The notebook will:
  - Check environment
  - Load the processed data files (small CSV/JSON)
  - Build the model and print a model summary
  - Run a tiny smoke test


