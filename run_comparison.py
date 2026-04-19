"""
Compare XSSR vs CoreSet vs Random on all datasets.
Reuses existing MAE, embeddings, and baseline from main experiments.

Usage:
    python run_comparison.py --dataset prostate
    python run_comparison.py --dataset all
"""

import os
import json
import random
import subprocess
import argparse
import numpy as np
from glob import glob
from datetime import datetime

from xssr.selection.comparison import select_coreset


METHODS = [
    ("CoreSet", select_coreset),
    # ("NewMethod", new_method), 
]


CONFIGS = {
    "xray":     {"data": "data",          "out": "outputs",          "ic": 1, "label": "Chest X-ray"},
    "riga":     {"data": "data_riga",     "out": "outputs_riga",     "ic": 3, "label": "RIGA+"},
    "prostate": {"data": "data_prostate", "out": "outputs_prostate", "ic": 1, "label": "Prostate MRI"},
}


def run_cmd(cmd, desc):
    print(f"  {desc}")
    r = subprocess.run(cmd, shell=True)
    return r.returncode == 0


def train_and_eval(cfg, method_dir, desc):
    """Train U-Net + evaluate on test set. Returns dice or None."""
    dr, ic = cfg["data"], cfg["ic"]
    n_test = len(glob(f"{dr}/test/*.png"))

    # Train
    if not run_cmd(
        f"python scripts/train_xssr.py seg "
        f"--images_dir {dr}/train --masks_dir {dr}/train_masks "
        f"--indices {method_dir}/selected.json --out_dir {method_dir} "
        f"--epochs 100 --batch_size 8 --img_size 128 --in_channels {ic}",
        f"Training {desc}..."
    ):
        return None

    # Eval
    idx_path = f"{method_dir}/test_idx.json"
    with open(idx_path, "w") as f:
        json.dump({"selected_indices": list(range(n_test))}, f)

    if not run_cmd(
        f"python scripts/train_xssr.py eval "
        f"--images_dir {dr}/test --masks_dir {dr}/test_masks "
        f"--seg_ckpt {method_dir}/unet.pt --indices {idx_path} "
        f"--img_size 128 --in_channels {ic} "
        f"--results_path {method_dir}/eval.json",
        f"Evaluating {desc}..."
    ):
        return None

    with open(f"{method_dir}/eval.json") as f:
        return json.load(f)["mean_dice"]


def run_comparison(dataset):
    cfg = CONFIGS[dataset]
    dr, out = cfg["data"], cfg["out"]
    n_train = len(glob(f"{dr}/train/*.png"))

    # Check prerequisites
    emb_src = f"{out}/embeddings/source.npy"
    emb_tgt = f"{out}/embeddings/target.npy"
    if not os.path.exists(emb_src) or not os.path.exists(emb_tgt):
        print(f"ERROR: Embeddings not found. Run main experiment first.")
        return

    # Get XSSR's k
    xssr_sel = f"{out}/selection/selected.json"
    if not os.path.exists(xssr_sel):
        print(f"ERROR: XSSR selection not found. Run main experiment first.")
        return

    with open(xssr_sel) as f:
        xssr_indices = json.load(f)["selected_indices"]
    k = len(xssr_indices)

    print("=" * 70)
    print(f"COMPARISON: {cfg['label']} (k={k}, {k/n_train*100:.1f}%)")
    print("=" * 70)

    # Load embeddings
    target = np.load(emb_tgt)
    source = np.load(emb_src)

    results = {}

    # --- XSSR (use existing results if available) ---
    xssr_eval = f"{out}/seg/eval_results.json"
    if os.path.exists(xssr_eval):
        with open(xssr_eval) as f:
            results["XSSR"] = json.load(f)["mean_dice"]
        print(f"\n  XSSR: {results['XSSR']:.4f} (from existing results)")
    else:
        # Re-run XSSR
        method_dir = f"{out}/comparison/xssr"
        os.makedirs(method_dir, exist_ok=True)
        with open(f"{method_dir}/selected.json", "w") as f:
            json.dump({"selected_indices": xssr_indices}, f, indent=2)
        results["XSSR"] = train_and_eval(cfg, method_dir, "XSSR")

    # --- Comparison methods (registered in METHODS list) ---
    for method_name, method_fn in METHODS:
        print(f"\n  Running {method_name} selection (k={k})...")
        indices = method_fn(target, source, k)
        method_dir = f"{out}/comparison/{method_name.lower()}"
        os.makedirs(method_dir, exist_ok=True)
        with open(f"{method_dir}/selected.json", "w") as f:
            json.dump({"selected_indices": indices}, f, indent=2)
        results[method_name] = train_and_eval(cfg, method_dir, method_name)

    # --- Random (avg 3 seeds) ---
    print(f"\n  Running Random baselines (k={k}, 3 seeds)...")
    rand_dices = []
    for seed in range(3):
        method_dir = f"{out}/comparison/random_s{seed}"
        os.makedirs(method_dir, exist_ok=True)
        random.seed(seed)
        rand_idx = random.sample(range(n_train), k)
        with open(f"{method_dir}/selected.json", "w") as f:
            json.dump({"selected_indices": rand_idx}, f, indent=2)
        d = train_and_eval(cfg, method_dir, f"Random (seed={seed})")
        if d is not None:
            rand_dices.append(d)
    results["Random"] = sum(rand_dices) / len(rand_dices) if rand_dices else 0

    # --- Baseline (use existing) ---
    baseline_eval = f"{out}/baseline/eval_results.json"
    if os.path.exists(baseline_eval):
        with open(baseline_eval) as f:
            results["Baseline"] = json.load(f)["mean_dice"]
    else:
        results["Baseline"] = None

    # --- Print Results ---
    print(f"\n{'='*60}")
    print(f"  COMPARISON RESULTS: {cfg['label']}")
    print(f"  k={k} ({k/n_train*100:.1f}% of {n_train})")
    print(f"{'='*60}")
    print(f"  {'Method':<15s}  {'Dice':>8s}  {'vs Random':>10s}")
    print(f"  {'-'*37}")

    rand_dice = results.get("Random", 0)
    method_order = ["Baseline", "XSSR"] + [m[0] for m in METHODS] + ["Random"]
    for method in method_order:
        d = results.get(method)
        if d is None:
            continue
        diff = d - rand_dice
        sign = "+" if diff >= 0 else ""
        k_str = f"(k={n_train})" if method == "Baseline" else f"(k={k})"
        print(f"  {method:<15s}  {d:8.4f}  {sign}{diff:9.4f}  {k_str}")

    # --- Save ---
    os.makedirs("reports", exist_ok=True)
    save_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": dataset,
        "k": k,
        "n_train": n_train,
        "results": {m: round(d, 6) for m, d in results.items() if d is not None},
    }
    path = f"reports/comparison_{dataset}.json"
    with open(path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\n  Saved: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["xray", "riga", "prostate", "all"])
    args = parser.parse_args()

    if args.dataset == "all":
        for ds in ["xray", "riga", "prostate"]:
            run_comparison(ds)
    else:
        run_comparison(args.dataset)


if __name__ == "__main__":
    main()