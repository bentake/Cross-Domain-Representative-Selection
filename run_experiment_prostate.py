"""
XSSR Pipeline for Prostate MRI Dataset (Grayscale)
Prostate Segmentation with Cross-Domain Active Learning

Source: RUNMC (421 slices, Siemens 3T)
Target: BMC + I2CVB + UCL + HK + BIDMC (1159 train + 287 test)
"""

import os
import csv
import random
import subprocess
import json
from glob import glob
from datetime import datetime
import argparse


def run_command(cmd, description):
    print(f"\n{description}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"ERROR in: {description}")
        return False
    return True


def save_results(report_dir, results_name, dataset, n_selected, n_train, n_test,
                 xssr_dice, baseline_dice, random_dice, alpha, extra=None):
    os.makedirs(report_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    xssr_vs_baseline = xssr_dice - baseline_dice
    xssr_vs_random = xssr_dice - random_dice

    results = {
        "timestamp": timestamp,
        "dataset": dataset,
        "alpha": alpha,
        "n_selected": n_selected,
        "n_train": n_train,
        "n_test": n_test,
        "selection_pct": round(n_selected / n_train * 100, 1),
        "xssr_dice": round(xssr_dice, 6),
        "baseline_dice": round(baseline_dice, 6),
        "random_dice": round(random_dice, 6),
        "xssr_vs_baseline": round(xssr_vs_baseline, 6),
        "xssr_vs_baseline_pct": round(xssr_vs_baseline / (baseline_dice + 1e-8) * 100, 2),
        "xssr_vs_random": round(xssr_vs_random, 6),
        "xssr_vs_random_pct": round(xssr_vs_random / (random_dice + 1e-8) * 100, 2),
    }
    if extra:
        results.update(extra)

    json_path = os.path.join(report_dir, f"{results_name}.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {json_path}")

    csv_path = os.path.join(report_dir, "results_history.csv")
    file_exists = os.path.exists(csv_path)
    fieldnames = list(results.keys())
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(results)
    print(f"Run appended to {csv_path}")
    return results


def evaluate_model(data_root, out_root, ckpt_path, results_path, description):
    """Evaluate a model on the combined test set."""
    if not run_command(
        f"python scripts/train_xssr.py eval "
        f"--images_dir {data_root}/test "
        f"--masks_dir {data_root}/test_masks "
        f"--seg_ckpt {ckpt_path} "
        f"--indices {out_root}/test_indices.json "
        f"--img_size 128 --in_channels 1 "
        f"--results_path {results_path}",
        description
    ):
        return None
    with open(results_path) as f:
        return json.load(f)["mean_dice"]


def evaluate_per_site(data_root, ckpt_path, out_root, model_name):
    """Evaluate a model on each target site separately."""
    sites = ["BMC", "I2CVB", "UCL", "HK", "BIDMC"]
    per_site_results = {}

    for site in sites:
        site_test_dir = f"{data_root}/per_site/{site}/test"
        site_mask_dir = f"{data_root}/per_site/{site}/test_masks"

        if not os.path.exists(site_test_dir):
            continue

        n_test = len(glob(f"{site_test_dir}/*.png"))
        if n_test == 0:
            continue

        # Create indices
        idx_path = f"{out_root}/per_site_{site}_test_indices.json"
        with open(idx_path, "w") as f:
            json.dump({"selected_indices": list(range(n_test))}, f)

        result_path = f"{out_root}/per_site_{site}_{model_name}_eval.json"
        if not run_command(
            f"python scripts/train_xssr.py eval "
            f"--images_dir {site_test_dir} "
            f"--masks_dir {site_mask_dir} "
            f"--seg_ckpt {ckpt_path} "
            f"--indices {idx_path} "
            f"--img_size 128 --in_channels 1 "
            f"--results_path {result_path}",
            f"Evaluating {model_name} on {site}..."
        ):
            continue

        with open(result_path) as f:
            per_site_results[site] = json.load(f)["mean_dice"]

    return per_site_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_to", type=int, default=1, help="Skip to step N (1-9)")
    args = parser.parse_args()
    skip_to = args.skip_to

    print("\n" + "=" * 70)
    print("XSSR PIPELINE: Prostate MRI Dataset (Multi-Site)")
    print("=" * 70)
    print("\nDATASET:")
    print("  Source: RUNMC (Siemens 3T, surface coil)")
    print("  Target: BMC + I2CVB + UCL + HK + BIDMC (5 sites, mixed scanners)")
    print("\nSETTINGS:")
    print("  - Grayscale MRI (in_channels=1)")
    print("  - Auto-alpha (probe-based, best coverage)")
    print("  - Auto-k (10% of target)")
    print("  - Density-weighted scoring")

    data_root = "data_prostate"
    out_root = "outputs_prostate"
    report_dir = "reports"

    if not os.path.exists(data_root):
        print(f"\nERROR: '{data_root}' not found!")
        print("Run: python prepare_prostate.py first")
        return

    n_source = len(glob(f"{data_root}/source/*.png"))
    n_train = len(glob(f"{data_root}/train/*.png"))
    n_test = len(glob(f"{data_root}/test/*.png"))

    print(f"\nData verified:")
    print(f"  Source: {n_source} slices (RUNMC)")
    print(f"  Train:  {n_train} slices (5 target sites)")
    print(f"  Test:   {n_test} slices (5 target sites)")

    os.makedirs(out_root, exist_ok=True)
    for sub in ["mae", "embeddings", "viz", "selection", "seg", "baseline", "random_baseline"]:
        os.makedirs(os.path.join(out_root, sub), exist_ok=True)

    # =========================================================================
    # STEP 1: Train MAE
    # =========================================================================
    if skip_to <= 1:
        print("\n" + "=" * 70)
        print("STEP 1/9: SELF-SUPERVISED LEARNING (MAE)")
        print("=" * 70)
        if not run_command(
            f"python scripts/train_xssr.py mae "
            f"--source_dir {data_root}/source "
            f"--out_dir {out_root}/mae "
            f"--epochs 100 --batch_size 16 --img_size 128 --in_channels 1",
            "Training MAE..."
        ): return
    else:
        print("\nSkipping Step 1 (MAE training)")

    # =========================================================================
    # STEP 2: Generate Embeddings
    # =========================================================================
    if skip_to <= 2:
        print("\n" + "=" * 70)
        print("STEP 2/9: EMBEDDING GENERATION")
        print("=" * 70)
        if not run_command(
            f"python scripts/train_xssr.py embed "
            f"--source_dir {data_root}/source "
            f"--target_dir {data_root}/train "
            f"--mae_ckpt {out_root}/mae/mae_encoder.pt "
            f"--out_dir {out_root}/embeddings "
            f"--batch_size 32 --img_size 128 --in_channels 1",
            "Generating embeddings..."
        ): return
    else:
        print("\nSkipping Step 2 (Embedding generation)")

    # =========================================================================
    # STEP 3: Visualize Domain Shift
    # =========================================================================
    if skip_to <= 3:
        print("\n" + "=" * 70)
        print("STEP 3/9: DOMAIN SHIFT VISUALIZATION")
        print("=" * 70)
        if not run_command(
            f"python scripts/train_xssr.py tsne "
            f"--emb_source {out_root}/embeddings/source.npy "
            f"--emb_target {out_root}/embeddings/target.npy "
            f"--out_png {out_root}/viz/domain_shift.png",
            "Creating t-SNE plot..."
        ): return
    else:
        print("\nSkipping Step 3 (t-SNE visualization)")

    # =========================================================================
    # STEP 4: Sample Selection
    # =========================================================================
    if skip_to <= 4:
        print("\n" + "=" * 70)
        print("STEP 4/9: INTELLIGENT SAMPLE SELECTION")
        print("=" * 70)
        if not run_command(
            f"python scripts/train_xssr.py select "
            f"--emb_source {out_root}/embeddings/source.npy "
            f"--emb_target {out_root}/embeddings/target.npy "
            f"--auto_alpha --auto_k "
            f"--density_weight 0.3 --density_k 5 "
            f"--max_k 200 --min_k 20 "
            f"--out_path {out_root}/selection/selected.json",
            "Running selection..."
        ): return
    else:
        print("\nSkipping Step 4 (Selection)")

    with open(f"{out_root}/selection/selected.json", "r") as f:
        selection = json.load(f)
        n_selected = len(selection["selected_indices"])

    print(f"\nSelected {n_selected}/{n_train} samples ({n_selected/n_train*100:.1f}%)")

    # =========================================================================
    # STEP 5: Train XSSR Model
    # =========================================================================
    if skip_to <= 5:
        print("\n" + "=" * 70)
        print(f"STEP 5/9: XSSR SEGMENTATION TRAINING ({n_selected} samples)")
        print("=" * 70)
        if not run_command(
            f"python scripts/train_xssr.py seg "
            f"--images_dir {data_root}/train "
            f"--masks_dir {data_root}/train_masks "
            f"--indices {out_root}/selection/selected.json "
            f"--out_dir {out_root}/seg "
            f"--epochs 100 --batch_size 8 --img_size 128 --in_channels 1",
            "Training XSSR model..."
        ): return
    else:
        print("\nSkipping Step 5 (XSSR training)")

    # =========================================================================
    # STEP 6: Train Baseline Model
    # =========================================================================
    if skip_to <= 6:
        print("\n" + "=" * 70)
        print(f"STEP 6/9: BASELINE SEGMENTATION TRAINING ({n_train} samples)")
        print("=" * 70)
        with open(f"{out_root}/baseline/all_train.json", "w") as f:
            json.dump({"selected_indices": list(range(n_train))}, f, indent=2)
        if not run_command(
            f"python scripts/train_xssr.py seg "
            f"--images_dir {data_root}/train "
            f"--masks_dir {data_root}/train_masks "
            f"--indices {out_root}/baseline/all_train.json "
            f"--out_dir {out_root}/baseline "
            f"--epochs 100 --batch_size 8 --img_size 128 --in_channels 1",
            "Training baseline model..."
        ): return
    else:
        print("\nSkipping Step 6 (Baseline training)")

    # =========================================================================
    # STEP 7: Train Random Baselines (3 runs)
    # =========================================================================
    if skip_to <= 7:
        print("\n" + "=" * 70)
        print(f"STEP 7/9: RANDOM BASELINES ({n_selected} random samples x 3 runs)")
        print("=" * 70)
        for run_i in range(3):
            random.seed(run_i)
            random_indices = random.sample(range(n_train), n_selected)
            run_dir = f"{out_root}/random_baseline/run{run_i}"
            os.makedirs(run_dir, exist_ok=True)
            with open(f"{run_dir}/random_selected.json", "w") as f:
                json.dump({"selected_indices": random_indices}, f, indent=2)
            if not run_command(
                f"python scripts/train_xssr.py seg "
                f"--images_dir {data_root}/train "
                f"--masks_dir {data_root}/train_masks "
                f"--indices {run_dir}/random_selected.json "
                f"--out_dir {run_dir} "
                f"--epochs 100 --batch_size 8 --img_size 128 --in_channels 1",
                f"Training random baseline run {run_i+1}/3..."
            ): return
    else:
        print("\nSkipping Step 7 (Random baseline training)")

    # =========================================================================
    # STEP 8: Evaluate ALL models
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 8/9: EVALUATE ALL MODELS")
    print("=" * 70)

    # Combined test set indices
    with open(f"{out_root}/test_indices.json", "w") as f:
        json.dump({"selected_indices": list(range(n_test))}, f, indent=2)

    # --- Combined evaluation ---
    print("\n--- Combined test set ---")
    xssr_dice = evaluate_model(
        data_root, out_root, f"{out_root}/seg/unet.pt",
        f"{out_root}/seg/eval_results.json", "Evaluating XSSR...")
    baseline_dice = evaluate_model(
        data_root, out_root, f"{out_root}/baseline/unet.pt",
        f"{out_root}/baseline/eval_results.json", "Evaluating Baseline...")

    random_dices = []
    for run_i in range(3):
        run_dir = f"{out_root}/random_baseline/run{run_i}"
        d = evaluate_model(
            data_root, out_root, f"{run_dir}/unet.pt",
            f"{run_dir}/eval_results.json", f"Evaluating Random run {run_i+1}/3...")
        if d is not None:
            random_dices.append(d)
    random_dice = sum(random_dices) / len(random_dices)

    if xssr_dice is None or baseline_dice is None:
        print("ERROR: Evaluation failed")
        return

    # --- Per-site evaluation ---
    print("\n--- Per-site evaluation ---")
    xssr_per_site = evaluate_per_site(data_root, f"{out_root}/seg/unet.pt", out_root, "xssr")
    baseline_per_site = evaluate_per_site(data_root, f"{out_root}/baseline/unet.pt", out_root, "baseline")

    # Average random per-site
    random_per_site = {}
    for run_i in range(3):
        run_dir = f"{out_root}/random_baseline/run{run_i}"
        rps = evaluate_per_site(data_root, f"{run_dir}/unet.pt", out_root, f"random{run_i}")
        for site, dice in rps.items():
            if site not in random_per_site:
                random_per_site[site] = []
            random_per_site[site].append(dice)
    random_per_site_avg = {s: sum(v)/len(v) for s, v in random_per_site.items()}

    # =========================================================================
    # STEP 9: RESULTS
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 9/9: RESULTS")
    print("=" * 70)

    print(f"\nRandom baseline dices: {[f'{d:.4f}' for d in random_dices]} -> avg={random_dice:.4f}")

    alpha = "auto"
    with open(f"{out_root}/selection/selected.json") as f:
        sel_data = json.load(f)
        if "alpha" in sel_data:
            alpha = sel_data["alpha"]

    # Save combined results
    per_site_summary = {}
    for site in ["BMC", "I2CVB", "UCL", "HK", "BIDMC"]:
        per_site_summary[site] = {
            "xssr": round(xssr_per_site.get(site, 0), 4),
            "baseline": round(baseline_per_site.get(site, 0), 4),
            "random": round(random_per_site_avg.get(site, 0), 4),
        }

    save_results(
        report_dir=report_dir,
        results_name="results_prostate",
        dataset="prostate_mri",
        n_selected=n_selected,
        n_train=n_train,
        n_test=n_test,
        xssr_dice=xssr_dice,
        baseline_dice=baseline_dice,
        random_dice=random_dice,
        alpha=alpha,
        extra={"per_site": per_site_summary},
    )

    # Print summary
    print(f"\n{'='*60}")
    print(f"  COMBINED RESULTS ({n_test} test slices)")
    print(f"{'='*60}")
    print(f"  XSSR:     Dice={xssr_dice:.4f}  ({n_selected} samples, {n_selected/n_train*100:.1f}%)")
    print(f"  Random:   Dice={random_dice:.4f}  ({n_selected} samples, {n_selected/n_train*100:.1f}%)")
    print(f"  Baseline: Dice={baseline_dice:.4f}  ({n_train} samples, 100%)")
    xssr_vs_random = xssr_dice - random_dice
    xssr_vs_base = xssr_dice - baseline_dice
    sign_r = "+" if xssr_vs_random >= 0 else ""
    sign_b = "+" if xssr_vs_base >= 0 else ""
    print(f"  XSSR vs Random:   {sign_r}{xssr_vs_random:.4f} ({sign_r}{xssr_vs_random/(random_dice+1e-8)*100:.2f}%)")
    print(f"  XSSR vs Baseline: {sign_b}{xssr_vs_base:.4f} ({sign_b}{xssr_vs_base/(baseline_dice+1e-8)*100:.2f}%)")

    print(f"\n{'='*60}")
    print(f"  PER-SITE RESULTS")
    print(f"{'='*60}")
    print(f"  {'Site':8s}  {'XSSR':>8s}  {'Random':>8s}  {'Baseline':>8s}  {'XSSR vs Rand':>12s}")
    print(f"  {'-'*52}")
    for site in ["BMC", "I2CVB", "UCL", "HK", "BIDMC"]:
        x = xssr_per_site.get(site, 0)
        r = random_per_site_avg.get(site, 0)
        b = baseline_per_site.get(site, 0)
        diff = x - r
        sign = "+" if diff >= 0 else ""
        print(f"  {site:8s}  {x:8.4f}  {r:8.4f}  {b:8.4f}  {sign}{diff:11.4f}")

    print(f"\nResults:    {report_dir}/results_prostate.json")
    print(f"History:    {report_dir}/results_history.csv")


if __name__ == "__main__":
    main()