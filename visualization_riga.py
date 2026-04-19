"""
RIGA+ Visualization - Fixed preprocessing to match training
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from glob import glob
import json
import torch
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from xssr.data.mri_dataset import MRISliceDataset
from xssr.mae.model import SimpleMAE
from xssr.segmentation.unet import UNet

DATA = "data_riga"
OUT = "outputs_riga"
REPORT = "reports/steps_riga"
os.makedirs(REPORT, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"


def preprocess_image(img_pil, size=128):
    """Preprocess image EXACTLY like MRISliceDataset"""
    img = img_pil.convert('RGB').resize((size, size), Image.BILINEAR)
    img_np = np.array(img, dtype=np.float32)
    
    # Normalize per channel (same as MRISliceDataset._normalize)
    for c in range(3):
        ch = img_np[:, :, c]
        img_np[:, :, c] = (ch - np.mean(ch)) / (np.std(ch) + 1e-6)
    
    # Scale to [0, 1] (same as MRISliceDataset._to_01)
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-6)
    
    return img_np


def preprocess_mask(mask_pil, size=128):
    """Preprocess mask EXACTLY like MRISliceDataset"""
    mask = mask_pil.convert('L').resize((size, size), Image.NEAREST)
    mask_np = np.array(mask, dtype=np.float32)
    mask_bin = (mask_np > 127).astype(np.float32)
    return mask_bin


def img_to_tensor(img_np):
    """Convert preprocessed numpy image to tensor"""
    return torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).float().to(device)


def step0_data():
    print("Creating STEP 0 visualization...")
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle('STEP 0: DATA PREPARATION\nBinRushed+Magrabia (Source) + MESSIDOR Train/Test Split', 
                 fontsize=14, fontweight='bold')
    
    source_imgs = sorted(glob(f"{DATA}/source/*.png"))[:4]
    train_imgs = sorted(glob(f"{DATA}/train/*.png"))[:4]
    test_imgs = sorted(glob(f"{DATA}/test/*.png"))[:4]
    
    n_source = len(glob(f"{DATA}/source/*.png"))
    n_train = len(glob(f"{DATA}/train/*.png"))
    n_test = len(glob(f"{DATA}/test/*.png"))
    
    for i, img_path in enumerate(source_imgs):
        img = Image.open(img_path)
        axes[0, i].imshow(img)
        axes[0, i].set_title(f'Source #{i+1}\n({n_source} imgs)', fontsize=9)
        axes[0, i].axis('off')
    
    for i, img_path in enumerate(train_imgs):
        img = Image.open(img_path)
        axes[1, i].imshow(img)
        axes[1, i].set_title(f'MESSIDOR Train #{i+1}\n({n_train} imgs)', fontsize=9)
        axes[1, i].axis('off')
    
    for i, img_path in enumerate(test_imgs):
        img = Image.open(img_path)
        axes[2, i].imshow(img)
        axes[2, i].set_title(f'MESSIDOR Test #{i+1}\n({n_test} imgs)', fontsize=9)
        axes[2, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(f"{REPORT}/step0_data.png", dpi=150, bbox_inches='tight')
    print(f"Saved: {REPORT}/step0_data.png")
    plt.close()


def step1_mae():
    print("Creating STEP 1 visualization...")
    
    model = SimpleMAE(in_channels=3).to(device)
    model.load_state_dict(torch.load(f"{OUT}/mae/mae.pt", map_location=device))
    model.eval()
    
    dataset = MRISliceDataset(f"{DATA}/source", img_size=128, mask_ratio=0.5, in_channels=3)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    masked_imgs, original_imgs = next(iter(loader))
    
    masked_imgs = masked_imgs.to(device)
    with torch.no_grad():
        reconstructed = model(masked_imgs)
    
    masked_imgs = masked_imgs.cpu().numpy()
    original_imgs = original_imgs.cpu().numpy()
    reconstructed = reconstructed.cpu().numpy()
    
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    fig.suptitle('STEP 1: MASKED AUTOENCODER (MAE)\nMask 50% -> Reconstruct -> Learn Features', 
                 fontsize=14, fontweight='bold')
    
    for i in range(4):
        img = np.transpose(original_imgs[i], (1, 2, 0))
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        axes[0, i].imshow(img)
        axes[0, i].set_title('Original', fontsize=10)
        axes[0, i].axis('off')
        
        img = np.transpose(masked_imgs[i], (1, 2, 0))
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        axes[1, i].imshow(img)
        axes[1, i].set_title('Masked (50% hidden)', fontsize=10)
        axes[1, i].axis('off')
        
        img = np.transpose(reconstructed[i], (1, 2, 0))
        img = (img - img.min()) / (img.max() - img.min() + 1e-6)
        axes[2, i].imshow(img)
        axes[2, i].set_title('Reconstructed by MAE', fontsize=10)
        axes[2, i].axis('off')
    
    plt.tight_layout()
    plt.savefig(f"{REPORT}/step1_mae.png", dpi=150, bbox_inches='tight')
    print(f"Saved: {REPORT}/step1_mae.png")
    plt.close()


def step2_embeddings():
    print("Creating STEP 2 visualization...")
    
    source_emb = np.load(f"{OUT}/embeddings/source.npy")
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('STEP 2: EMBEDDING GENERATION\nImage (128x128x3) -> Encoder -> 256 numbers', 
                 fontsize=14, fontweight='bold')
    
    img = Image.open(sorted(glob(f"{DATA}/source/*.png"))[0])
    axes[0].imshow(img)
    axes[0].set_title('Input Image\n128x128x3 RGB', fontsize=11)
    axes[0].axis('off')
    
    axes[1].text(0.5, 0.5, '->\nMAE\nEncoder\n->', 
                ha='center', va='center', fontsize=20, fontweight='bold')
    axes[1].axis('off')
    
    embedding = source_emb[0]
    axes[2].bar(range(256), embedding, width=1.0, color='steelblue', edgecolor='none')
    axes[2].set_xlabel('Dimension (0-255)', fontsize=11)
    axes[2].set_ylabel('Value', fontsize=11)
    axes[2].set_title('Output Embedding\n256 numbers', fontsize=11)
    axes[2].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{REPORT}/step2_embeddings.png", dpi=150, bbox_inches='tight')
    print(f"Saved: {REPORT}/step2_embeddings.png")
    plt.close()


def step3_tsne():
    print("Creating STEP 3 visualization...")
    
    source_emb = np.load(f"{OUT}/embeddings/source.npy")
    target_emb = np.load(f"{OUT}/embeddings/target.npy")
    
    all_emb = np.concatenate([source_emb, target_emb], axis=0)
    labels = np.array([0]*len(source_emb) + [1]*len(target_emb))
    
    print("  Running t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    emb_2d = tsne.fit_transform(all_emb)
    
    source_2d = emb_2d[labels == 0]
    target_2d = emb_2d[labels == 1]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle('STEP 3: DOMAIN SHIFT VISUALIZATION\nt-SNE: 256D -> 2D Plot', 
                 fontsize=14, fontweight='bold')
    
    ax.scatter(source_2d[:, 0], source_2d[:, 1], 
              c='blue', alpha=0.6, s=40, label=f'BinRushed+Magrabia ({len(source_emb)})', 
              edgecolors='black', linewidth=0.5)
    ax.scatter(target_2d[:, 0], target_2d[:, 1], 
              c='red', alpha=0.6, s=40, label=f'MESSIDOR Train ({len(target_emb)})', 
              edgecolors='black', linewidth=0.5)
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{REPORT}/step3_tsne.png", dpi=150, bbox_inches='tight')
    print(f"Saved: {REPORT}/step3_tsne.png")
    plt.close()


def step4_selection():
    print("Creating STEP 4 visualization...")
    
    source_emb = np.load(f"{OUT}/embeddings/source.npy")
    target_emb = np.load(f"{OUT}/embeddings/target.npy")
    
    with open(f"{OUT}/selection/selected.json", "r") as f:
        selected_indices = json.load(f)["selected_indices"]
    
    n_selected = len(selected_indices)
    n_train = len(target_emb)
    
    all_emb = np.concatenate([source_emb, target_emb], axis=0)
    labels = np.array([0]*len(source_emb) + [1]*len(target_emb))
    
    selected_mask = np.zeros(len(all_emb), dtype=bool)
    for idx in selected_indices:
        selected_mask[len(source_emb) + idx] = True
    
    print("  Running t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    emb_2d = tsne.fit_transform(all_emb)
    
    source_2d = emb_2d[labels == 0]
    target_2d = emb_2d[labels == 1]
    selected_2d = emb_2d[selected_mask]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.suptitle(f'STEP 4: INTELLIGENT SELECTION\nSelected {n_selected} samples (green stars)', 
                 fontsize=14, fontweight='bold')
    
    ax.scatter(source_2d[:, 0], source_2d[:, 1], 
              c='lightgray', alpha=0.3, s=20, label='Source')
    ax.scatter(target_2d[:, 0], target_2d[:, 1], 
              c='lightcoral', alpha=0.3, s=20, label='Target (not selected)')
    ax.scatter(selected_2d[:, 0], selected_2d[:, 1], 
              c='green', alpha=1.0, s=150, marker='*', 
              edgecolors='yellow', linewidths=2,
              label=f'Selected ({n_selected})', zorder=10)
    
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_title(f'Selected {n_selected}/{n_train} = {n_selected/n_train*100:.1f}%', fontsize=11, pad=15)
    
    plt.tight_layout()
    plt.savefig(f"{REPORT}/step4_selection.png", dpi=150, bbox_inches='tight')
    print(f"Saved: {REPORT}/step4_selection.png")
    plt.close()


def step5_xssr_training():
    print("Creating STEP 5 visualization...")
    
    model = UNet(in_ch=3).to(device)
    model.load_state_dict(torch.load(f"{OUT}/seg/unet.pt", map_location=device))
    model.eval()
    
    with open(f"{OUT}/selection/selected.json", "r") as f:
        selected_indices = json.load(f)["selected_indices"]
    
    n_selected = len(selected_indices)
    train_imgs = sorted(glob(f"{DATA}/train/*.png"))
    train_masks = sorted(glob(f"{DATA}/train_masks/*.png"))
    
    fig, axes = plt.subplots(4, 9, figsize=(20, 10))
    fig.suptitle(f'STEP 5: XSSR TRAINING\nU-Net trained on {n_selected} selected samples', 
                 fontsize=14, fontweight='bold')
    
    for i in range(12):
        idx = selected_indices[i]
        row = i // 3
        col = (i % 3) * 3
        
        img_pil = Image.open(train_imgs[idx])
        mask_pil = Image.open(train_masks[idx])
        
        img_np = preprocess_image(img_pil)
        mask_np = preprocess_mask(mask_pil)
        
        img_tensor = img_to_tensor(img_np)
        with torch.no_grad():
            pred = model(img_tensor)
        pred_np = pred.squeeze().cpu().numpy()
        
        # Display original image (not preprocessed) for visualization
        img_display = np.array(img_pil.convert('RGB').resize((128, 128))) / 255.0
        
        axes[row, col].imshow(img_display)
        axes[row, col].set_title(f'Train #{i+1}', fontsize=8)
        axes[row, col].axis('off')
        
        axes[row, col+1].imshow(mask_np, cmap='gray')
        axes[row, col+1].set_title('GT', fontsize=8)
        axes[row, col+1].axis('off')
        
        axes[row, col+2].imshow((pred_np > 0.5).astype(float), cmap='gray')
        axes[row, col+2].set_title('Pred', fontsize=8)
        axes[row, col+2].axis('off')
    
    plt.tight_layout()
    plt.savefig(f"{REPORT}/step5_xssr_training.png", dpi=150, bbox_inches='tight')
    print(f"Saved: {REPORT}/step5_xssr_training.png")
    plt.close()


def step6_baseline_training():
    print("Creating STEP 6 visualization...")
    
    model = UNet(in_ch=3).to(device)
    model.load_state_dict(torch.load(f"{OUT}/baseline/unet.pt", map_location=device))
    model.eval()
    
    train_imgs = sorted(glob(f"{DATA}/train/*.png"))
    train_masks = sorted(glob(f"{DATA}/train_masks/*.png"))
    n_train = len(train_imgs)
    
    import random
    random.seed(42)
    sample_indices = random.sample(range(n_train), 12)
    
    fig, axes = plt.subplots(4, 9, figsize=(20, 10))
    fig.suptitle(f'STEP 6: BASELINE TRAINING\nU-Net trained on ALL {n_train} training samples', 
                 fontsize=14, fontweight='bold')
    
    for i, idx in enumerate(sample_indices):
        row = i // 3
        col = (i % 3) * 3
        
        img_pil = Image.open(train_imgs[idx])
        mask_pil = Image.open(train_masks[idx])
        
        img_np = preprocess_image(img_pil)
        mask_np = preprocess_mask(mask_pil)
        
        img_tensor = img_to_tensor(img_np)
        with torch.no_grad():
            pred = model(img_tensor)
        pred_np = pred.squeeze().cpu().numpy()
        
        img_display = np.array(img_pil.convert('RGB').resize((128, 128))) / 255.0
        
        axes[row, col].imshow(img_display)
        axes[row, col].set_title(f'Train #{i+1}', fontsize=8)
        axes[row, col].axis('off')
        
        axes[row, col+1].imshow(mask_np, cmap='gray')
        axes[row, col+1].set_title('GT', fontsize=8)
        axes[row, col+1].axis('off')
        
        axes[row, col+2].imshow((pred_np > 0.5).astype(float), cmap='gray')
        axes[row, col+2].set_title('Pred', fontsize=8)
        axes[row, col+2].axis('off')
    
    plt.tight_layout()
    plt.savefig(f"{REPORT}/step6_baseline_training.png", dpi=150, bbox_inches='tight')
    print(f"Saved: {REPORT}/step6_baseline_training.png")
    plt.close()


def step7_xssr_test():
    print("Creating STEP 7 visualization...")
    
    model = UNet(in_ch=3).to(device)
    model.load_state_dict(torch.load(f"{OUT}/seg/unet.pt", map_location=device))
    model.eval()
    
    test_imgs = sorted(glob(f"{DATA}/test/*.png"))
    test_masks = sorted(glob(f"{DATA}/test_masks/*.png"))
    n_test = len(test_imgs)
    
    # Compute dice on ALL test images
    all_dice = []
    for i in range(n_test):
        img_pil = Image.open(test_imgs[i])
        mask_pil = Image.open(test_masks[i])
        
        img_np = preprocess_image(img_pil)
        mask_np = preprocess_mask(mask_pil)
        
        img_tensor = img_to_tensor(img_np)
        with torch.no_grad():
            pred = model(img_tensor)
        pred_np = pred.squeeze().cpu().numpy()
        
        pred_bin = (pred_np > 0.5).astype(np.float32)
        intersection = (pred_bin * mask_np).sum()
        union = pred_bin.sum() + mask_np.sum()
        dice = (2.0 * intersection) / (union + 1e-6)
        all_dice.append(dice)
    
    mean_dice = np.mean(all_dice)
    
    # Visualize first 12
    fig, axes = plt.subplots(4, 9, figsize=(20, 10))
    fig.suptitle(f'STEP 7: XSSR EVALUATION ON TEST SET\n{n_test} held-out images (NEVER seen during training)', 
                 fontsize=14, fontweight='bold')
    
    for i in range(12):
        row = i // 3
        col = (i % 3) * 3
        
        img_pil = Image.open(test_imgs[i])
        mask_pil = Image.open(test_masks[i])
        
        img_np = preprocess_image(img_pil)
        mask_np = preprocess_mask(mask_pil)
        
        img_tensor = img_to_tensor(img_np)
        with torch.no_grad():
            pred = model(img_tensor)
        pred_np = pred.squeeze().cpu().numpy()
        
        pred_bin = (pred_np > 0.5).astype(np.float32)
        dice = all_dice[i]
        
        img_display = np.array(img_pil.convert('RGB').resize((128, 128))) / 255.0
        
        axes[row, col].imshow(img_display)
        axes[row, col].set_title(f'Test #{i+1}', fontsize=8)
        axes[row, col].axis('off')
        
        axes[row, col+1].imshow(mask_np, cmap='gray')
        axes[row, col+1].set_title('GT', fontsize=8)
        axes[row, col+1].axis('off')
        
        color = 'green' if dice > 0.8 else 'orange' if dice > 0.5 else 'red'
        axes[row, col+2].imshow(pred_bin, cmap='gray')
        axes[row, col+2].set_title(f'Pred\nDice:{dice:.2f}', fontsize=8, color=color)
        axes[row, col+2].axis('off')
    
    fig.text(0.5, 0.02, 
            f'XSSR Mean Dice on Test Set: {mean_dice:.4f} ({mean_dice*100:.2f}%)', 
            ha='center', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.06)
    plt.savefig(f"{REPORT}/step7_xssr_test.png", dpi=150, bbox_inches='tight')
    print(f"Saved: {REPORT}/step7_xssr_test.png")
    print(f"XSSR Mean Dice: {mean_dice:.4f}")
    plt.close()


def step8_baseline_test():
    print("Creating STEP 8 visualization...")
    
    model = UNet(in_ch=3).to(device)
    model.load_state_dict(torch.load(f"{OUT}/baseline/unet.pt", map_location=device))
    model.eval()
    
    test_imgs = sorted(glob(f"{DATA}/test/*.png"))
    test_masks = sorted(glob(f"{DATA}/test_masks/*.png"))
    n_test = len(test_imgs)
    
    # Compute dice on ALL test images
    all_dice = []
    for i in range(n_test):
        img_pil = Image.open(test_imgs[i])
        mask_pil = Image.open(test_masks[i])
        
        img_np = preprocess_image(img_pil)
        mask_np = preprocess_mask(mask_pil)
        
        img_tensor = img_to_tensor(img_np)
        with torch.no_grad():
            pred = model(img_tensor)
        pred_np = pred.squeeze().cpu().numpy()
        
        pred_bin = (pred_np > 0.5).astype(np.float32)
        intersection = (pred_bin * mask_np).sum()
        union = pred_bin.sum() + mask_np.sum()
        dice = (2.0 * intersection) / (union + 1e-6)
        all_dice.append(dice)
    
    mean_dice = np.mean(all_dice)
    
    # Visualize first 12
    fig, axes = plt.subplots(4, 9, figsize=(20, 10))
    fig.suptitle(f'STEP 8: BASELINE EVALUATION ON TEST SET\n{n_test} held-out images (NEVER seen during training)', 
                 fontsize=14, fontweight='bold')
    
    for i in range(12):
        row = i // 3
        col = (i % 3) * 3
        
        img_pil = Image.open(test_imgs[i])
        mask_pil = Image.open(test_masks[i])
        
        img_np = preprocess_image(img_pil)
        mask_np = preprocess_mask(mask_pil)
        
        img_tensor = img_to_tensor(img_np)
        with torch.no_grad():
            pred = model(img_tensor)
        pred_np = pred.squeeze().cpu().numpy()
        
        pred_bin = (pred_np > 0.5).astype(np.float32)
        dice = all_dice[i]
        
        img_display = np.array(img_pil.convert('RGB').resize((128, 128))) / 255.0
        
        axes[row, col].imshow(img_display)
        axes[row, col].set_title(f'Test #{i+1}', fontsize=8)
        axes[row, col].axis('off')
        
        axes[row, col+1].imshow(mask_np, cmap='gray')
        axes[row, col+1].set_title('GT', fontsize=8)
        axes[row, col+1].axis('off')
        
        color = 'green' if dice > 0.8 else 'orange' if dice > 0.5 else 'red'
        axes[row, col+2].imshow(pred_bin, cmap='gray')
        axes[row, col+2].set_title(f'Pred\nDice:{dice:.2f}', fontsize=8, color=color)
        axes[row, col+2].axis('off')
    
    fig.text(0.5, 0.02, 
            f'Baseline Mean Dice on Test Set: {mean_dice:.4f} ({mean_dice*100:.2f}%)', 
            ha='center', fontsize=12, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.06)
    plt.savefig(f"{REPORT}/step8_baseline_test.png", dpi=150, bbox_inches='tight')
    print(f"Saved: {REPORT}/step8_baseline_test.png")
    print(f"Baseline Mean Dice: {mean_dice:.4f}")
    plt.close()


def create_all_steps():
    print("\nCreating step-by-step visualizations for RIGA+...\n")
    
    step0_data()
    step1_mae()
    step2_embeddings()
    step3_tsne()
    step4_selection()
    step5_xssr_training()
    step6_baseline_training()
    step7_xssr_test()
    step8_baseline_test()
    
    print("\n" + "="*70)
    print("ALL RIGA+ VISUALIZATIONS COMPLETE")
    print("="*70)
    print(f"\nGenerated files in {REPORT}/")


if __name__ == "__main__":
    create_all_steps()