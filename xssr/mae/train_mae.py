"""
MAE training and embedding generation
"""
import os
import torch
import numpy as np
from typing import Optional
from torch.utils.data import DataLoader
from tqdm import tqdm

from xssr.data.mri_dataset import MRISliceDataset
from xssr.mae.model import SimpleMAE


def train(
    source_dir: str,
    out_dir: str,
    epochs: int = 10,
    batch_size: int = 16,
    img_size: int = 128,
    lr: float = 1e-3,
    in_channels: int = 1,
    device: Optional[str] = None
):
    out_dir = os.path.normpath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    ds = MRISliceDataset(
        source_dir,
        img_size=img_size,
        mask_ratio=0.5,
        in_channels=in_channels
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    
    print(f"Training MAE on {len(ds)} images, in_channels={in_channels}")
    
    model = SimpleMAE(in_channels=in_channels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = torch.nn.L1Loss()
    
    best_loss = float('inf')
    
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for masked, target in tqdm(dl, desc=f"MAE {epoch}/{epochs}"):
            masked, target = masked.to(device), target.to(device)
            pred = model(masked)
            loss = loss_fn(pred, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item() * masked.size(0)
        epoch_loss = running / len(ds)
        print(f"Epoch {epoch}: L1={epoch_loss:.4f}")
        
        # Save best model
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), os.path.join(out_dir, "mae.pt"))
            torch.save(model.encoder.state_dict(), os.path.join(out_dir, "mae_encoder.pt"))
            print(f"  → Best model saved (loss={best_loss:.4f})")
    
    print(f"Best MAE loss: {best_loss:.4f}")
    print(f"Saved to {out_dir}")


def embed(
    ckpt_path: str,
    image_dir: str,
    out_npy: str,
    batch_size: int = 32,
    img_size: int = 128,
    in_channels: int = 1,
    device: Optional[str] = None
):
    out_npy = os.path.normpath(out_npy)
    os.makedirs(os.path.dirname(out_npy), exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    ds = MRISliceDataset(
        image_dir,
        img_size=img_size,
        mask_ratio=0.0,
        in_channels=in_channels
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    model = SimpleMAE(in_channels=in_channels).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    
    # Determine if checkpoint is encoder-only or full model
    sample_key = list(state.keys())[0]
    if sample_key.startswith("encoder."):
        # Full model checkpoint — load everything
        model.load_state_dict(state, strict=True)
        print(f"Loaded full model from {ckpt_path}")
    else:
        # Encoder-only checkpoint — load into encoder
        model.encoder.load_state_dict(state, strict=True)
        print(f"Loaded encoder weights from {ckpt_path}")
    
    model.eval()
    embs = []
    with torch.no_grad():
        for imgs in tqdm(dl, desc="Embedding"):
            imgs = imgs.to(device)
            z = model.encode(imgs)
            embs.append(z.cpu().numpy())
    
    arr = np.concatenate(embs, 0)
    np.save(out_npy, arr)
    print(f"Saved {out_npy}, shape={arr.shape}")