import os
import json
import torch
from typing import Optional
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from xssr.data.mri_dataset import MRISliceDataset
from xssr.segmentation.unet import UNet


def train_segmentation(
    images_dir: str,
    masks_dir: str,
    indices_json: str,
    out_dir: str,
    epochs: int = 10,
    batch_size: int = 8,
    img_size: int = 128,
    lr: float = 1e-3,
    in_channels: int = 1,
    device: Optional[str] = None
):
    out_dir = os.path.normpath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    selected = json.load(open(indices_json))["selected_indices"]
    
    ds = MRISliceDataset(
        images_dir,
        img_size=img_size,
        mask_dir=masks_dir,
        mask_ratio=0.0,
        in_channels=in_channels
    )
    
    subset = Subset(ds, selected)
    dl = DataLoader(subset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    
    net = UNet(in_ch=in_channels).to(device)
    
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    bce = torch.nn.BCELoss()
    
    print(f"Training U-Net: {len(selected)} samples, in_channels={in_channels}")
    
    best_loss = float('inf')
    
    for ep in range(1, epochs + 1):
        net.train()
        tot = 0.0
        for x, y in tqdm(dl, desc=f"SEG {ep}/{epochs}"):
            x, y = x.to(device), y.to(device)
            p = net(x)
            loss = bce(p, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * x.size(0)
        epoch_loss = tot / len(subset)
        print(f"Epoch {ep}: BCE={epoch_loss:.4f}")
        
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(net.state_dict(), os.path.join(out_dir, "unet.pt"))
            print(f"  → Best model saved (loss={best_loss:.4f})")
    
    print(f"Best U-Net loss: {best_loss:.4f}")