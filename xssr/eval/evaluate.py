import os
import json
import torch
from typing import Optional
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from xssr.data.mri_dataset import MRISliceDataset
from xssr.segmentation.unet import UNet
from xssr.eval.metrics import dice_coefficient


def evaluate_seg(
    images_dir: str,
    masks_dir: str,
    ckpt: str,
    indices_json: str,
    img_size: int = 128,
    batch_size: int = 8,
    in_channels: int = 1,
    device: Optional[str] = None,
    results_path: Optional[str] = None,
):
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
    dl = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    net = UNet(in_ch=in_channels).to(device)
    net.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    net.eval()
    
    print(f"Evaluating: {len(selected)} samples, in_channels={in_channels}")
    
    vals = []
    with torch.no_grad():
        for x, y in tqdm(dl, desc="EVAL"):
            x, y = x.to(device), y.to(device)
            p = net(x)
            d = dice_coefficient(p, y).item()
            vals.append(d)
    
    mean_dice = sum(vals) / len(vals)
    print(f"Mean Dice: {mean_dice:.4f}")
    
    # Save results to JSON if path provided
    if results_path:
        os.makedirs(os.path.dirname(results_path), exist_ok=True)
        result = {
            "mean_dice": round(mean_dice, 6),
            "n_samples": len(selected),
            "checkpoint": ckpt,
        }
        with open(results_path, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Results saved to {results_path}")
    
    return mean_dice