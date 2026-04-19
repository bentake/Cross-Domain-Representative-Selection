"""
Dataset class supporting both grayscale (1 channel) and RGB (3 channels)
"""
import os
import glob
import numpy as np
from typing import Optional
from PIL import Image
import torch
from torch.utils.data import Dataset


def _read_image(path: str, mode: str = "RGB") -> np.ndarray:
    """Read image as RGB or grayscale."""
    ext = os.path.splitext(path)[1].lower()
    if ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
        img = Image.open(path)
        if mode == "RGB":
            return np.array(img.convert("RGB"), dtype=np.float32)
        else:
            return np.array(img.convert("L"), dtype=np.float32)
    raise ValueError(f"Unsupported format: {ext}")


def _read_mask(path: str) -> np.ndarray:
    """Read mask as grayscale."""
    return np.array(Image.open(path).convert("L"), dtype=np.float32)


def _normalize(img: np.ndarray) -> np.ndarray:
    """Normalize image (works for both grayscale and RGB)."""
    if img.ndim == 3:  # RGB
        for c in range(3):
            ch = img[:, :, c]
            img[:, :, c] = (ch - np.mean(ch)) / (np.std(ch) + 1e-6)
    else:  # Grayscale
        img = (img - np.mean(img)) / (np.std(img) + 1e-6)
    return img


def _to_01(img: np.ndarray) -> np.ndarray:
    """Scale to [0, 1] range."""
    return (img - img.min()) / (img.max() - img.min() + 1e-6)


def _resize(img: np.ndarray, size: int, is_mask: bool = False) -> np.ndarray:
    """Resize image or mask to square."""
    interp = Image.NEAREST if is_mask else Image.BILINEAR
    if img.ndim == 3:
        pil = Image.fromarray(img.astype(np.uint8))
    else:
        pil = Image.fromarray(img)
    pil = pil.resize((size, size), interp)
    return np.array(pil, dtype=np.float32)


class MRISliceDataset(Dataset):
    """
    Dataset for medical images (grayscale or RGB).
    
    Args:
        image_dir: Directory with images
        img_size: Resize to this size
        mask_dir: Directory with masks (for segmentation)
        mask_ratio: Random masking ratio (for MAE training)
        in_channels: 1 for grayscale, 3 for RGB
    """
    def __init__(
        self,
        image_dir: str,
        img_size: int = 128,
        mask_dir: Optional[str] = None,
        mask_ratio: float = 0.0,
        in_channels: int = 1
    ):
        exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
        self.paths = sorted([
            p for p in glob.glob(os.path.join(image_dir, "*"))
            if p.lower().endswith(exts)
        ])
        self.img_size = img_size
        self.mask_dir = mask_dir
        self.mask_ratio = mask_ratio
        self.in_channels = in_channels
        self.mode = "RGB" if in_channels == 3 else "L"
        
        self.mask_paths = {}
        if mask_dir:
            for p in glob.glob(os.path.join(mask_dir, "*")):
                self.mask_paths[os.path.basename(p)] = p

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        p = self.paths[idx]
        
        # Read and process image
        img = _read_image(p, mode=self.mode)
        img = _resize(img, self.img_size)
        img = _normalize(img)
        img = _to_01(img)
        
        # Convert to tensor
        if self.in_channels == 3:
            x = torch.from_numpy(img).permute(2, 0, 1).float()  # (3, H, W)
        else:
            x = torch.from_numpy(img).unsqueeze(0).float()  # (1, H, W)
        
        # Segmentation mode
        if self.mask_dir:
            name = os.path.basename(p)
            mpath = self._match(name)
            if mpath is None:
                m = np.zeros((self.img_size, self.img_size), dtype=np.float32)
            else:
                m = _read_mask(mpath)
                m = _resize(m, self.img_size, is_mask=True)
                m = (m > 127).astype(np.float32)
            y = torch.from_numpy(m).unsqueeze(0).float()
            return x, y
        
        # MAE mode
        if self.mask_ratio > 0.0:
            c, h, w = x.shape
            mask = torch.ones_like(x)
            num = int(h * w * self.mask_ratio)
            idxs = torch.randperm(h * w)[:num]
            for ch in range(c):
                mask[ch].view(-1)[idxs] = 0.0
            return x * mask, x
        
        # Embedding mode
        return x

    def _match(self, name: str) -> Optional[str]:
        noext = os.path.splitext(name)[0]
        for k, v in self.mask_paths.items():
            if os.path.splitext(k)[0] == noext:
                return v
        return None