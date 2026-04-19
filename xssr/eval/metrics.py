import torch


def dice_coefficient(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    pred_bin = (pred > 0.5).float()
    inter = (pred_bin * target).sum(dim=(1, 2, 3))
    den = pred_bin.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return (2.0 * inter / den).mean()
