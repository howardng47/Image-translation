from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from pytorch_fid import fid_score
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def _to_uint8(img: torch.Tensor) -> np.ndarray:
    """
    Convert tensor [-1,1] CHW to uint8 HWC.
    """
    img = img.detach().cpu().clamp(-1, 1)
    img = (img + 1) * 0.5
    img = (img * 255.0).round().byte()
    if img.shape[0] == 1:
        img = img.repeat(3, 1, 1)
    return img.permute(1, 2, 0).numpy()


def compute_batch_metrics(fake: torch.Tensor, real: torch.Tensor) -> Tuple[float, float, float]:
    psnr_list: List[float] = []
    ssim_list: List[float] = []
    mae_list: List[float] = []
    for f, r in zip(fake, real):
        f_np = _to_uint8(f)
        r_np = _to_uint8(r)
        psnr_list.append(peak_signal_noise_ratio(r_np, f_np, data_range=255))
        ssim_list.append(structural_similarity(r_np, f_np, channel_axis=2, data_range=255))
        mae_list.append(float(np.mean(np.abs(r_np.astype(np.float32) - f_np.astype(np.float32)))))
    return float(np.mean(psnr_list)), float(np.mean(ssim_list)), float(np.mean(mae_list))


def compute_fid(gen_dir: Path, real_dir: Path, device: str = "cuda") -> float:
    return float(fid_score.calculate_fid_given_paths([str(gen_dir), str(real_dir)], batch_size=32, device=device, dims=2048))


def aggregate_metrics(records: List[Dict[str, float]]) -> Dict[str, float]:
    if not records:
        return {"psnr": 0.0, "ssim": 0.0, "mae": 0.0}
    return {
        "psnr": float(np.mean([r["psnr"] for r in records])),
        "ssim": float(np.mean([r["ssim"] for r in records])),
        "mae": float(np.mean([r["mae"] for r in records])),
    }
