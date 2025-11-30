import csv
import random
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import torch
from PIL import Image


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """
    Convert a tensor in range [-1, 1] to a PIL image.
    Expects shape (C, H, W).
    """
    t = t.detach().cpu().clamp(-1, 1)
    t = (t + 1) * 0.5  # [0, 1]
    t = (t * 255.0).round().byte()
    if t.shape[0] == 1:
        t = t.repeat(3, 1, 1)
    return Image.fromarray(t.permute(1, 2, 0).numpy())


def save_tensor_image(t: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_pil(t).save(path)


def concat_triplet(label: torch.Tensor, fake: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """
    Concatenate label, generated, and real tensors horizontally for visualization.
    """
    return torch.cat([label, fake, real], dim=2)


def write_csv_row(csv_path: Path, row: Iterable, header: Optional[Iterable] = None) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.exists()
    with csv_path.open("a", newline="") as f:
        writer = csv.writer(f)
        if (not exists) and header is not None:
            writer.writerow(header)
        writer.writerow(row)
