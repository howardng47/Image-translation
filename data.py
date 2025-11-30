from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def _list_images(folder: Path) -> List[Path]:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in exts])


class SplitPairs(Dataset):
    """
    Dataset for already split Cityscapes-style images:
    root/
      trainA/  (labels)
      trainB/  (photos)
      valA/
      valB/
    """

    def __init__(
        self,
        root: Path,
        split: str = "train",
        load_size: int = 286,
        crop_size: int = 256,
        augment: bool = True,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.load_size = load_size
        self.crop_size = crop_size
        self.augment = augment

        self.A_paths = _list_images(self.root / f"{split}A")
        self.B_paths = _list_images(self.root / f"{split}B")
        assert len(self.A_paths) == len(self.B_paths), "A/B counts must match"
        self.transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])

    def __len__(self) -> int:
        return len(self.A_paths)

    def _resize(self, img: Image.Image) -> Image.Image:
        return img.resize((self.load_size, self.load_size), Image.BICUBIC)

    def _random_crop(self, a: Image.Image, b: Image.Image) -> Tuple[Image.Image, Image.Image]:
        w, h = a.size
        if self.crop_size >= w or self.crop_size >= h:
            return a, b
        x = torch.randint(0, w - self.crop_size + 1, (1,)).item()
        y = torch.randint(0, h - self.crop_size + 1, (1,)).item()
        box = (x, y, x + self.crop_size, y + self.crop_size)
        return a.crop(box), b.crop(box)

    def _center_crop(self, a: Image.Image, b: Image.Image) -> Tuple[Image.Image, Image.Image]:
        w, h = a.size
        x = max(0, (w - self.crop_size) // 2)
        y = max(0, (h - self.crop_size) // 2)
        box = (x, y, x + self.crop_size, y + self.crop_size)
        return a.crop(box), b.crop(box)

    def __getitem__(self, idx: int):
        a = Image.open(self.A_paths[idx]).convert("RGB")
        b = Image.open(self.B_paths[idx]).convert("RGB")

        a = self._resize(a)
        b = self._resize(b)

        if self.augment and self.split == "train":
            a, b = self._random_crop(a, b)
            if torch.rand(1) < 0.5:
                a = a.transpose(Image.FLIP_LEFT_RIGHT)
                b = b.transpose(Image.FLIP_LEFT_RIGHT)
        else:
            a, b = self._center_crop(a, b)

        a = self.transform(a)
        b = self.transform(b)
        name = self.A_paths[idx].name
        return {"A": a, "B": b, "name": name}
