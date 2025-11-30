import argparse
from pathlib import Path

from PIL import Image
from tqdm import tqdm


def split_folder(src_split: Path, dst_split: Path) -> None:
    a_dir = dst_split / f"{src_split.name}A"
    b_dir = dst_split / f"{src_split.name}B"
    a_dir.mkdir(parents=True, exist_ok=True)
    b_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(list(src_split.glob("*.*")))
    for img_path in tqdm(images, desc=f"Splitting {src_split.name}", unit="img"):
        img = Image.open(img_path).convert("RGB")
        w, h = img.size
        mid = w // 2
        photo = img.crop((0, 0, mid, h))
        label = img.crop((mid, 0, w, h))

        # For label->photo, save label as A (input) and photo as B (target).
        label.save(a_dir / img_path.name)
        photo.save(b_dir / img_path.name)


def main():
    parser = argparse.ArgumentParser(description="Split concatenated Cityscapes AB images into A/B folders.")
    parser.add_argument("--src", type=Path, default=Path("datasets/cityscapes_AB"), help="folder with train/val concatenated images")
    parser.add_argument("--dst", type=Path, default=Path("datasets/cityscapes_split"), help="output folder for split A/B images")
    args = parser.parse_args()

    for split in ["train", "val"]:
        split_folder(args.src / split, args.dst)

    print(f"Done. Split dataset saved to: {args.dst}")


if __name__ == "__main__":
    main()
