import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from tqdm import tqdm

from metrics import compute_fid


def load_uint8(path: Path):
    return np.array(Image.open(path).convert("RGB"))


def main():
    parser = argparse.ArgumentParser(description="Compute PSNR/SSIM/MAE/FID between generated and ground truth images.")
    parser.add_argument("--gen_dir", type=Path, required=True, help="Folder with generated images")
    parser.add_argument("--gt_dir", type=Path, required=True, help="Folder with ground-truth target images")
    parser.add_argument("--device", default="cuda", help="Device for FID (cuda/cpu)")
    args = parser.parse_args()

    gen_files = sorted([p for p in args.gen_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
    psnr_list = []
    ssim_list = []
    mae_list = []

    for g in tqdm(gen_files, desc="Local metrics"):
        t = args.gt_dir / g.name
        if not t.exists():
            continue
        g_img = load_uint8(g)
        t_img = load_uint8(t)
        psnr_list.append(peak_signal_noise_ratio(t_img, g_img, data_range=255))
        ssim_list.append(structural_similarity(t_img, g_img, channel_axis=2, data_range=255))
        mae_list.append(float(np.mean(np.abs(t_img.astype(np.float32) - g_img.astype(np.float32)))))

    psnr = float(np.mean(psnr_list))
    ssim = float(np.mean(ssim_list))
    mae = float(np.mean(mae_list))
    fid = compute_fid(args.gen_dir, args.gt_dir, device=args.device)

    print(f"PSNR: {psnr:.3f}")
    print(f"SSIM: {ssim:.4f}")
    print(f"MAE : {mae:.4f}")
    print(f"FID : {fid:.3f}")


if __name__ == "__main__":
    main()
