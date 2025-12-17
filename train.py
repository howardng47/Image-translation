import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import SplitPairs
from metrics import aggregate_metrics, compute_batch_metrics, compute_fid
from models import GANLoss, PatchDiscriminator, UNetGenerator
from utils import concat_triplet, save_tensor_image, set_seed, write_csv_row


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pix2Pix training for Cityscapes label -> photo.")
    parser.add_argument("--dataroot", type=Path, default=Path("datasets/cityscapes_split"), help="root with trainA/trainB/valA/valB")
    parser.add_argument("--name", type=str, default="city_label2photo", help="experiment name for checkpoints/results")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--limit_train_batches", type=int, default=0, help="cap train batches per epoch (0 = no cap)")
    parser.add_argument("--limit_val_batches", type=int, default=0, help="cap val batches per epoch (0 = no cap)")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lambda_L1", type=float, default=100.0)
    parser.add_argument("--input_nc", type=int, default=3)
    parser.add_argument("--output_nc", type=int, default=3)
    parser.add_argument("--ngf", type=int, default=64)
    parser.add_argument("--ndf", type=int, default=64)
    parser.add_argument("--load_size", type=int, default=286)
    parser.add_argument("--crop_size", type=int, default=256)
    parser.add_argument("--amp", action="store_true", help="use mixed precision")
    parser.add_argument("--device", default="cuda", help="cuda or cpu")
    parser.add_argument("--val_freq", type=int, default=1, help="validate every N epochs")
    parser.add_argument("--save_freq", type=int, default=10, help="checkpoint every N epochs")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def setup_loaders(args: argparse.Namespace):
    train_set = SplitPairs(args.dataroot, "train", args.load_size, args.crop_size, augment=True)
    val_set = SplitPairs(args.dataroot, "val", args.load_size, args.crop_size, augment=False)
    pin_memory = args.device == "cuda" and torch.cuda.is_available()
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin_memory
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin_memory
    )
    return train_loader, val_loader


def save_visuals(label, fake, real, epoch_dir: Path, names: List[str]) -> None:
    label_dir = epoch_dir / "label"
    fake_dir = epoch_dir / "generated"
    real_dir = epoch_dir / "ground_truth"
    triplet_dir = epoch_dir / "triplets"
    for i in range(label.size(0)):
        name = names[i]
        save_tensor_image(label[i], label_dir / name)
        save_tensor_image(fake[i], fake_dir / name)
        save_tensor_image(real[i], real_dir / name)
        triplet = concat_triplet(label[i], fake[i], real[i])
        save_tensor_image(triplet, triplet_dir / name)


def validate(
    netG: UNetGenerator,
    val_loader: DataLoader,
    device: torch.device,
    epoch_dir: Path,
    limit_val_batches: int = 0,
) -> Dict[str, float]:
    netG.eval()
    records = []
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(val_loader, desc="Val")):
            real_A = batch["A"].to(device)
            real_B = batch["B"].to(device)
            fake_B = netG(real_A)
            save_visuals(real_A, fake_B, real_B, epoch_dir, batch["name"])
            psnr, ssim, mae = compute_batch_metrics(fake_B, real_B)
            records.append({"psnr": psnr, "ssim": ssim, "mae": mae})
            if limit_val_batches and (batch_idx + 1) >= limit_val_batches:
                break

    metrics = aggregate_metrics(records)
    metrics["fid"] = compute_fid(epoch_dir / "generated", epoch_dir / "ground_truth", device=device.type)
    return metrics


def save_checkpoint(
    netG: UNetGenerator,
    netD: PatchDiscriminator,
    optimizer_G,
    optimizer_D,
    scaler: torch.amp.GradScaler,
    epoch: int,
    checkpoints: Path,
) -> None:
    """保存训练检查点"""
    checkpoint = {
        "epoch": epoch,
        "netG_state_dict": netG.state_dict(),
        "netD_state_dict": netD.state_dict(),
        "optimizer_G_state_dict": optimizer_G.state_dict(),
        "optimizer_D_state_dict": optimizer_D.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
    }
    checkpoint_path = checkpoints / "latest_checkpoint.pth"
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved at epoch {epoch}")


def load_checkpoint(
    checkpoints: Path,
    netG: UNetGenerator,
    netD: PatchDiscriminator,
    optimizer_G,
    optimizer_D,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> int:
    """加载最新的检查点，返回起始 epoch"""
    checkpoint_path = checkpoints / "latest_checkpoint.pth"
    if not checkpoint_path.exists():
        print("No checkpoint found. Starting training from scratch.")
        return 1

    checkpoint = torch.load(checkpoint_path, map_location=device)
    netG.load_state_dict(checkpoint["netG_state_dict"])
    netD.load_state_dict(checkpoint["netD_state_dict"])
    optimizer_G.load_state_dict(checkpoint["optimizer_G_state_dict"])
    optimizer_D.load_state_dict(checkpoint["optimizer_D_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])
    
    start_epoch = checkpoint["epoch"] + 1
    print(f"Checkpoint loaded. Resuming training from epoch {start_epoch}")
    return start_epoch


def train():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    train_loader, val_loader = setup_loaders(args)

    netG = UNetGenerator(args.input_nc, args.output_nc, args.ngf).to(device)
    netD = PatchDiscriminator(args.input_nc, args.output_nc, args.ndf).to(device)

    criterionGAN = GANLoss().to(device)
    criterionL1 = torch.nn.L1Loss()
    optimizer_G = torch.optim.Adam(netG.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(netD.parameters(), lr=args.lr, betas=(0.5, 0.999))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    checkpoints = Path("checkpoints") / args.name
    results_root = Path("results") / args.name
    logs_path = Path("logs") / f"{args.name}.csv"
    checkpoints.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    # 加载检查点并获取起始 epoch
    start_epoch = load_checkpoint(checkpoints, netG, netD, optimizer_G, optimizer_D, scaler, device)

    for epoch in range(start_epoch, args.epochs + 1):
        netG.train()
        netD.train()
        loss_G_running = 0.0
        loss_D_running = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for batch_idx, batch in enumerate(progress):
            real_A = batch["A"].to(device)
            real_B = batch["B"].to(device)

            # Train Discriminator
            optimizer_D.zero_grad()
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                fake_B = netG(real_A)
                pred_real = netD(real_A, real_B)
                pred_fake = netD(real_A, fake_B.detach())
                loss_D_real = criterionGAN(pred_real, True)
                loss_D_fake = criterionGAN(pred_fake, False)
                loss_D = 0.5 * (loss_D_real + loss_D_fake)
            scaler.scale(loss_D).backward()
            scaler.step(optimizer_D)

            # Train Generator
            optimizer_G.zero_grad()
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                pred_fake = netD(real_A, fake_B)
                loss_G_GAN = criterionGAN(pred_fake, True)
                loss_G_L1 = criterionL1(fake_B, real_B) * args.lambda_L1
                loss_G = loss_G_GAN + loss_G_L1
            scaler.scale(loss_G).backward()
            scaler.step(optimizer_G)
            scaler.update()

            loss_G_running += loss_G.item()
            loss_D_running += loss_D.item()
            progress.set_postfix({"loss_G": loss_G.item(), "loss_D": loss_D.item()})
            if args.limit_train_batches and (batch_idx + 1) >= args.limit_train_batches:
                break

        avg_loss_G = loss_G_running / len(train_loader)
        avg_loss_D = loss_D_running / len(train_loader)
        metrics: Dict[str, float] = {}

        if epoch % args.val_freq == 0:
            epoch_dir = results_root / f"epoch_{epoch:03d}"
            epoch_dir.mkdir(parents=True, exist_ok=True)
            metrics = validate(netG, val_loader, device, epoch_dir, args.limit_val_batches)

        if epoch % args.save_freq == 0 or epoch == args.epochs:
            torch.save(netG.state_dict(), checkpoints / f"netG_epoch_{epoch:03d}.pth")
            torch.save(netD.state_dict(), checkpoints / f"netD_epoch_{epoch:03d}.pth")

        # 保存每个 epoch 的检查点用于断点续训
        save_checkpoint(netG, netD, optimizer_G, optimizer_D, scaler, epoch, checkpoints)

        row = [epoch, avg_loss_G, avg_loss_D, metrics.get("psnr", ""), metrics.get("ssim", ""), metrics.get("mae", ""), metrics.get("fid", "")]
        write_csv_row(logs_path, row, header=["epoch", "loss_G", "loss_D", "psnr", "ssim", "mae", "fid"])
        print(
            f"Epoch {epoch}: G {avg_loss_G:.4f} | D {avg_loss_D:.4f} | "
            f"PSNR {metrics.get('psnr', 0):.3f} SSIM {metrics.get('ssim', 0):.4f} "
            f"MAE {metrics.get('mae', 0):.4f} FID {metrics.get('fid', 0):.3f}"
        )


if __name__ == "__main__":
    train()