
# Cityscapes Label → Photo (PyTorch)

Modern PyTorch pipeline for the Cityscapes label → photo pix2pix experiment, including data prep, training, visualizations, and PSNR/SSIM/MAE/FID logging each epoch.

The legacy Torch7 implementation from the original `phillipi/pix2pix` paper is still here for reference (`*.lua` files), but the Python code below is self-contained and ready to run.

## Environment
- Python ≥ 3.8, CUDA ≥ 11.3
- Install deps: `pip install -r requirements.txt`

## Data
Download the concatenated Cityscapes-style dataset (left=photo, right=label) from https://gitcode.com/open-source-toolkit/04615 and place it at `datasets/cityscapes_AB/train/*.png` and `datasets/cityscapes_AB/val/*.png`.

Split into A/B folders (A=label input, B=photo target):
```bash
python prepare_cityscapes.py --src datasets/cityscapes_AB --dst datasets/cityscapes_split
```
This creates:
```
datasets/cityscapes_split/
  trainA/  (labels)
  trainB/  (photos)
  valA/
  valB/
```

## Train (label → photo)
```bash
python train.py \
  --dataroot datasets/cityscapes_split \
  --name city_label2photo \
  --epochs 200 \
  --batch_size 4 \
  --lr 2e-4 \
  --lambda_L1 100 \
  --amp    # drop if you prefer full precision
```
Outputs:
- Checkpoints: `checkpoints/<name>/net[G|D]_epoch_XXX.pth`
- Visuals & triplets per epoch: `results/<name>/epoch_XXX/`
- Metrics log (per-epoch loss + PSNR/SSIM/MAE/FID): `logs/<name>.csv`

## Evaluate a saved epoch
If you only need metrics for a specific epoch directory:
```bash
python evaluate.py \
  --gen_dir results/city_label2photo/epoch_010/generated \
  --gt_dir  results/city_label2photo/epoch_010/ground_truth
```

## Files (Python)
- `prepare_cityscapes.py` — split concatenated Cityscapes AB images into trainA/trainB/valA/valB
- `train.py` — Pix2Pix training + per-epoch validation, visuals, PSNR/SSIM/MAE/FID
- `evaluate.py` — standalone metric runner for any generated/gt folders
- `data.py` — dataset + augmentations
- `models.py` — U-Net generator + 70×70 PatchGAN discriminator + GAN loss
- `metrics.py` — PSNR/SSIM/MAE/FID helpers
- `utils.py` — seeding, image IO, CSV logging

## Notes
- Direction is fixed to label → photo (A→B). The split script saves label images as `*A` and photos as `*B`.
- FID is computed on the saved epoch folders; keep them intact for reproducible numbers.
- The Torch7 code from the original repo remains untouched if you want to compare.
