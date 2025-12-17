"""
收集和整理所有实验的三联图
将不同实验的三联图按照实验类型分类存放
"""

import shutil
from pathlib import Path

def collect_triplets():
    """收集所有实验的三联图到专门的文件夹"""
    
    # 定义实验信息
    experiments = {
        'Exp1_GAN+L1': Path('results/city_label2photo/epoch_200/triplets'),
        'Exp2_GAN+L2': Path('results/exp2_GAN_L2/epoch_200/triplets'),
        'Exp3_GAN+Perceptual': Path('results/exp3_GAN_perceptual/epoch_200/triplets'),
        'Exp4_L1_Only': Path('results/exp4_L1_only/epoch_200/triplets'),
        'Exp5_GAN+L1+SSIM': Path('results/exp5_GAN_L1_SSIM/epoch_200/triplets'),
    }
    
    # 创建主输出文件夹
    output_root = Path('提交_生成结果_三联图')
    output_root.mkdir(exist_ok=True)
    
    print("="*80)
    print("开始收集三联图...")
    print("="*80 + "\n")
    
    total_count = 0
    
    for exp_name, triplet_dir in experiments.items():
        triplet_path = Path(triplet_dir)
        
        # 检查目录是否存在
        if not triplet_path.exists():
            print(f"✗ 目录不存在: {triplet_path}")
            continue
        
        # 创建实验对应的输出文件夹
        exp_output_dir = output_root / exp_name
        exp_output_dir.mkdir(exist_ok=True)
        
        # 收集该实验的所有三联图 (支持 .jpg 和 .png)
        triplet_files = sorted(list(triplet_path.glob('*.jpg'))) or sorted(list(triplet_path.glob('*.png')))
        
        if not triplet_files:
            print(f"✗ {exp_name}: 找不到三联图文件")
            continue
        
        # 复制文件（可选：只复制前N张代表性样例）
        # 如果需要全部，注释掉 [:5] 即可
        for idx, src_file in enumerate(triplet_files):
            dst_file = exp_output_dir / src_file.name
            shutil.copy2(src_file, dst_file)
        
        count = len(triplet_files)
        total_count += count
        print(f"✓ {exp_name:<25} 已复制 {count:3d} 张三联图")
    
    print("\n" + "="*80)
    print(f"总计: {total_count} 张三联图")
    print("="*80)
    print(f"\n✓ 所有文件已保存到: {output_root.absolute()}\n")
    
    # 打印文件夹结构
    print("文件夹结构:")
    print(f"{output_root}/")
    for exp_dir in sorted(output_root.iterdir()):
        if exp_dir.is_dir():
            file_count = len(list(exp_dir.glob('*.png')))
            print(f"  ├── {exp_dir.name}/ ({file_count} 张)")


def collect_triplets_limited(limit=5):
    """
    收集每个实验的前N张三联图（减少文件数量）
    """
    
    experiments = {
        'Exp1_GAN+L1': Path('results/city_label2photo/epoch_200/triplets'),
        'Exp2_GAN+L2': Path('results/exp2_GAN_L2/epoch_200/triplets'),
        'Exp3_GAN+Perceptual': Path('results/exp3_GAN_perceptual/epoch_200/triplets'),
        'Exp4_L1_Only': Path('results/exp4_L1_only/epoch_200/triplets'),
        'Exp5_GAN+L1+SSIM': Path('results/exp5_GAN_L1_SSIM/epoch_200/triplets'),
    }
    
    # 创建主输出文件夹
    output_root = Path('提交_生成结果_三联图')
    output_root.mkdir(exist_ok=True)
    
    print("="*80)
    print(f"开始收集三联图 (每个实验最多 {limit} 张)...")
    print("="*80 + "\n")
    
    total_count = 0
    
    for exp_name, triplet_dir in experiments.items():
        triplet_path = Path(triplet_dir)
        
        if not triplet_path.exists():
            print(f"✗ 目录不存在: {triplet_dir}")
            continue
        
        exp_output_dir = output_root / exp_name
        exp_output_dir.mkdir(exist_ok=True)
        
        triplet_files = (sorted(list(triplet_path.glob('*.jpg'))) or sorted(list(triplet_path.glob('*.png'))))[:limit]
        
        if not triplet_files:
            print(f"✗ {exp_name}: 找不到三联图文件")
            continue
        
        for src_file in triplet_files:
            dst_file = exp_output_dir / src_file.name
            shutil.copy2(src_file, dst_file)
        
        count = len(triplet_files)
        total_count += count
        print(f"✓ {exp_name:<25} 已复制 {count:2d} 张三联图")
    
    print("\n" + "="*80)
    print(f"总计: {total_count} 张三联图")
    print("="*80)
    print(f"\n✓ 所有文件已保存到: {output_root.absolute()}\n")


if __name__ == "__main__":
    import sys
    
    print("\n")
    print("三联图收集工具")
    print("-" * 80)
    print("选项1: 收集全部三联图 (可能数量较大)")
    print("选项2: 每个实验只收集前5张 (推荐用于提交)")
    print("-" * 80)
    
    choice = input("请选择 (输入 1 或 2，默认为 2): ").strip()
    
    if choice == "1":
        collect_triplets()
    else:
        collect_triplets_limited(limit=5)
