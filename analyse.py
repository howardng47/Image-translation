import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_experiment_logs():
    """加载所有实验的日志"""
    experiments = {
        'Exp1: GAN+L1': 'logs/city_label2photo.csv',
        'Exp2: GAN+L2': 'logs/exp2_GAN_L2.csv',
        'Exp3: GAN+Perceptual': 'logs/exp3_GAN_perceptual.csv',
        'Exp4: L1 Only': 'logs/exp4_L1_only.csv',
        'Exp5: GAN+L1+SSIM': 'logs/exp5_GAN_L1_SSIM.csv',
    }
    
    data = {}
    for exp_name, log_path in experiments.items():
        try:
            df = pd.read_csv(log_path)
            data[exp_name] = df
            print(f"✓ 加载成功: {exp_name}")
        except FileNotFoundError:
            print(f"✗ 文件不存在: {log_path}")
    
    return data


def plot_training_process(data):
    """绘制完整训练过程曲线（单独为每个实验）"""
    for exp_name, df in data.items():
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'{exp_name} - 训练过程曲线', fontsize=16, fontweight='bold', y=1.00)
        
        # Loss_G
        axes[0, 0].plot(df['epoch'], df['loss_G'], color='#FF6B6B', linewidth=2.5, label='Loss_G')
        axes[0, 0].fill_between(df['epoch'], df['loss_G'], alpha=0.3, color='#FF6B6B')
        axes[0, 0].set_xlabel('Epoch', fontsize=11)
        axes[0, 0].set_ylabel('Loss', fontsize=11)
        axes[0, 0].set_title('Generator Loss (越低越好)', fontsize=12, fontweight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        # Loss_D
        axes[0, 1].plot(df['epoch'], df['loss_D'], color='#4ECDC4', linewidth=2.5, label='Loss_D')
        axes[0, 1].fill_between(df['epoch'], df['loss_D'], alpha=0.3, color='#4ECDC4')
        axes[0, 1].set_xlabel('Epoch', fontsize=11)
        axes[0, 1].set_ylabel('Loss', fontsize=11)
        axes[0, 1].set_title('Discriminator Loss (越低越好)', fontsize=12, fontweight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        
        # PSNR & SSIM
        valid_psnr = df[df['psnr'].notna()]
        valid_ssim = df[df['ssim'].notna()]
        
        ax2 = axes[1, 0]
        ax2_twin = ax2.twinx()
        
        line1 = ax2.plot(valid_psnr['epoch'], valid_psnr['psnr'], 'o-', color='#45B7D1', 
                        linewidth=2.5, markersize=5, label='PSNR')
        line2 = ax2_twin.plot(valid_ssim['epoch'], valid_ssim['ssim'], 's-', color='#F7DC6F', 
                             linewidth=2.5, markersize=5, label='SSIM')
        
        ax2.set_xlabel('Epoch', fontsize=11)
        ax2.set_ylabel('PSNR (越高越好)', fontsize=11, color='#45B7D1')
        ax2_twin.set_ylabel('SSIM (越高越好)', fontsize=11, color='#F7DC6F')
        ax2.set_title('PSNR & SSIM', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.tick_params(axis='y', labelcolor='#45B7D1')
        ax2_twin.tick_params(axis='y', labelcolor='#F7DC6F')
        
        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax2.legend(lines, labels, loc='upper left')
        
        # MAE & FID
        valid_mae = df[df['mae'].notna()]
        valid_fid = df[df['fid'].notna()]
        
        ax3 = axes[1, 1]
        ax3_twin = ax3.twinx()
        
        line3 = ax3.plot(valid_mae['epoch'], valid_mae['mae'], '^-', color='#BB8FCE', 
                        linewidth=2.5, markersize=5, label='MAE')
        line4 = ax3_twin.plot(valid_fid['epoch'], valid_fid['fid'], 'd-', color='#F8B195', 
                             linewidth=2.5, markersize=5, label='FID')
        
        ax3.set_xlabel('Epoch', fontsize=11)
        ax3.set_ylabel('MAE (越低越好)', fontsize=11, color='#BB8FCE')
        ax3_twin.set_ylabel('FID (越低越好)', fontsize=11, color='#F8B195')
        ax3.set_title('MAE & FID', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.tick_params(axis='y', labelcolor='#BB8FCE')
        ax3_twin.tick_params(axis='y', labelcolor='#F8B195')
        
        lines = line3 + line4
        labels = [l.get_label() for l in lines]
        ax3.legend(lines, labels, loc='upper right')
        
        plt.tight_layout()
        exp_short_name = exp_name.replace('Exp', '').replace(': ', '_').replace('+', '_')
        plt.savefig(f'results/training_process_{exp_short_name}.png', dpi=300, bbox_inches='tight')
        print(f"✓ 已保存: results/training_process_{exp_short_name}.png")
        plt.close()


def plot_loss_comparison(data):
    """绘制损失函数对比图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss_G
    for exp_name, df in data.items():
        axes[0].plot(df['epoch'], df['loss_G'], marker='o', label=exp_name, linewidth=2.5, markersize=3)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Generator Loss', fontsize=12)
    axes[0].set_title('Generator Loss 对比', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)
    
    # Loss_D
    for exp_name, df in data.items():
        axes[1].plot(df['epoch'], df['loss_D'], marker='s', label=exp_name, linewidth=2.5, markersize=3)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Discriminator Loss', fontsize=12)
    axes[1].set_title('Discriminator Loss 对比', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/01_loss_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ 已保存: results/01_loss_comparison.png")
    plt.close()


def plot_metrics_comparison(data):
    """绘制指标对比图"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    metrics = ['psnr', 'ssim', 'mae', 'fid']
    titles = ['PSNR - 峰值信噪比 (越高越好)', 'SSIM - 结构相似性 (越高越好)', 
              'MAE - 平均绝对误差 (越低越好)', 'FID - 感知质量 (越低越好)']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#F7DC6F', '#BB8FCE']
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    
    for metric, title, pos in zip(metrics, titles, positions):
        ax = axes[pos]
        color_idx = 0
        for exp_name, df in data.items():
            # 移除空值
            valid_data = df[df[metric].notna()]
            if len(valid_data) > 0:
                ax.plot(valid_data['epoch'], valid_data[metric], marker='o', label=exp_name, 
                       linewidth=2.5, markersize=4, color=colors[color_idx], alpha=0.8)
                color_idx += 1
        
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel(metric.upper(), fontsize=11)
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/02_metrics_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ 已保存: results/02_metrics_comparison.png")
    plt.close()


def plot_final_metrics_bar(data):
    """绘制最终指标柱状图对比"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('最终指标对比 (Epoch 200)', fontsize=16, fontweight='bold', y=1.00)
    
    metrics = ['psnr', 'ssim', 'mae', 'fid']
    titles = ['PSNR (越高越好)', 'SSIM (越高越好)', 'MAE (越低越好)', 'FID (越低越好)']
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
    
    for metric, title, pos in zip(metrics, titles, positions):
        ax = axes[pos]
        exp_names = []
        final_values = []
        
        for exp_name, df in data.items():
            valid_data = df[df[metric].notna()]
            if len(valid_data) > 0:
                final_value = valid_data[metric].iloc[-1]
                exp_names.append(exp_name.replace('Exp', '').strip())
                final_values.append(final_value)
        
        bars = ax.bar(exp_names, final_values, color=colors[:len(exp_names)], alpha=0.8, 
                     edgecolor='black', linewidth=2)
        
        # 在柱子上显示数值
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}',
                   ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        ax.set_ylabel(metric.upper(), fontsize=11, fontweight='bold')
        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('results/03_final_metrics_bar.png', dpi=300, bbox_inches='tight')
    print("✓ 已保存: results/03_final_metrics_bar.png")
    plt.close()


def plot_metric_heatmap(data):
    """绘制指标热力图"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('指标热力图 - 训练过程演变', fontsize=16, fontweight='bold')
    
    metrics = ['psnr', 'ssim', 'mae', 'fid']
    titles = ['PSNR 热力图', 'SSIM 热力图', 'MAE 热力图', 'FID 热力图']
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    
    for metric, title, pos in zip(metrics, titles, positions):
        ax = axes[pos]
        
        # 构建矩阵
        matrix_data = []
        exp_names_list = []
        
        for exp_name, df in data.items():
            valid_data = df[df[metric].notna()]
            if len(valid_data) > 0:
                exp_names_list.append(exp_name.replace('Exp', '').strip())
                # 每20个epoch取一个样本
                sampled_values = valid_data[metric].iloc[::max(1, len(valid_data)//10)].values
                # 归一化到 0-1
                if metric in ['mae', 'fid']:  # 越低越好
                    sampled_values = 1 - (sampled_values - sampled_values.min()) / (sampled_values.max() - sampled_values.min() + 1e-8)
                else:  # 越高越好
                    sampled_values = (sampled_values - sampled_values.min()) / (sampled_values.max() - sampled_values.min() + 1e-8)
                matrix_data.append(sampled_values)
        
        # 绘制热力图
        if matrix_data:
            matrix = np.array(matrix_data)
            im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto')
            
            ax.set_yticks(range(len(exp_names_list)))
            ax.set_yticklabels(exp_names_list)
            ax.set_xlabel('Training Progress (每20 Epoch)', fontsize=10)
            ax.set_title(title, fontsize=12, fontweight='bold')
            
            plt.colorbar(im, ax=ax, label='Performance (0-1)')
    
    plt.tight_layout()
    plt.savefig('results/04_metric_heatmap.png', dpi=300, bbox_inches='tight')
    print("✓ 已保存: results/04_metric_heatmap.png")
    plt.close()


def generate_summary_report(data):
    """生成总结报告"""
    report = "=" * 90 + "\n"
    report += "图像翻译模型 - 损失函数对比实验总结报告\n"
    report += "=" * 90 + "\n\n"
    
    # 最终指标表格
    report += "【最终指标对比 (Epoch 200)】\n"
    report += "-" * 90 + "\n"
    report += f"{'实验名称':<25} {'PSNR (↑)':<15} {'SSIM (↑)':<15} {'MAE (↓)':<15} {'FID (↓)':<15}\n"
    report += "-" * 90 + "\n"
    
    summary_data = {}
    for exp_name, df in data.items():
        psnr = df['psnr'].dropna().iloc[-1] if len(df['psnr'].dropna()) > 0 else 'N/A'
        ssim = df['ssim'].dropna().iloc[-1] if len(df['ssim'].dropna()) > 0 else 'N/A'
        mae = df['mae'].dropna().iloc[-1] if len(df['mae'].dropna()) > 0 else 'N/A'
        fid = df['fid'].dropna().iloc[-1] if len(df['fid'].dropna()) > 0 else 'N/A'
        
        summary_data[exp_name] = {'PSNR': psnr, 'SSIM': ssim, 'MAE': mae, 'FID': fid}
        
        psnr_str = f"{psnr:.3f}" if isinstance(psnr, float) else psnr
        ssim_str = f"{ssim:.4f}" if isinstance(ssim, float) else ssim
        mae_str = f"{mae:.3f}" if isinstance(mae, float) else mae
        fid_str = f"{fid:.3f}" if isinstance(fid, float) else fid
        
        report += f"{exp_name:<25} {psnr_str:<15} {ssim_str:<15} {mae_str:<15} {fid_str:<15}\n"
    
    report += "\n" + "=" * 90 + "\n"
    report += "【指标说明】\n"
    report += "-" * 90 + "\n"
    report += "PSNR (峰值信噪比)      : 衡量生成图与真实图的像素误差，越高越好 (>20为可接受)\n"
    report += "SSIM (结构相似性)      : 衡量结构一致性与纹理保真度，越高越好 (0-1, 1为完全相同)\n"
    report += "MAE (平均绝对误差)     : 衡量像素级平均偏差，越低越好\n"
    report += "FID (Fréchet距离)      : 衡量生成分布与真实分布的距离，越低越好\n"
    report += "\n"
    
    report += "=" * 90 + "\n"
    report += "【损失函数分析】\n"
    report += "-" * 90 + "\n"
    report += "Exp1 (GAN+L1)\n"
    report += "  • 优点: 平衡对抗和像素级约束，是标准Pix2Pix方法\n"
    report += "  • 特点: L1损失直接约束像素差异，生成结构化结果\n\n"
    
    report += "Exp2 (GAN+L2)\n"
    report += "  • 特点: L2(MSE)损失可能导致模糊结果\n"
    report += "  • 对比: 通常PSNR较低，FID较高\n\n"
    
    report += "Exp3 (GAN+感知损失)\n"
    report += "  • 优点: 强调高级特征相似性，不依赖像素级匹配\n"
    report += "  • 特点: 可产生感知上更真实的结果\n\n"
    
    report += "Exp4 (L1仅)\n"
    report += "  • 特点: 移除对抗损失，纯重建方法\n"
    report += "  • 缺陷: 生成结果可能缺乏真实感和细节\n\n"
    
    report += "Exp5 (GAN+L1+SSIM)\n"
    report += "  • 优点: 结合多种约束，同时关注像素、结构和感知\n"
    report += "  • 特点: 可能产生最全面的约束\n\n"
    
    report += "=" * 90 + "\n"
    report += "【结论与建议】\n"
    report += "-" * 90 + "\n"
    
    # 找最佳模型
    best_fid = min((v['FID'] for v in summary_data.values() if isinstance(v['FID'], float)), default=float('inf'))
    best_fid_exp = [k for k, v in summary_data.items() if isinstance(v['FID'], float) and v['FID'] == best_fid][0]
    
    best_psnr = max((v['PSNR'] for v in summary_data.values() if isinstance(v['PSNR'], float)), default=0)
    best_psnr_exp = [k for k, v in summary_data.items() if isinstance(v['PSNR'], float) and v['PSNR'] == best_psnr][0]
    
    best_ssim = max((v['SSIM'] for v in summary_data.values() if isinstance(v['SSIM'], float)), default=0)
    best_ssim_exp = [k for k, v in summary_data.items() if isinstance(v['SSIM'], float) and v['SSIM'] == best_ssim][0]
    
    report += f"\n1. 最佳综合性能: {best_fid_exp}\n"
    report += f"   - FID最低 (感知质量最好): {best_fid:.3f}\n\n"
    
    report += f"2. 像素级精准度: {best_psnr_exp}\n"
    report += f"   - PSNR最高: {best_psnr:.3f}\n\n"
    
    report += f"3. 结构相似性: {best_ssim_exp}\n"
    report += f"   - SSIM最高: {best_ssim:.4f}\n\n"
    
    report += "4. 主观质量评估:\n"
    report += "   请查看 results/<实验名>/epoch_200/triplets/ 目录\n"
    report += "   评估以下方面:\n"
    report += "   ✓ 边缘清晰度和细节保留\n"
    report += "   ✓ 颜色真实感和光影效果\n"
    report += "   ✓ 纹理细节的逼真性\n"
    report += "   ✓ 整体视觉协调性\n\n"
    
    report += "=" * 90 + "\n"
    
    return report


def main():
    print("="*80)
    print("开始加载实验数据...")
    print("="*80 + "\n")
    data = load_experiment_logs()
    
    if not data:
        print("错误: 没有找到任何日志文件!")
        return
    
    print("\n" + "="*80)
    print("开始绘制对比图表...")
    print("="*80 + "\n")
    
    # 绘制训练过程曲线（单个实验）
    print("【Step 1】绘制每个实验的训练过程曲线...")
    plot_training_process(data)
    
    # 绘制损失函数对比
    print("\n【Step 2】绘制损失函数对比图...")
    plot_loss_comparison(data)
    
    # 绘制指标对比
    print("\n【Step 3】绘制指标对比图...")
    plot_metrics_comparison(data)
    
    # 绘制最终指标柱状图
    print("\n【Step 4】绘制最终指标柱状图...")
    plot_final_metrics_bar(data)
    
    # 绘制热力图
    print("\n【Step 5】绘制指标热力图...")
    plot_metric_heatmap(data)
    
    # 生成报告
    print("\n" + "="*80)
    print("生成总结报告...")
    print("="*80 + "\n")
    report = generate_summary_report(data)
    print(report)
    
    # 保存报告到文件
    with open('results/experiment_analysis_report.txt', 'w', encoding='utf-8') as f:
        f.write(report)
    print("✓ 已保存: results/experiment_analysis_report.txt\n")
    
    print("="*80)
    print("所有分析完成！")
    print("="*80)


if __name__ == "__main__":
    main()