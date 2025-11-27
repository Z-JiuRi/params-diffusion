import random
"""
工具函数
功能：
1. 数据可视化
2. 模型分析工具
3. 评估指标计算
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
import os
import yaml
from pathlib import Path
from omegaconf import OmegaConf
import random

import logging
logger = logging.getLogger(__name__)

def load_cfg(cfg_path:str):
    with open(cfg_path, "r") as f:
        raw_cfg = yaml.load(f, Loader=yaml.FullLoader)  # 或 FullLoader / unsafe_load
    logger.info(f'Loaded Config from {cfg_path}.')
    return OmegaConf.create(raw_cfg)


def save_cfg(cfg, cfg_path):
    """保存配置文件 - 使用 OmegaConf 原生方法"""
    OmegaConf.save(config=cfg, f=cfg_path)
    logger.info(f"配置文件已保存至 {cfg_path}")


def setup_seed(seed: int = 42):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def setup_logger(log_dir=None, level: int = logging.INFO, log_filename="train.log"):
    """更灵活的日志设置函数"""
    
    logger = logging.getLogger()
    # 清除现有处理器
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    logger.setLevel(level)
    
    # 格式化器
    formatter = logging.Formatter(
        '[%(asctime)s|%(name)s]- %(message)s',
        datefmt='%m-%d %H:%M:%S'
    )
    
    # 控制台处理器
    ch = logging.StreamHandler()
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    
    # 文件处理器（可选）
    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        
        fh = logging.FileHandler(log_dir / log_filename)
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)


def visualize_samples(
    samples: torch.Tensor,
    title: str = "Generated Samples",
    save_path: Optional[str] = None,
    num_samples: int = 5
):
    """
    可视化生成的样本
    
    Args:
        samples: 样本张量，shape [N, D]
        title: 图表标题
        save_path: 保存路径
        num_samples: 显示的样本数量
    """
    samples = samples.cpu().numpy()
    num_samples = min(num_samples, samples.shape[0])
    
    fig, axes = plt.subplots(num_samples, 1, figsize=(15, 2 * num_samples))
    
    if num_samples == 1:
        axes = [axes]
    
    for i in range(num_samples):
        axes[i].plot(samples[i])
        axes[i].set_title(f"Sample {i + 1}")
        axes[i].set_xlabel("Dimension")
        axes[i].set_ylabel("Value")
        axes[i].grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_tensor(
    tensor: torch.Tensor,
    title: str = "Generated Tensor",
    save_path: Optional[str] = None
):
    """
    可视化R×2048矩阵
    
    Args:
        tensor: 矩阵张量，shape [R, 2048]
        title: 图表标题
        save_path: 保存路径
    """
    tensor = tensor.cpu().numpy()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # 热力图
    im = ax1.imshow(tensor, aspect='auto', cmap='viridis')
    ax1.set_title("Tensor Heatmap")
    ax1.set_xlabel("Column Index")
    rows = tensor.shape[0]
    ax1.set_ylabel(f"Row Index (0-{rows-1})")
    plt.colorbar(im, ax=ax1)
    
    # 统计信息
    ax2.hist(tensor.flatten(), bins=100, alpha=0.7, edgecolor='black')
    ax2.set_title("Value Distribution")
    ax2.set_xlabel("Value")
    ax2.set_ylabel("Frequency")
    ax2.grid(True, alpha=0.3)
    
    # 添加统计信息
    stats_text = f"Mean: {tensor.mean():.4f}\n"
    stats_text += f"Std: {tensor.std():.4f}\n"
    stats_text += f"Min: {tensor.min():.4f}\n"
    stats_text += f"Max: {tensor.max():.4f}"
    ax2.text(0.02, 0.98, stats_text, transform=ax2.transAxes,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    else:
        plt.show()
    
    plt.close()


def compare_distributions(
    real_data: torch.Tensor,
    generated_data: torch.Tensor,
    title: str = "Distribution Comparison",
    save_path: Optional[str] = None
):
    """
    比较真实数据和生成数据的分布
    
    Args:
        real_data: 真实数据，shape [N, D]
        generated_data: 生成数据，shape [M, D]
        title: 图表标题
        save_path: 保存路径
    """
    real_data = real_data.cpu().numpy().flatten()
    generated_data = generated_data.cpu().numpy().flatten()
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 直方图比较
    axes[0, 0].hist(real_data, bins=100, alpha=0.5, label='Real', density=True)
    axes[0, 0].hist(generated_data, bins=100, alpha=0.5, label='Generated', density=True)
    axes[0, 0].set_title("Value Distribution")
    axes[0, 0].set_xlabel("Value")
    axes[0, 0].set_ylabel("Density")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Q-Q图
    from scipy import stats
    stats.probplot(real_data, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title("Q-Q Plot (Real Data)")
    
    stats.probplot(generated_data, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title("Q-Q Plot (Generated Data)")
    
    # 统计信息对比
    stats_info = [
        ['Metric', 'Real', 'Generated'],
        ['Mean', f'{real_data.mean():.4f}', f'{generated_data.mean():.4f}'],
        ['Std', f'{real_data.std():.4f}', f'{generated_data.std():.4f}'],
        ['Min', f'{real_data.min():.4f}', f'{generated_data.min():.4f}'],
        ['Max', f'{real_data.max():.4f}', f'{generated_data.max():.4f}'],
        ['Median', f'{np.median(real_data):.4f}', f'{np.median(generated_data):.4f}']
    ]
    
    axes[1, 1].axis('off')
    table = axes[1, 1].table(cellText=stats_info, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    axes[1, 1].set_title("Statistics Comparison")
    
    plt.suptitle(title)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison to {save_path}")
    else:
        plt.show()
    
    plt.close()


def compute_metrics(
    real_data: torch.Tensor,
    generated_data: torch.Tensor
) -> Dict[str, float]:
    """
    计算评估指标
    
    Args:
        real_data: 真实数据，shape [N, D]
        generated_data: 生成数据，shape [M, D]
    
    Returns:
        指标字典
    """
    real_data = real_data.cpu().numpy()
    generated_data = generated_data.cpu().numpy()
    
    metrics = {}
    
    # 均值和方差的差异
    metrics['mean_diff'] = np.abs(real_data.mean() - generated_data.mean())
    metrics['std_diff'] = np.abs(real_data.std() - generated_data.std())
    
    # 最大最小值的差异
    metrics['min_diff'] = np.abs(real_data.min() - generated_data.min())
    metrics['max_diff'] = np.abs(real_data.max() - generated_data.max())
    
    # Wasserstein距离（1D近似）
    from scipy.stats import wasserstein_distance
    metrics['wasserstein_distance'] = wasserstein_distance(
        real_data.flatten(), generated_data.flatten()
    )
    
    # KL散度（近似）
    from scipy.stats import entropy
    real_hist, bins = np.histogram(real_data.flatten(), bins=100, density=True)
    gen_hist, _ = np.histogram(generated_data.flatten(), bins=bins, density=True)
    
    # 避免零值
    real_hist = real_hist + 1e-10
    gen_hist = gen_hist + 1e-10
    
    metrics['kl_divergence'] = entropy(real_hist, gen_hist)
    
    return metrics


def analyze_model(model: torch.nn.Module) -> Dict[str, any]:
    """
    分析模型结构
    
    Args:
        model: PyTorch模型
    
    Returns:
        分析结果字典
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    analysis = {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params,
        'model_size_mb': total_params * 4 / (1024 ** 2),  # 假设float32
    }
    
    # 按层统计
    layer_info = []
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:  # 叶子节点
            num_params = sum(p.numel() for p in module.parameters())
            if num_params > 0:
                layer_info.append({
                    'name': name,
                    'type': type(module).__name__,
                    'parameters': num_params
                })
    
    analysis['layer_info'] = layer_info
    
    return analysis


def print_model_analysis(analysis: Dict[str, any]):
    """打印模型分析结果"""
    print("=" * 60)
    print("Model Analysis")
    print("=" * 60)
    print(f"Total Parameters: {analysis['total_parameters']:,}")
    print(f"Trainable Parameters: {analysis['trainable_parameters']:,}")
    print(f"Non-trainable Parameters: {analysis['non_trainable_parameters']:,}")
    print(f"Model Size: {analysis['model_size_mb']:.2f} MB")
    print("=" * 60)
    
    if 'layer_info' in analysis:
        print("\nTop 10 Layers by Parameter Count:")
        print("-" * 60)
        sorted_layers = sorted(
            analysis['layer_info'],
            key=lambda x: x['parameters'],
            reverse=True
        )[:10]
        
        for i, layer in enumerate(sorted_layers, 1):
            print(f"{i}. {layer['name']}")
            print(f"   Type: {layer['type']}, Params: {layer['parameters']:,}")
        print("=" * 60)


def save_generation_report(
    matrices: Dict[str, torch.Tensor],
    output_path: str,
    condition_info: Optional[Dict] = None
):
    """
    保存生成报告
    
    Args:
        matrices: 生成的矩阵字典 {'params': tensor}
        output_path: 输出路径
        condition_info: 条件信息
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("Generation Report\n")
        f.write("=" * 80 + "\n\n")
        
        if condition_info:
            f.write("Condition Information:\n")
            for key, value in condition_info.items():
                f.write(f"  {key}: {value}\n")
            f.write("\n")
        
        for name, tensor in matrices.items():
            tensor_np = tensor.cpu().numpy()
            f.write(f"\n{name.upper()} Tensor Statistics:\n")
            f.write("-" * 80 + "\n")
            f.write(f"  Shape: {tensor_np.shape}\n")
            f.write(f"  Mean: {tensor_np.mean():.6f}\n")
            f.write(f"  Std: {tensor_np.std():.6f}\n")
            f.write(f"  Min: {tensor_np.min():.6f}\n")
            f.write(f"  Max: {tensor_np.max():.6f}\n")
            f.write(f"  Median: {np.median(tensor_np):.6f}\n")
            f.write(f"  25th percentile: {np.percentile(tensor_np, 25):.6f}\n")
            f.write(f"  75th percentile: {np.percentile(tensor_np, 75):.6f}\n")
        
        f.write("\n" + "=" * 80 + "\n")
    
    print(f"Saved generation report to {output_path}")
