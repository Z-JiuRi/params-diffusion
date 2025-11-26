import torch
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import norm
import numpy as np
import pandas as pd
import matplotlib.font_manager as fm
import logging
logger = logging.getLogger(__name__)
import matplotlib
matplotlib.use('Agg')


def setup_global_font():
    """设置全局中文字体"""
    font_path = os.path.expanduser('~/zxd/.local/share/fonts/SourceHanSansSC-Regular-2.otf')
    
    # 检查字体文件是否存在
    if not os.path.exists(font_path):
        logger.error(f"❌ 字体文件不存在: {font_path}")
        # 尝试使用系统默认中文字体
        system_fonts = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
        for font_name in system_fonts:
            if font_name in [f.name for f in fm.fontManager.ttflist]:
                plt.rcParams['font.family'] = font_name
                logger.info(f"✅ 使用系统字体: {font_name}")
                break
        else:
            logger.warning("⚠️  未找到合适的中文字体，可能显示乱码")
    else:
        # 添加字体到matplotlib
        font_prop = fm.FontProperties(fname=font_path)
        plt.rcParams['font.family'] = font_prop.get_name()
        
        # 验证字体是否加载成功
        if font_prop.get_name() in [f.name for f in fm.fontManager.ttflist]:
            logger.info(f"✅ 字体加载成功: {font_prop.get_name()}")
        else:
            logger.warning("⚠️  字体加载可能失败，尝试注册字体")
            fm.fontManager.addfont(font_path)
            plt.rcParams['font.family'] = 'Source Han Sans SC'
    
    # 设置其他全局字体参数
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

def plot_diff(diff, epoch=None, filename=None):
    plt.figure(figsize=(8, 4), layout='constrained')
    # 使用seaborn的distplot，自动处理缩放
    sns.histplot(diff.detach().cpu().numpy().flatten(), bins=100, alpha=0.5, label='diff', kde=False, stat='density')
    # 用高斯分布拟合diff的分布
    mu, std = norm.fit(diff.detach().cpu().numpy().flatten())
    x = np.linspace(min(diff.detach().cpu().numpy().flatten()), max(diff.detach().cpu().numpy().flatten()), 1000)
    p = norm.pdf(x, mu, std)
    plt.plot(x, p, 'r-', linewidth=2, label=f'Diff gaussian fit: μ={mu:.6f}, σ={std:.6f}')
    if epoch is not None:
        plt.title(f'Reconstruction Difference Distribution - Epoch {epoch+1}')
    else:
        plt.title(f'Reconstruction Difference Distribution')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.savefig(filename)
    plt.close()

def plot_value_dist(pre, ori, epoch=None, filename=None):
    plt.figure(figsize=(8, 4))
    # 使用seaborn绘制原始数据和重建数据的分布
    sns.histplot(ori.detach().cpu().numpy().flatten(), bins=100, alpha=0.5, label='Original', stat='density', color='blue')
    sns.histplot(pre.detach().cpu().numpy().flatten(), bins=100, alpha=0.5, label='Reconstructed', stat='density', color='orange')

    # 拟合原始数据的高斯分布
    mu_orig, std_orig = norm.fit(ori.detach().cpu().numpy().flatten())
    xmin, xmax = plt.xlim()
    x = np.linspace(xmin, xmax, 1000)
    p_orig = norm.pdf(x, mu_orig, std_orig)
    plt.plot(x, p_orig, 'k', linewidth=2, label=f'Original Fit: μ={mu_orig:.2f}, σ={std_orig:.2f}')

    # 拟合重建数据的高斯分布
    mu_recon, std_recon = norm.fit(pre.detach().cpu().numpy().flatten())
    p_recon = norm.pdf(x, mu_recon, std_recon)
    plt.plot(x, p_recon, 'r', linewidth=2, label=f'Reconstructed Fit: μ={mu_recon:.2f}, σ={std_recon:.2f}')
    if epoch is not None:
        plt.title(f'Value Distribution - Epoch {epoch+1}')
    else:
        plt.title(f'Value Distribution')
    plt.legend(loc='upper right')
    plt.grid(True, alpha=0.3)
    plt.savefig(filename)
    plt.close()

def plot_asymmetric_violin(pre, ori, labels=None, colors=None, title=None, filename=None):
    """
    绘制两个一维tensor的不对称小提琴对比图
    
    参数:
    pre, ori: 要比较的两个一维PyTorch tensor
    labels: 两个数据集的标签列表 [label1, label2]
    colors: 两个数据集的颜色列表 [color1, color2]
    title: 图表标题
    """
    # 转换为numpy数组
    data1 = pre.detach().flatten().cpu().numpy() if torch.is_tensor(pre) else np.array(pre)
    data2 = ori.detach().flatten().cpu().numpy() if torch.is_tensor(ori) else np.array(ori)
    
    # 设置默认参数
    if labels is None:
        labels = ['Tensor 1', 'Tensor 2']
    if colors is None:
        colors = ['skyblue', 'salmon']
    
    # 创建DataFrame
    df = pd.DataFrame({
        'value': np.concatenate([data1, data2]),
        'distribution': [labels[0]] * len(data1) + [labels[1]] * len(data2),
    })
    
    # 创建图形
    plt.figure(figsize=(8, 4))
    
    # 绘制小提琴图 - 使用split=True创建不对称效果
    ax = sns.violinplot(
        data=df, 
        x='distribution', 
        y='value', 
        hue='distribution', 
        split=True, 
        palette=colors, 
        inner='box',
        bw_method='scott',
        cut=0,
        # density_norm='area',
        # common_norm=True,
        legend=False
    )
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('数值', fontsize=12)
    plt.xlabel('')
    plt.grid(True, alpha=0.3)
    
    # 添加统计信息
    stats_text = f'{labels[0]}: 均值={data1.mean():.2f}, 标准差={data1.std():.2f}\n'
    stats_text += f'{labels[1]}: 均值={data2.mean():.2f}, 标准差={data2.std():.2f}'
    plt.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
             verticalalignment='top', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.savefig(filename)
    plt.close()

def plot_heatmap(pre, ori, filename=None):
    fig, axs = plt.subplots(3, 1, figsize=(20, 10))  # 2行1列，适合上下排列

    im1 = axs[0].imshow(pre.detach().cpu(), aspect='auto', cmap='seismic')
    fig.colorbar(im1, ax=axs[0])  # 为上方子图添加颜色条
    axs[0].set_title('pre')  # 设置上方子图标题

    im2 = axs[1].imshow(ori.detach().cpu(), aspect='auto', cmap='seismic')
    fig.colorbar(im2, ax=axs[1])  # 为下方子图添加颜色条
    axs[1].set_title('ori')  # 设置下方子图标题

    im3 = axs[2].imshow(pre.detach().cpu()-ori.cpu(), aspect='auto', cmap='seismic')
    fig.colorbar(im3, ax=axs[2])  # 为下方子图添加颜色条
    axs[2].set_title('diff')  # 设置下方子图标题

    # 自动调整布局，防止重叠
    plt.tight_layout()

    plt.savefig(filename)
    plt.close()

def plot_box_violin(data, filename=None):
    data = data.detach().flatten().cpu().numpy() if torch.is_tensor(data) else np.array(data)
    fig, ax = plt.subplots(figsize=(6, 4))
    
    # 先绘制小提琴图（作为背景）
    violin_parts = ax.violinplot(data, positions=[1], widths=0.6, 
                                showmeans=False, showmedians=False, showextrema=False)
    
    # 自定义小提琴图样式
    for pc in violin_parts['bodies']:
        pc.set_facecolor('lightgreen')
        pc.set_alpha(0.5)
        pc.set_edgecolor('darkgreen')
        pc.set_linewidth(1)
    
    # 再绘制箱线图（叠加在上面）
    box = ax.boxplot(data, positions=[1], widths=0.3, patch_artist=True)
    
    # 自定义箱线图样式
    box['boxes'][0].set_facecolor('lightblue')
    box['boxes'][0].set_alpha(0.8)
    box['medians'][0].set_color('red')
    box['medians'][0].set_linewidth(2)
    
    # 隐藏x轴刻度（因为完全重叠）
    ax.set_xticks([])
    ax.set_title('Box and Violin', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.savefig(filename)
    plt.close()
