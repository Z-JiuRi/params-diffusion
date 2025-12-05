# sample.py
"""
采样脚本
使用训练好的模型生成参数
"""

import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from models import build_model
from utils import set_seed, get_device


def parse_args():
    parser = argparse.ArgumentParser(description="Sample from conditional diffusion model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./samples",
        help="Output directory for samples"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=10,
        help="Number of samples to generate"
    )
    parser.add_argument(
        "--external_cond",
        type=str,
        default=None,
        help="Path to external condition file"
    )
    parser.add_argument(
        "--use_ddim",
        action="store_true",
        help="Use DDIM sampling"
    )
    parser.add_argument(
        "--ddim_steps",
        type=int,
        default=50,
        help="Number of DDIM steps"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载检查点
    print(f"Loading checkpoint from {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    
    config = OmegaConf.create(checkpoint['config'])
    dataset_mean = checkpoint.get('dataset_mean', 0.0)
    dataset_std = checkpoint.get('dataset_std', 1.0)
    
    # 获取设备
    device = get_device(config)
    print(f"Using device: {device}")
    
    # 创建模型
    print("Building model...")
    model = build_model(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # 加载外部条件
    if args.external_cond:
        external_cond = torch.load(args.external_cond)
    else:
        # 使用随机条件
        external_cond = torch.randn(512)
    
    external_cond = external_cond.to(device)
    
    print(f"Generating {args.num_samples} samples...")
    
    # 生成linear1和linear2的所有行
    for sample_idx in tqdm(range(args.num_samples)):
        linear1_rows = []
        linear2_rows = []
        
        # 扩展外部条件
        batch_cond = external_cond.unsqueeze(0).expand(64, -1)  # [64, 512]
        
        # 生成linear1的所有行 (layer_id=0)
        layer_ids = torch.zeros(64, dtype=torch.long, device=device)
        row_ids = torch.arange(64, dtype=torch.long, device=device)
        
        with torch.no_grad():
            linear1_samples = model.sample(
                layer_ids=layer_ids,
                row_ids=row_ids,
                external_cond=batch_cond,
                use_ddim=args.use_ddim,
                ddim_steps=args.ddim_steps
            )
        
        # 反归一化
        linear1_samples = linear1_samples * dataset_std + dataset_mean
        linear1 = linear1_samples.squeeze(1)  # [64, 64]
        
        # 生成linear2的所有行 (layer_id=1)
        layer_ids = torch.ones(64, dtype=torch.long, device=device)
        
        with torch.no_grad():
            linear2_samples = model.sample(
                layer_ids=layer_ids,
                row_ids=row_ids,
                external_cond=batch_cond,
                use_ddim=args.use_ddim,
                ddim_steps=args.ddim_steps
            )
        
        # 反归一化
        linear2_samples = linear2_samples * dataset_std + dataset_mean
        linear2 = linear2_samples.squeeze(1)  # [64, 64]
        
        # 保存
        sample_dir = output_dir / f"sample_{sample_idx:04d}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        
        torch.save(linear1.cpu(), sample_dir / "linear1.pth")
        torch.save(linear2.cpu(), sample_dir / "linear2.pth")
        
        print(f"Sample {sample_idx} saved to {sample_dir}")
    
    print(f"All samples saved to {output_dir}")


def sample_single_row(
    model,
    layer_id: int,
    row_idx: int,
    external_cond: torch.Tensor,
    device: torch.device,
    use_ddim: bool = False,
    ddim_steps: int = 50
) -> torch.Tensor:
    """
    采样单行
    """
    layer_ids = torch.tensor([layer_id], dtype=torch.long, device=device)
    row_ids = torch.tensor([row_idx], dtype=torch.long, device=device)
    cond = external_cond.unsqueeze(0) if external_cond.dim() == 1 else external_cond
    cond = cond.to(device)
    
    with torch.no_grad():
        sample = model.sample(
            layer_ids=layer_ids,
            row_ids=row_ids,
            external_cond=cond,
            use_ddim=use_ddim,
            ddim_steps=ddim_steps
        )
    
    return sample.squeeze()


def sample_full_tensor(
    model,
    layer_id: int,
    external_cond: torch.Tensor,
    device: torch.device,
    use_ddim: bool = False,
    ddim_steps: int = 50,
    batch_size: int = 64
) -> torch.Tensor:
    """
    采样完整的64x64 tensor
    """
    rows = []
    
    for start_idx in range(0, 64, batch_size):
        end_idx = min(start_idx + batch_size, 64)
        batch_rows = end_idx - start_idx
        
        layer_ids = torch.full((batch_rows,), layer_id, dtype=torch.long, device=device)
        row_ids = torch.arange(start_idx, end_idx, dtype=torch.long, device=device)
        cond = external_cond.unsqueeze(0).expand(batch_rows, -1).to(device)
        
        with torch.no_grad():
            batch_samples = model.sample(
                layer_ids=layer_ids,
                row_ids=row_ids,
                external_cond=cond,
                use_ddim=use_ddim,
                ddim_steps=ddim_steps
            )
        
        rows.append(batch_samples.squeeze(1))  # [batch_rows, 64]
    
    return torch.cat(rows, dim=0)  # [64, 64]


if __name__ == "__main__":
    main()
