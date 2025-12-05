# data/dataset.py
"""
数据集类
加载和处理参数tensor数据
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader


class ParamsDataset(Dataset):
    """
    参数数据集
    加载64x64的tensor数据，每行作为一个样本
    """
    
    def __init__(
        self,
        linear1_dir: str,
        linear2_dir: str,
        external_cond_dir: Optional[str] = None,
        tensor_size: int = 64,
        transform=None
    ):
        """
        Args:
            linear1_dir: linear1参数目录
            linear2_dir: linear2参数目录
            external_cond_dir: 外部条件目录 (可选)
            tensor_size: tensor大小 (64x64)
            transform: 数据变换
        """
        self.linear1_dir = Path(linear1_dir)
        self.linear2_dir = Path(linear2_dir)
        self.external_cond_dir = Path(external_cond_dir) if external_cond_dir else None
        self.tensor_size = tensor_size
        self.transform = transform
        
        # 收集所有样本
        self.samples = self._collect_samples()
        
    def _collect_samples(self) -> List[Dict]:
        """收集所有样本信息"""
        samples = []
        
        # 获取所有文件ID
        linear1_files = list(self.linear1_dir.glob("*.pth"))
        
        for linear1_file in linear1_files:
            # 提取文件ID (如 "01105")
            data_id = linear1_file.stem
            
            # 对应的linear2文件
            linear2_file = self.linear2_dir / f"{data_id}.pth"
            
            if not linear2_file.exists():
                continue
            
            # 外部条件文件 (如果有)
            cond_file = self.external_cond_dir / f"{data_id}.pth"
            
            # 为每个文件的每一行创建样本
            # linear1 对应 layer_id=0, linear2 对应 layer_id=1
            for row_idx in range(self.tensor_size):
                # linear1 的行
                samples.append({
                    'data_id': data_id,
                    'file_path': str(linear1_file),
                    'layer_id': 0,
                    'row_idx': row_idx,
                    'cond_file': str(cond_file) if cond_file and cond_file.exists() else None
                })
                
                # linear2 的行
                samples.append({
                    'data_id': data_id,
                    'file_path': str(linear2_file),
                    'layer_id': 1,
                    'row_idx': row_idx,
                    'cond_file': str(cond_file) if cond_file and cond_file.exists() else None
                })
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        # 加载tensor
        tensor = torch.load(sample['file_path'])
        
        # 提取对应的行
        row_data = tensor[sample['row_idx']]  # shape: [64]
        
        # 添加通道维度
        row_data = row_data.unsqueeze(0)  # shape: [1, 64]
        
        # 应用变换
        if self.transform:
            row_data = self.transform(row_data)
        
        # 加载外部条件
        external_cond = torch.load(sample['cond_file'])
        
        return {
            'data': row_data.float(),
            'layer_id': torch.tensor(sample['layer_id'], dtype=torch.long),
            'row_idx': torch.tensor(sample['row_idx'], dtype=torch.long),
            'external_cond': external_cond.float(),
            'data_id': sample['data_id']
        }


def get_dataloaders(cfg):
    """返回 (train_loader, val_loader)，按 cfg.train.val_ratio 划分数据集（可复现）。

    划分使用 torch.Generator 并以 cfg.seed 进行种子设置，保证可重复性。
    """
    dataset = ParamsDataset(
        linear1_dir=cfg.data.linear1_dir,
        linear2_dir=cfg.data.linear2_dir,
        external_cond_dir=cfg.data.external_cond_dir,
        tensor_size=cfg.data.tensor_size
    )

    total = len(dataset)
    val_ratio = float(cfg.train.val_ratio)
    val_len = int(total * val_ratio)
    train_len = total - val_len

    # 保证划分可复现
    generator = torch.Generator()
    seed = cfg.data.seed
    generator.manual_seed(seed)

    train_subset, val_subset = torch.utils.data.random_split(
        dataset, [train_len, val_len], generator=generator
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn
    )

    return train_loader, val_loader


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """自定义collate函数"""
    return {
        'data': torch.stack([b['data'] for b in batch]),
        'layer_id': torch.stack([b['layer_id'] for b in batch]),
        'row_idx': torch.stack([b['row_idx'] for b in batch]),
        'external_cond': torch.stack([b['external_cond'] for b in batch]),
        'data_id': [b['data_id'] for b in batch]
    }
