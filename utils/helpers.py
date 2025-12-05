# utils/helpers.py
"""
辅助工具函数
"""

import os
import random
from pathlib import Path
from typing import Dict, Optional, Any

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf, DictConfig

import logging
logger = logging.getLogger(__name__)

def setup_logging(log_dir: str, name: str = "train"):
    """设置日志"""
    import logging
    
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format=('[%(asctime)s|%(name)s]- %(message)s'),
        datefmt='%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler(log_dir / f"{name}.log"),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(name)


def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_cfg(cfg_path: str) -> DictConfig:
    """加载配置文件"""
    cfg = OmegaConf.load(cfg_path)
    return cfg


def save_cfg(cfg: DictConfig, save_path: str):
    """保存配置文件"""
    OmegaConf.save(cfg, save_path)


def merge_cfgs(base_cfg: DictConfig, override_cfg: DictConfig) -> DictConfig:
    """合并配置"""
    return OmegaConf.merge(base_cfg, override_cfg)


def count_parameters(model: nn.Module) -> int:
    """计算模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device(cfg: DictConfig) -> torch.device:
    """获取设备"""
    if cfg.data.device == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(cfg.train.gpu)
        return torch.device("cuda")
    return torch.device("cpu")


class EMA:
    """
    指数移动平均
    """
    
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        self.register()
    
    def register(self):
        """注册模型参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """更新EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        """应用EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        """恢复原始参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


class CheckpointManager:
    """
    检查点管理器
    """
    
    def __init__(
        self,
        checkpoint_dir: str,
        max_to_keep: int = 5
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.max_to_keep = max_to_keep
        self.checkpoints = []
    
    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        step: int,
        loss: float,
        cfg: DictConfig,
        ema: Optional[EMA] = None,
        extra: Optional[Dict] = None
    ):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'step': step,
            'loss': loss,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'cfg': OmegaConf.to_container(cfg)
        }
        
        if ema is not None:
            checkpoint['ema_shadow'] = ema.shadow
        
        if extra is not None:
            checkpoint.update(extra)
        
        # 保存文件
        filename = f"checkpoint_epoch{epoch:04d}_step{step:08d}.pt"
        filepath = self.checkpoint_dir / filename
        torch.save(checkpoint, filepath)
        
        self.checkpoints.append(filepath)
        
        # 删除旧的检查点
        while len(self.checkpoints) > self.max_to_keep:
            old_checkpoint = self.checkpoints.pop(0)
            if old_checkpoint.exists():
                old_checkpoint.unlink()
        
        # 保存最新检查点的链接
        latest_path = self.checkpoint_dir / "latest.pt"
        torch.save(checkpoint, latest_path)
        
        return filepath
    
    def load(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        ema: Optional[EMA] = None,
        checkpoint_path: Optional[str] = None
    ) -> Dict:
        """加载检查点"""
        if checkpoint_path is None:
            checkpoint_path = self.checkpoint_dir / "latest.pt"
        
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if ema is not None and 'ema_shadow' in checkpoint:
            ema.shadow = checkpoint['ema_shadow']
        
        return checkpoint


class AverageMeter:
    """
    计算和存储平均值
    """
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def get_cosine_schedule_with_warmup(
    optimizer: torch.optim.Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    num_cycles: float = 0.5,
    min_lr: float = 0.0
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    带预热的余弦学习率调度器
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(min_lr, 0.5 * (1.0 + np.cos(np.pi * float(num_cycles) * 2.0 * progress)))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)



