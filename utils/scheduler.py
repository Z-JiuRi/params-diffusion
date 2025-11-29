import math
from torch.optim.lr_scheduler import _LRScheduler
import torch

class WarmUpCosine(_LRScheduler):
    def __init__(self, optimizer, total_steps, warmup_steps_ratio=0.1, min_lr=0, warmup_start_lr=0, last_epoch=-1):
        """
        Warmup + Cosine Decay 学习率调度器

        Args:
            optimizer: torch.optim 优化器
            total_steps: 总步数 (通常是 epochs * len(train_loader))
            warmup_steps_ratio: warmup 的步数比例
            min_lr: 余弦退火结束时的最小 lr (默认 0)
            warmup_start_lr: warmup 的起始 lr (默认 0)
            last_epoch: PyTorch 用于恢复训练的标志
        """
        self.total_steps = total_steps
        self.warmup_steps = int(total_steps * warmup_steps_ratio)
        self.min_lr = min_lr
        self.warmup_start_lr = warmup_start_lr
        super(WarmUpCosine, self).__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # -------- Warmup 阶段：从 warmup_start_lr → base_lr --------
            if self.warmup_steps == 0:  # 防止除零
                return [self.warmup_start_lr for _ in self.base_lrs]
            
            progress = self.last_epoch / self.warmup_steps
            return [
                self.warmup_start_lr + (base_lr - self.warmup_start_lr) * progress
                for base_lr in self.base_lrs
            ]
        else:
            # -------- Cosine Decay 阶段：从 base_lr → min_lr --------
            # 计算余弦衰减的进度 (0到1之间)
            effective_step = self.last_epoch - self.warmup_steps
            effective_max = self.total_steps - self.warmup_steps
            
            # 边界检查：如果超过total_steps，保持最小学习率
            if effective_step >= effective_max:
                return [self.min_lr for _ in self.base_lrs]
            
            # 计算余弦衰减因子
            progress = effective_step / effective_max
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            
            return [
                self.min_lr + (base_lr - self.min_lr) * cosine_decay
                for base_lr in self.base_lrs
            ]

def load_scheduler(optimizer, cfg):
    if cfg.optimizer.lr_scheduler == 'warmup_cosine':
        return WarmUpCosine(optimizer=optimizer,
                            total_steps=cfg.train.epochs * 1024 * 9 / cfg.train.batch_size, # bs=1024 => 9
                            warmup_steps_ratio=cfg.optimizer.warmup_ratio,
                            min_lr=float(cfg.optimizer.min_lr),
                            warmup_start_lr=float(cfg.optimizer.warmup_start_lr))
    elif cfg.optimizer.lr_scheduler == 'plateau':
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer, 
                                                          mode='min', 
                                                          factor=0.5, 
                                                          patience=10,
                                                          min_lr=float(cfg.optimizer.min_lr))
    else:
        raise ValueError(f"Unknown lr_scheduler: {cfg.optimizer.lr_scheduler}")