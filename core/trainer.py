"""
训练流程和主程序
功能：
1. 训练条件扩散模型
2. 实现训练循环和验证
3. 模型保存和日志记录
4. 支持断点续训
"""

import torch
import torch.nn as nn
from torch.utils.tensorboard.writer import SummaryWriter
import os
import logging
from pathlib import Path
from tqdm import tqdm
from typing import Dict, Optional

from models.unet import UNet1D
from models.transformer import DiffusionTransformer
from models.diffusion import DiffusionModel
logger = logging.getLogger(__name__)

class Trainer:
    """训练器"""
    def __init__(
        self,
        cfg: Dict,
        model: nn.Module,
        train_loader,
        val_loader,
        exp_dir: str,
        device: torch.device
    ):
        """
        Args:
            cfg: 配置字典
            model: 扩散模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            exp_dir: 实验目录
            device: 设备
        """
        self.cfg = cfg
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.exp_dir = exp_dir        
        self.device = device
        
        # 优化器
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(cfg.train.learning_rate),
            weight_decay=float(cfg.train.weight_decay)
        )
        
        # 学习率调度器
        self.scheduler = self._create_scheduler()
        
        self.writer = SummaryWriter(log_dir=f'{exp_dir}/logs/')
        
        # 训练状态
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
    
    def _create_scheduler(self):
        """创建学习率调度器"""
        scheduler_type = self.cfg.train.lr_scheduler
        
        if scheduler_type == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.cfg.train.num_epochs
            )
        elif scheduler_type == "step":
            return torch.optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=100,
                gamma=0.5
            )
        elif scheduler_type == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=0.5,
                patience=10,
            )
        else:
            return None
    
    def train_epoch(self, epoch: int):
        """训练一个epoch"""
        self.model.train()
        epoch_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # 移动到设备
            x_start = batch['data'].to(self.device)
            row_ids = batch['row_id'].to(self.device)
            condition = batch['condition'].to(self.device)
            
            # 前向传播, is_plot仅在最后一个batch时为True
            loss = self.model.compute_loss(
                x_start, 
                row_ids, 
                condition, 
                tag=f'train_{epoch}' if batch_idx == len(self.train_loader) - 1 else None
            )
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            if self.cfg.train.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip)
            
            self.optimizer.step()
            
            # 更新状态
            epoch_loss += loss.item()
            self.global_step += 1
              
            # 记录日志
            self.writer.add_scalar('train/loss', loss.item(), self.global_step)
            self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], self.global_step)
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        avg_loss = epoch_loss / len(self.train_loader)
        
        # 更新学习率
        if self.cfg.train.lr_scheduler == "plateau":
            self.scheduler.step(avg_loss)
        else:
            self.scheduler.step()
        
        logger.info(f"Epoch {epoch} - Train Loss: {avg_loss:.4f} - Lr: {self.optimizer.param_groups[0]['lr']:.6f}")
        
        return avg_loss
    
    @torch.no_grad()
    def validate(self, epoch: int):
        """验证"""
        self.model.eval()
        val_loss = 0.0
        for batch_idx, batch in enumerate(tqdm(self.val_loader, desc=f"Validation")):
            x_start = batch['data'].to(self.device)
            row_ids = batch['row_id'].to(self.device)
            condition = batch['condition'].to(self.device)
            
            loss = self.model.compute_loss(
                x_start,
                row_ids,
                condition,
                tag=f'val_{epoch}' if batch_idx == len(self.val_loader) - 1 else None
            )
            val_loss += loss.item()
            
            # 记录指标
            self.writer.add_scalar('val/loss', loss.item(), self.global_step)        

        avg_val_loss = val_loss / len(self.val_loader)
        logger.info(f"Epoch {epoch} - Val Loss: {avg_val_loss:.4f}")
        
        return avg_val_loss
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'cfg': self.cfg
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # 保存最新检查点
        latest_path = os.path.join(self.exp_dir, 'checkpoints', 'latest.pth')
        torch.save(checkpoint, latest_path)
        
        # 保存最佳模型
        if is_best:
            best_path = os.path.join(self.exp_dir, 'checkpoints', 'best.pth')
            torch.save(checkpoint, best_path)
            logger.info(f"Saved best model at epoch {epoch}")
        
        # 定期保存
        if epoch % 50 == 0:
            epoch_path = os.path.join(self.exp_dir, 'checkpoints', f'epoch_{epoch}.pth')
            torch.save(checkpoint, epoch_path)
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        if not os.path.exists(checkpoint_path):
            logger.warning(f"Checkpoint not found: {checkpoint_path}")
            return
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint['best_val_loss']
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self, num_epochs: Optional[int] = None):
        """完整训练流程"""
        if num_epochs is None:
            num_epochs = self.cfg.train.num_epochs
        
        logger.info(f"Starting training for {num_epochs} epochs")
        
        for epoch in range(self.current_epoch + 1, num_epochs + 1):
            self.current_epoch = epoch
            
            # 训练
            train_loss = self.train_epoch(epoch)
            
            # 验证
            val_loss = self.validate(epoch)
            
            # # 学习率调度
            # if self.scheduler is not None:
            #     self.scheduler.step()
            
            # 保存检查点
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            self.save_checkpoint(epoch, is_best)
        
        logger.info(f"Training completed!")
        self.writer.close()


def create_model(cfg: Dict) -> DiffusionModel:
    """创建扩散模型"""
    if getattr(cfg, 'transformer', None) is not None:
        # 创建Transformer
        model = DiffusionTransformer(
            data_dim=cfg.data.data_dim,
            hidden_dim=cfg.transformer.hidden_dim,
            num_layers=cfg.transformer.num_layers,
            num_heads=cfg.transformer.num_heads,
            mlp_ratio=cfg.transformer.mlp_ratio,
            time_emb_dim=cfg.transformer.time_emb_dim,
            num_rows=cfg.data.num_rows,
            row_emb_dim=cfg.transformer.row_emb_dim,
            condition_dim=cfg.data.condition_dim,
            fusion_type=cfg.diffusion.fusion_type,
            dropout=cfg.transformer.dropout,
            patch_size=cfg.transformer.patch_size,
            use_adaln=cfg.transformer.use_adaln
        )
    elif getattr(cfg, 'unet', None) is not None:
        model = UNet1D(
        data_dim=       cfg.data.data_dim,
        hidden_dims=    cfg.unet.hidden_dims,
        time_emb_dim=   cfg.unet.time_emb_dim,
        num_rows=       cfg.data.num_rows,
        row_emb_dim=    cfg.unet.row_emb_dim,
        condition_dim=  cfg.data.condition_dim,
        fusion_type=    cfg.diffusion.fusion_type,
        num_res_blocks= cfg.unet.num_res_blocks,
        dropout=        cfg.unet.dropout
    )
    
    # 创建扩散模型
    diffusion_model = DiffusionModel(
        model=          model,
        num_timesteps=  cfg.diffusion.num_timesteps,
        beta_start=     cfg.diffusion.beta_start,
        beta_end=       cfg.diffusion.beta_end,
        beta_schedule=  cfg.diffusion.beta_schedule,
        prediction_type=cfg.diffusion.prediction_type,
        result_dir=     f'{cfg.train.exp_name}/results',
        loss_type=      cfg.diffusion.loss_type
    )
    
    return diffusion_model
