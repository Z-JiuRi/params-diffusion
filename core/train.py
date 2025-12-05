# train.py
"""
训练脚本
"""

import os
import argparse
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from omegaconf import OmegaConf

from models import build_model
from data import get_dataloaders
from utils import (
    set_seed,
    load_cfg,
    save_cfg,
    count_parameters,
    get_device,
    EMA,
    CheckpointManager,
    AverageMeter,
    get_cosine_schedule_with_warmup,
    setup_logging,
    plot_heatmap,
    plot_histogram
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train conditional diffusion model")
    parser.add_argument(
        "--cfg", 
        type=str, 
        default="cfgs/cfg.yaml",
        help="Path to cfg file"
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--exp_dir",
        type=str,
        default=None,
        help="Override exp directory"
    )
    return parser.parse_args()


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    epoch: int,
    ema: EMA,
    cfg,
    logger,
    writer: SummaryWriter,
    global_step: int
) -> int:
    """训练一个epoch"""
    model.train()
    
    loss_meter = AverageMeter()
    # mse_meter = AverageMeter()
    cos_meter = AverageMeter()
    euclidean_meter = AverageMeter()
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(pbar):
        # 移动数据到设备
        data = batch['data'].to(device)  # [B, 1, 64]
        layer_ids = batch['layer_id'].to(device)  # [B]
        row_ids = batch['row_idx'].to(device)  # [B]
        external_cond = batch['external_cond'].to(device)  # [B, 512]
        
        # 前向传播
        optimizer.zero_grad()
                
        loss_dict = model(
            x_0=data,
            layer_ids=layer_ids,
            row_ids=row_ids,
            external_cond=external_cond,
            exp_dir=cfg.train.exp_dir,
            filename=f"epoch_{epoch}.png" if (batch_idx == len(dataloader) - 1) else None
        )
        
        loss = loss_dict['loss']
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        if cfg.train.gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 
                cfg.train.gradient_clip
            )
        
        optimizer.step()
        
        # if cfg.train.scheduler == 'plateau':
        #     scheduler.step(loss)
        # else:
        #     scheduler.step()
        
        # 更新EMA
        ema.update()
        
        # 记录损失
        loss_meter.update(loss.item(), data.size(0))
        # mse_meter.update(loss_dict['mse'].item(), data.size(0))
        cos_meter.update(loss_dict['cos'].item(), data.size(0))
        euclidean_meter.update(loss_dict['euclidean'].item(), data.size(0))
        
        # 更新进度条
        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4e}',
            # 'mse': f'{mse_meter.avg:.4e}',
            'cos': f'{cos_meter.avg:.4e}',
            'euclidean': f'{euclidean_meter.avg:.4e}',
            'lr': f'{scheduler.get_last_lr()[0]:.2e}',
        })
        
        # 记录到TensorBoard
        if global_step % cfg.train.log_interval == 0:
            writer.add_scalar('train/loss', loss.item(), global_step)
            # writer.add_scalar('train/mse', loss_dict['mse'].item(), global_step)
            writer.add_scalar('train/cos', loss_dict['cos'].item(), global_step)
            writer.add_scalar('train/euclidean', loss_dict['euclidean'].item(), global_step)
            writer.add_scalar('train/lr', scheduler.get_last_lr()[0], global_step)
        
        global_step += 1
    
    logger.info(f"Epoch {epoch} - Loss: {loss_meter.avg:.4e}")
    
    return global_step, loss.item()


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader,
    device: torch.device,
    epoch: int,
    logger,
    writer: SummaryWriter
):
    """验证"""
    model.eval()
    
    loss_meter = AverageMeter()
    cos_meter = AverageMeter()
    euclidean_meter = AverageMeter()
    
    for batch in tqdm(dataloader, desc="Validation"):
        data = batch['data'].to(device)
        layer_ids = batch['layer_id'].to(device)
        row_ids = batch['row_idx'].to(device)
        external_cond = batch['external_cond'].to(device)
        
        loss_dict = model(
            x_0=data,
            layer_ids=layer_ids,
            row_ids=row_ids,
            external_cond=external_cond
        )
        
        loss_meter.update(loss_dict['loss'].item(), data.size(0))
        cos_meter.update(loss_dict['cos'].item(), data.size(0))
        euclidean_meter.update(loss_dict['euclidean'].item(), data.size(0))
        
    logger.info(f"Validation Epoch {epoch} - Loss: {loss_meter.avg:.4e}")
    writer.add_scalar('val/loss', loss_meter.avg, epoch)
    writer.add_scalar('val/cos', cos_meter.avg, epoch)
    writer.add_scalar('val/euclidean', euclidean_meter.avg, epoch)
    
    return loss_meter.avg


def main():
    args = parse_args()
    
    # 加载配置
    cfg = load_cfg(args.cfg)
    
    # 覆盖配置
    if args.exp_dir:
        cfg.train.exp_dir = args.exp_dir
    
    # 创建输出目录
    exp_dir = Path(cfg.train.exp_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    checkpoint_dir = exp_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    log_dir = exp_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    results_dir = exp_dir / "results"
    heatmap_dir = results_dir / 'heatmap'
    histogram_dir = results_dir / 'histogram'
    results_dir.mkdir(parents=True, exist_ok=True)
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    histogram_dir.mkdir(parents=True, exist_ok=True)
    
    
    # 设置日志
    logger = setup_logging(log_dir, "train")
    
    # 保存配置
    save_cfg(cfg, log_dir / "cfg.yaml")
    
    # 设置随机种子
    set_seed(cfg.data.seed)
    
    # 获取设备
    device = get_device(cfg)
    logger.info(f"Using device: {device}: {cfg.train.gpu}")
    
    # 创建数据加载器 (按照 cfg.train.val_ratio 划分为 train / val)
    logger.info("Creating dataloaders...")
    # 返回 (train_loader, val_loader)
    train_loader, val_loader = get_dataloaders(cfg)
    logger.info(f"Training samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")
    
    # 创建模型
    logger.info("Building model...")
    model = build_model(cfg)
    model = model.to(device)
    
    num_params = count_parameters(model)
    logger.info(f"Model parameters: {num_params:,}")
    
    # 创建优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.train.learning_rate),
        weight_decay=float(cfg.train.weight_decay)
    )
    
    # 创建学习率调度器
    num_training_steps = len(train_loader) * cfg.train.num_epochs
    
    if cfg.train.scheduler == 'warmup_cosine':
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=0.1 * num_training_steps,
            num_training_steps=num_training_steps
        )
    elif cfg.train.scheduler == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=optimizer, 
            mode='min', 
            factor=0.5, 
            patience=50,
            min_lr=1e-8
        )
    logger.info(f"Using scheduler: {cfg.train.scheduler}")
    
    # 创建EMA
    ema = EMA(model, decay=float(cfg.train.ema_decay))
    
    # 创建检查点管理器
    checkpoint_manager = CheckpointManager(str(checkpoint_dir))
    
    # 创建TensorBoard writer
    writer = SummaryWriter(log_dir)
    
    # 恢复训练
    start_epoch = 0
    global_step = 0
    
    if args.resume:
        logger.info(f"Resuming from {args.resume}")
        checkpoint = checkpoint_manager.load(model, optimizer, ema, args.resume)
        start_epoch = checkpoint['epoch'] + 1
        global_step = checkpoint['step']
    
    # 训练循环
    logger.info("Starting training...")
    best_loss = float('inf')
    
    for epoch in range(start_epoch, cfg.train.num_epochs):
        # 训练
        global_step, loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            epoch=epoch+1,
            ema=ema,
            cfg=cfg,
            logger=logger,
            writer=writer,
            global_step=global_step
        )
        # 在每个 epoch 后进行验证，并基于验证损失调整学习率/保存检查点
        val_loss = validate(
            model=model,
            dataloader=val_loader,
            device=device,
            epoch=epoch+1,
            logger=logger,
            writer=writer
        )

        if cfg.train.scheduler == 'plateau':
            scheduler.step(val_loss)
        else:
            scheduler.step()
        # 保存检查点
        # 保存检查点：当到达保存间隔或验证损失有改进时保存（保存时使用 EMA 权重）
        should_save = (epoch + 1) % cfg.train.save_interval == 0
        improved = val_loss < best_loss

        if improved:
            best_loss = val_loss

        if should_save or improved:
            ema.apply_shadow()

            checkpoint_path = checkpoint_manager.save(
                model=model,
                optimizer=optimizer,
                epoch=epoch+1,
                step=global_step,
                loss=float(val_loss),
                cfg=cfg,
                ema=ema
            )

            ema.restore()

            if improved:
                logger.info(f"New best model (val_loss={val_loss:.4e}) saved to {checkpoint_path}")
            else:
                logger.info(f"Checkpoint saved at epoch {epoch+1} -> {checkpoint_path}")
    
    # 保存最终模型
    ema.apply_shadow()
    final_path = checkpoint_dir / "final_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'cfg': OmegaConf.to_container(cfg)
    }, final_path)
    ema.restore()
    
    logger.info(f"Training completed! Final model saved to {final_path}")
    writer.close()


if __name__ == "__main__":
    main()
