import torch
import torch.nn as nn
from torch.utils.tensorboard.writer import SummaryWriter
import yaml
import os
from pathlib import Path
import argparse

from core.inferencer import Inferencer, load_condition
from core.trainer import Trainer, create_model
from data.data_loader import create_dataloaders
from utils.utils import setup_logger, load_cfg, setup_seed
from utils.visualize import setup_global_font

import logging
logger = logging.getLogger(__name__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Diffusion Model")
    parser.add_argument('--cfg', type=str, required=True, help='Path to the cfg file')
    parser.add_argument('--mode', type=str, default=None, help='Mode: train or inference')
    args = parser.parse_args()
#============================================================
    setup_logger()
    setup_global_font()
    setup_seed()
    
    cfg = load_cfg(args.cfg)
    logger.info(f"Loading cfg: {args.cfg}...")
    
    torch.cuda.set_device(cfg.train.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}...")
#============================================================
    if args.mode == 'train':
        train_loader, val_loader = create_dataloaders(cfg)
        
        logger.info("Creating model...")
        model = create_model(cfg)
        
        trainer = Trainer(cfg, model, train_loader, val_loader, f"exps/{cfg.train.exp_name}", device)
        
        logger.info("Starting training...")
        trainer.train()
        
        logger.info("Training completed!")
#============================================================
    elif args.mode == 'inference':
        inferencer = Inferencer(cfg)
        
        condition_paths = os.listdir(cfg.data.conditions)
        
        for condition_path in condition_paths:
            data_id = condition_path[:5]
            condition_path = os.path.join(cfg.data.conditions, condition_path)
        
            logger.info(f"Loading condition from {condition_path}")
            condition = load_condition(condition_path, device)
            
            # 单样本生成
            logger.info("Generating sample...")
            matrices = inferencer.generate_tensor(
                condition=condition,
                num_inference_steps=cfg.inference.sampling_steps,
                eta=cfg.inference.eta,
                seed=cfg.inference.seed
            )
            
            generated_params_path = Path(f"exps/{cfg.train.exp_name}/results/generated_params_{data_id}.pth")
            
            torch.save(matrices['params'].cpu(), generated_params_path)
            
            logger.info(f"Saved params to: {generated_params_path}")
        
        logger.info("Generation completed!")
