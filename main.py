import torch
import torch.nn as nn
from torch.utils.tensorboard.writer import SummaryWriter
import yaml
import time
import os
from pathlib import Path
import argparse

from core.inferencer import Inferencer, load_condition
from core.trainer import Trainer, create_model
from data.data_loader import create_dataloaders
from utils.utils import setup_logger, load_cfg, save_cfg, setup_seed
from utils.visualize import setup_global_fonts

import logging
logger = logging.getLogger(__name__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Diffusion Model")
    parser.add_argument('--cfg', type=str, required=True, help='Path to the cfg file')
    parser.add_argument('--mode', type=str, default=None, help='Mode: train or inference')
    parser.add_argument('--msg', type=str, default=None, help='Message to save')
    args = parser.parse_args()
#============================================================
    cfg = load_cfg(args.cfg)
    
    exp_name = f'{cfg.diffusion.fusion_type}_{time.strftime("%m%d%H%M", time.localtime())}'
    exp_dir = Path(f"exps/{cfg.diffusion.prediction_type}/{cfg.diffusion.loss_type}/{exp_name}")
    cfg.train.exp_name = str(exp_dir)

    exp_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = exp_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    results_dir = exp_dir / "results"
    (results_dir / "violin").mkdir(parents=True, exist_ok=True)
    (results_dir / "heatmap").mkdir(parents=True, exist_ok=True)
    (results_dir / "diff").mkdir(parents=True, exist_ok=True)
    (results_dir / "dist").mkdir(parents=True, exist_ok=True)
    checkpoints_dir = exp_dir / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    
    save_cfg(cfg, logs_dir / "config.yaml")
    if args.msg is not None:
        with open(logs_dir / "message.txt", "w") as f:
            f.write(args.msg)
    
    setup_logger(logs_dir)
    setup_global_fonts()
    # setup_seed()
    
    logger.info(f"Loading cfg: {args.cfg}")
    logger.info(f"Experiment dir: {exp_dir}")
    
    torch.cuda.set_device(cfg.train.gpu)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
#============================================================
    if args.mode == 'train':
        train_loader, val_loader = create_dataloaders(cfg)
        
        logger.info("Creating model")
        model = create_model(cfg)
        
        trainer = Trainer(cfg, model, train_loader, val_loader, str(exp_dir), device)
        
        logger.info("Starting training")
        trainer.train()
        
        logger.info("Training completed!")
#============================================================
    elif args.mode == 'inference':
        inferencer = Inferencer(cfg)
        
        condition_paths = os.listdir(cfg.inference.conditions)
        inference_results_dir = Path(f"exps/{cfg.inference.result_dir}_{time.strftime('%m%d%H%M', time.localtime())}")
        inference_results_dir.mkdir(parents=True, exist_ok=True)        
        for condition_path in condition_paths:
            data_id = condition_path[:5]
            condition_path = os.path.join(cfg.inference.conditions, condition_path)
        
            logger.info(f"Loading condition from {condition_path}")
            condition = load_condition(condition_path, device)
            
            # 单样本生成
            logger.info("Generating sample")
            matrices = inferencer.generate_tensor(
                condition=condition,
                num_inference_steps=cfg.inference.sampling_steps,
                eta=cfg.inference.eta,
            )

            generated_params_path = inference_results_dir / f"generated_{data_id}.pth"
            save_cfg(cfg, inference_results_dir / "config.yaml")
            
            torch.save(matrices['params'].cpu(), generated_params_path)
            
            logger.info(f"Saved params to: {generated_params_path}")
        
        logger.info("Generation completed!")
