from models.transformer import DiffusionTransformer
"""
推理模块
功能：
1. 加载训练好的合并整体模型（128×2048）
2. 读取外部条件数据
3. 生成128×2048的数据矩阵
4. 支持批量生成和单样本生成
"""

import torch
import yaml
import os
import argparse
from pathlib import Path
from typing import Dict, Optional, List
import logging

from models.unet import UNet1D
from models.diffusion import DiffusionModel

logger = logging.getLogger(__name__)


class Inferencer:
    """扩散模型推理器"""
    
    def __init__(
        self,
        cfg: Dict,
    ):
        """
        Args:
            cfg: 配置字典
        """
        self.cfg = cfg
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.model_params = self._load_model(self.cfg.inference.checkpoint_params)
        self.model_params.eval()
        
        logger.info("Model loaded successfully!")
    
    def _load_model(self, checkpoint_path: str) -> DiffusionModel:
        """加载模型"""
        if getattr(self.cfg, 'unet', None) is not None:
            model = UNet1D(
                data_dim=       self.cfg.data.data_dim,
                hidden_dims=    self.cfg.unet.hidden_dims,
                time_emb_dim=   self.cfg.unet.time_emb_dim,
                num_rows=       self.cfg.data.num_rows,
                row_emb_dim=    self.cfg.unet.row_emb_dim,
                condition_dim=  self.cfg.data.condition_dim,
                fusion_type=    self.cfg.diffusion.fusion_type,
                num_res_blocks= self.cfg.unet.num_res_blocks,
                dropout=        self.cfg.unet.dropout
            )
        elif getattr(self.cfg, 'transformer', None) is not None:
            model = DiffusionTransformer(
                data_dim=       self.cfg.data.data_dim,
                hidden_dim=     self.cfg.transformer.hidden_dim,
                num_layers=     self.cfg.transformer.num_layers,
                num_heads=      self.cfg.transformer.num_heads,
                mlp_ratio=      self.cfg.transformer.mlp_ratio,
                time_emb_dim=   self.cfg.transformer.time_emb_dim,
                num_rows=       self.cfg.data.num_rows,
                row_emb_dim=    self.cfg.transformer.row_emb_dim,
                condition_dim=  self.cfg.data.condition_dim,
                fusion_type=    self.cfg.diffusion.fusion_type,
                dropout=        self.cfg.transformer.dropout,
                patch_size=     self.cfg.transformer.patch_size,
                use_adaln=      self.cfg.transformer.use_adaln
            )
        
        diffusion_model = DiffusionModel(
            model=          model,
            num_timesteps=  self.cfg.diffusion.num_timesteps,
            beta_start=     self.cfg.diffusion.beta_start,
            beta_end=       self.cfg.diffusion.beta_end,
            beta_schedule=  self.cfg.diffusion.beta_schedule,
            prediction_type=self.cfg.diffusion.prediction_type,
            result_dir=     self.cfg.inference.result_dir,
            loss_type=      self.cfg.diffusion.loss_type
        )
        
        checkpoint = torch.load(checkpoint_path, weights_only=False, map_location=self.device)
        diffusion_model.load_state_dict(checkpoint['model_state_dict'])
        
        return diffusion_model.to(self.device)
    
    @torch.no_grad()
    def generate_tensor(
        self,
        condition: torch.Tensor,
        num_inference_steps: Optional[int] = None,
        eta: float = 0.0,
        seed: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """
        生成完整的128×2048矩阵
        
        Args:
            condition: 外部条件向量，shape [512]
            num_inference_steps: 推理步数
            eta: DDIM eta参数
            seed: 随机种子
        
        Returns:
            字典，包含 'params' 键，值为 [128, 2048] 的张量
        """
        
        # 设置随机种子
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        
        # 确保条件向量在正确的设备上
        condition = condition.to(self.device)
        if condition.dim() == 1:
            condition = condition.unsqueeze(0)  # [1, 512]
        
        row_ids = torch.arange(128, device=self.device)  # [128]
        condition_expanded = condition.expand(128, -1)  # [128, 512]
        
        logger.info("Generating params tensor...")
        params_tensor = self.model_params.sample(
            batch_size=128,
            row_ids=row_ids,
            condition=condition_expanded,
            num_inference_steps=num_inference_steps,
            eta=eta,
            generator=generator
        )  # [128, 2048]
        
        return {
            'params': params_tensor
        }
    
    @torch.no_grad()
    def generate_single_row(
        self,
        condition: torch.Tensor,
        row_id: int,
        num_inference_steps: Optional[int] = None,
        eta: float = 0.0,
        seed: Optional[int] = None
    ) -> torch.Tensor:
        """
        生成单个行向量
        
        Args:
            condition: 外部条件向量，shape [512]
            row_id: 行编号 (0-127)
            num_inference_steps: 推理步数
            eta: DDIM eta参数
            seed: 随机种子
        
        Returns:
            生成的行向量，shape [2048]
        """
        assert 0 <= row_id < 128, "row_id must be in range [0, 127]"
        
        # 设置随机种子
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        
        # 准备输入
        condition = condition.to(self.device).unsqueeze(0)  # [1, 512]
        row_ids = torch.tensor([row_id], device=self.device)  # [1]
        
        # 生成
        row_vector = self.model_params.sample(
            batch_size=1,
            row_ids=row_ids,
            condition=condition,
            num_inference_steps=num_inference_steps,
            eta=eta,
            generator=generator
        )  # [1, 2048]
        
        return row_vector.squeeze(0)  # [2048]
    
    @torch.no_grad()
    def generate_batch(
        self,
        conditions: List[torch.Tensor],
        output_dir: str,
        num_inference_steps: Optional[int] = None,
        eta: float = 0.0,
        seed: Optional[int] = None
    ):
        """
        批量生成并保存
        
        Args:
            conditions: 条件向量列表，每个shape为 [512]
            output_dir: 输出目录
            num_inference_steps: 推理步数
            eta: DDIM eta参数
            seed: 随机种子
        """
        os.makedirs(output_dir, exist_ok=True)
        
        params_dir = os.path.join(output_dir, "params")
        os.makedirs(params_dir, exist_ok=True)
        
        for idx, condition in enumerate(conditions):
            logger.info(f"Generating sample {idx + 1}/{len(conditions)}...")
            
            # 生成矩阵
            matrices = self.generate_tensor(
                condition,
                num_inference_steps=num_inference_steps,
                eta=eta,
                seed=seed + idx if seed is not None else None
            )
            
            # 保存
            sample_id = f"generated_{idx:05d}"
            
            params_path = os.path.join(params_dir, f"{sample_id}_params.pth")
            torch.save(matrices['params'].cpu(), params_path)
            
            logger.info(f"Saved: {params_path}")


def load_condition(condition_path: str, device: torch.device) -> torch.Tensor:
    """加载条件向量"""
    condition = torch.load(condition_path, weights_only=False, map_location=device)
    assert condition.shape[0] == 512, f"Expected condition dim 512, got {condition.shape[0]}"
    return condition


# if __name__ == '__main__':
#     parser = argparse.ArgumentParser(description='Generate samples using trained diffusion models')
#     parser.add_argument('--cfg', type=str, default='cfg.yaml',
#                         help='Path to cfg file')
#     parser.add_argument('--checkpoint_linear1', type=str, required=True,
#                         help='Path to linear1 model checkpoint')
#     parser.add_argument('--checkpoint_linear2', type=str, required=True,
#                         help='Path to linear2 model checkpoint')
#     parser.add_argument('--condition', type=str, required=True,
#                         help='Path to condition vector file (.pth)')
#     parser.add_argument('--output_dir', type=str, default='./generated',
#                         help='Output directory for generated samples')
#     parser.add_argument('--num_samples', type=int, default=1,
#                         help='Number of samples to generate')
#     parser.add_argument('--sampling_steps', type=int, default=None,
#                         help='Number of sampling steps (None uses cfg value)')
#     parser.add_argument('--eta', type=float, default=0.0,
#                         help='DDIM eta parameter (0=deterministic, 1=stochastic)')
#     parser.add_argument('--seed', type=int, default=None,
#                         help='Random seed for reproducibility')
#     parser.add_argument('--device', type=str, default='cuda',
#                         help='Device to use (cuda or cpu)')
#     args = parser.parse_args()
    
#     # 加载配置
#     with open(args.cfg, 'r') as f:
#         cfg = yaml.safe_load(f)
    
#     # 设置设备
#     device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
#     logger.info(f"Using device: {device}")
    
#     # 创建推理器
#     inference = Inferencer(
#         cfg,
#         args.checkpoint_linear1,
#         args.checkpoint_linear2,
#         device
#     )
    
#     # 加载条件
#     logger.info(f"Loading condition from {args.condition}")
#     condition = load_condition(args.condition, device)
    
#     # 生成样本
#     if args.num_samples == 1:
#         # 单样本生成
#         logger.info("Generating single sample...")
#         matrices = inference.generate_tensor(
#             condition,
#             num_inference_steps=args.sampling_steps,
#             eta=args.eta,
#             seed=args.seed
#         )
        
#         # 保存
#         os.makedirs(args.output_dir, exist_ok=True)
        
#         linear1_path = os.path.join(args.output_dir, "generated_linear1.pth")
#         linear2_path = os.path.join(args.output_dir, "generated_linear2.pth")
        
#         torch.save(matrices['linear1'].cpu(), linear1_path)
#         torch.save(matrices['linear2'].cpu(), linear2_path)
        
#         logger.info(f"Saved linear1 to: {linear1_path}")
#         logger.info(f"Saved linear2 to: {linear2_path}")
        
#     else:
#         # 批量生成（使用相同条件但不同随机种子）
#         logger.info(f"Generating {args.num_samples} samples...")
#         conditions = [condition] * args.num_samples
        
#         inference.generate_batch(
#             conditions,
#             args.output_dir,
#             num_inference_steps=args.sampling_steps,
#             eta=args.eta,
#             seed=args.seed
#         )
    
#     logger.info("Generation completed!")
