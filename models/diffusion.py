"""
扩散过程核心逻辑
功能：
1. 实现DDPM的前向扩散过程
2. 实现三种预测模式（eps/x/v）的损失计算
3. 实现DDPM和DDIM采样
4. 管理噪声调度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Dict
from enum import Enum
# from torchmetrics.functional import cosine_similarity

from utils.visualize import plot_asymmetric_violin, plot_heatmap, plot_gaussian, plot_value_dist
from models.losses import load_loss_fn

class PredictionType(Enum):
    """预测类型枚举"""
    EPS = "eps"  # 预测噪声
    X = "x"      # 预测原始数据
    V = "v"      # 预测v-prediction


class NoiseScheduler(nn.Module):
    """
    噪声调度器
    管理扩散过程中的beta、alpha等参数
    """
    
    def __init__(
        self,
        num_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear"
    ):
        """
        Args:
            num_timesteps: 扩散步数
            beta_start: beta起始值
            beta_end: beta结束值
            beta_schedule: beta调度方式 ("linear" 或 "cosine")
        """
        super().__init__()
        self.num_timesteps = num_timesteps

        # 生成beta序列
        if beta_schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, num_timesteps)
        elif beta_schedule == "cosine":
            betas = self._cosine_beta_schedule(num_timesteps)
        else:
            raise ValueError(f"Unknown beta_schedule: {beta_schedule}")

        # 计算alpha相关参数
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # 计算后验分布参数
        sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod)
        sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1)

        # 计算后验方差
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        posterior_log_variance_clipped = torch.log(
            torch.clamp(posterior_variance, min=1e-20)
        )
        posterior_mean_coef1 = (
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        posterior_mean_coef2 = (
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        )

        # 注册为 buffers，随模块移动但不作为可训练参数
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)
        self.register_buffer('sqrt_alphas_cumprod', sqrt_alphas_cumprod)
        self.register_buffer('sqrt_one_minus_alphas_cumprod', sqrt_one_minus_alphas_cumprod)
        self.register_buffer('sqrt_recip_alphas_cumprod', sqrt_recip_alphas_cumprod)
        self.register_buffer('sqrt_recipm1_alphas_cumprod', sqrt_recipm1_alphas_cumprod)
        self.register_buffer('posterior_variance', posterior_variance)
        self.register_buffer('posterior_log_variance_clipped', posterior_log_variance_clipped)
        self.register_buffer('posterior_mean_coef1', posterior_mean_coef1)
        self.register_buffer('posterior_mean_coef2', posterior_mean_coef2)
    
    def _cosine_beta_schedule(self, timesteps: int, s: float = 0.008) -> torch.Tensor:
        """
        余弦调度
        """
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)
    
    def add_noise(
        self,
        x_start: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor
    ) -> torch.Tensor:
        """
        前向扩散：向原始数据添加噪声
        q(x_t | x_0) = N(sqrt(alpha_cumprod) * x_0, (1 - alpha_cumprod) * I)
        
        Args:
            x_start: 原始数据，shape [B, D]
            noise: 噪声，shape [B, D]
            timesteps: 时间步，shape [B]
        
        Returns:
            添加噪声后的数据，shape [B, D]
        """
        sqrt_alpha_prod = self.sqrt_alphas_cumprod[timesteps]
        sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alphas_cumprod[timesteps]
        
        # 扩展维度以匹配数据维度
        while len(sqrt_alpha_prod.shape) < len(x_start.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        
        return sqrt_alpha_prod * x_start + sqrt_one_minus_alpha_prod * noise


class DiffusionModel(nn.Module):
    """
    扩散模型包装器
    整合UNet模型和扩散过程
    """
    
    def __init__(
        self,
        model: nn.Module,
        num_timesteps: int = 1000,
        beta_start: float = 0.0001,
        beta_end: float = 0.02,
        beta_schedule: str = "linear",
        prediction_type: str = "eps",
        result_dir: str = "results",
        loss_type: str = "l1"
    ):
        """
        Args:
            model: UNet噪声预测模型
            num_timesteps: 扩散步数
            beta_start: beta起始值
            beta_end: beta结束值
            beta_schedule: beta调度方式
            prediction_type: 预测类型 ("eps", "x", "v")
            result_dir: 结果目录
            loss_type: 损失类型
        """
        super().__init__()
        self.model = model
        self.noise_scheduler = NoiseScheduler(
            num_timesteps, beta_start, beta_end, beta_schedule
        )
        self.prediction_type = PredictionType(prediction_type)
        self.result_dir = result_dir
        self.loss_fn = load_loss_fn(loss_type)
    
    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        row_ids: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 噪声数据，shape [B, D]
            time: 时间步，shape [B]
            row_ids: 行编号，shape [B]
            condition: 条件向量，shape [B, C]
        
        Returns:
            模型预测，shape [B, D]
        """
        return self.model(x, time, row_ids, condition)
    
    def compute_loss(
        self,
        x_start: torch.Tensor,
        row_ids: torch.Tensor,
        condition: torch.Tensor,
        tag: str = "train"
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算训练损失
        
        Args:
            x_start: 原始数据，shape [B, D]
            row_ids: 行编号，shape [B]
            condition: 条件向量，shape [B, C]
        
        Returns:
            loss: 损失值
            metrics: 损失指标字典
        """
        batch_size = x_start.shape[0]
        device = x_start.device
        
        # 随机采样时间步
        timesteps = torch.randint(
            0, self.noise_scheduler.num_timesteps,
            (batch_size,), device=device
        ).long()
        
        # 生成噪声
        noise = torch.randn_like(x_start)
        
        # 添加噪声
        x_noisy = self.noise_scheduler.add_noise(x_start, noise, timesteps)
        
        # 模型预测
        model_output = self.forward(x_noisy, timesteps, row_ids, condition)
        
        # 根据预测类型计算目标和损失
        if self.prediction_type == PredictionType.EPS:
            # 预测噪声
            target = noise
            
        elif self.prediction_type == PredictionType.X:
            # 预测原始数据
            target = x_start
            
        elif self.prediction_type == PredictionType.V:
            # v-prediction: v = sqrt(alpha_cumprod) * eps - sqrt(1 - alpha_cumprod) * x
            sqrt_alpha_prod = self.noise_scheduler.sqrt_alphas_cumprod[timesteps]
            sqrt_one_minus_alpha_prod = self.noise_scheduler.sqrt_one_minus_alphas_cumprod[timesteps]
            
            while len(sqrt_alpha_prod.shape) < len(x_start.shape):
                sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
                sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
            
            target = sqrt_alpha_prod * noise - sqrt_one_minus_alpha_prod * x_start
        
        if tag:
            epoch = int(tag.split("_")[1])
            if epoch % 10 == 0 or epoch == 1:
                plot_asymmetric_violin(
                    model_output, target,
                    labels=["model_output", "target"],
                    title=f"{tag} {self.prediction_type}",
                    filename=f"{self.result_dir}/violin/{tag}.png"
                )
                plot_heatmap(
                    model_output, target,
                    filename=f"{self.result_dir}/heatmap/{tag}.png"
                )
                plot_gaussian(
                    model_output - target,
                    filename=f"{self.result_dir}/diff/{tag}.png"
                )
                plot_value_dist(
                    model_output, target,
                    filename=f"{self.result_dir}/dist/{tag}.png"
                )
        
        # 计算MSE损失
        loss = self.loss_fn(model_output, target)
        
        return loss
    
    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        row_ids: torch.Tensor,
        condition: torch.Tensor,
        num_inference_steps: Optional[int] = None,
        eta: float = 0.0,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """
        DDIM采样
        
        Args:
            batch_size: 批量大小
            row_ids: 行编号，shape [B]
            condition: 条件向量，shape [B, C]
            num_inference_steps: 推理步数（None表示使用全部步数）
            eta: DDIM eta参数（0为确定性采样，1为DDPM）
            generator: 随机数生成器
        
        Returns:
            生成的样本，shape [B, D]
        """
        device = condition.device
        data_dim = self.model.data_dim
        
        # 初始化为纯噪声
        x = torch.randn(
            batch_size, data_dim,
            device=device, generator=generator
        )
        
        # 设置推理步数
        if num_inference_steps is None:
            num_inference_steps = self.noise_scheduler.num_timesteps
        
        # 创建时间步序列
        timesteps = torch.linspace(
            self.noise_scheduler.num_timesteps - 1, 0,
            num_inference_steps, device=device
        ).long()
        
        # 逐步去噪
        for i, t in enumerate(timesteps):
            # 扩展时间步
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            
            # 模型预测
            model_output = self.forward(x, t_batch, row_ids, condition)
            
            # 根据预测类型转换为预测的x0和eps
            pred_x0, pred_eps = self._get_x0_and_eps(x, model_output, t)
            
            # DDIM更新
            if i < len(timesteps) - 1:
                t_next = timesteps[i + 1]
                x = self._ddim_step(x, pred_x0, pred_eps, t, t_next, eta, generator)
            else:
                x = pred_x0
        
        return x
    
    def _get_x0_and_eps(
        self,
        x_t: torch.Tensor,
        model_output: torch.Tensor,
        t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        根据预测类型获取x0和eps的预测
        """
        
        sqrt_alpha_prod = self.noise_scheduler.sqrt_alphas_cumprod[t]
        sqrt_one_minus_alpha_prod = self.noise_scheduler.sqrt_one_minus_alphas_cumprod[t]
        
        while len(sqrt_alpha_prod.shape) < len(x_t.shape):
            sqrt_alpha_prod = sqrt_alpha_prod.unsqueeze(-1)
            sqrt_one_minus_alpha_prod = sqrt_one_minus_alpha_prod.unsqueeze(-1)
        
        if self.prediction_type == PredictionType.EPS:
            pred_eps = model_output
            pred_x0 = (x_t - sqrt_one_minus_alpha_prod * pred_eps) / sqrt_alpha_prod
            
        elif self.prediction_type == PredictionType.X:
            pred_x0 = model_output
            pred_eps = (x_t - sqrt_alpha_prod * pred_x0) / sqrt_one_minus_alpha_prod
            
        elif self.prediction_type == PredictionType.V:
            pred_v = model_output
            pred_x0 = sqrt_alpha_prod * x_t - sqrt_one_minus_alpha_prod * pred_v
            pred_eps = sqrt_alpha_prod * pred_v + sqrt_one_minus_alpha_prod * x_t
        
        return pred_x0, pred_eps
    
    def _ddim_step(
        self,
        x_t: torch.Tensor,
        pred_x0: torch.Tensor,
        pred_eps: torch.Tensor,
        t: torch.Tensor,
        t_next: torch.Tensor,
        eta: float,
        generator: Optional[torch.Generator]
    ) -> torch.Tensor:
        """
        DDIM单步更新
        """
        device = x_t.device
        
        alpha_prod_t = self.noise_scheduler.alphas_cumprod[t]
        alpha_prod_t_next = self.noise_scheduler.alphas_cumprod[t_next]
        
        while len(alpha_prod_t.shape) < len(x_t.shape):
            alpha_prod_t = alpha_prod_t.unsqueeze(-1)
            alpha_prod_t_next = alpha_prod_t_next.unsqueeze(-1)
        
        # 计算方向
        sigma_t = eta * torch.sqrt(
            (1 - alpha_prod_t_next) / (1 - alpha_prod_t) *
            (1 - alpha_prod_t / alpha_prod_t_next)
        )
        
        # 预测方向
        pred_dir = torch.sqrt(1 - alpha_prod_t_next - sigma_t**2) * pred_eps
        
        # 更新x
        x_next = torch.sqrt(alpha_prod_t_next) * pred_x0 + pred_dir
        
        # 添加噪声
        if eta > 0:
            noise = torch.randn(x_t.shape, device=device, generator=generator)
            x_next = x_next + sigma_t * noise
        
        return x_next
