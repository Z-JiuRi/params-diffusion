import re
import torch
import torch.nn.functional as F

from typing import List, Optional, Dict

import torch
from torch import nn

# 定义基础损失类
class BaseLoss(nn.Module):
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        raise NotImplementedError()

class MAELoss(BaseLoss):
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        标准 L1 损失（MAE），对所有元素取平均。
        """
        return F.l1_loss(x_pred, x_true)

class MSELoss(BaseLoss):
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        标准 MSE 损失（均方误差），对所有元素取平均。
        """
        return F.mse_loss(x_pred, x_true)

class HuberLoss(BaseLoss):
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Huber 损失，对异常值有鲁棒性。
        """
        return F.huber_loss(x_pred, x_true)

class LinearWeightedMSELoss(BaseLoss):
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        线性加权均方误差损失，对每个元素进行加权，离真实值越远，权重越大。
        """
        # 计算预测值与真实值的绝对误差
        abs_errors = torch.abs(x_pred - x_true)
        
        # 使用固定的线性权重：权重 = 1 + 绝对误差
        weights = 1.0 + abs_errors
        
        # 计算加权均方误差损失
        loss = (x_pred - x_true) ** 2
        return (loss * weights).mean()

class ExpWeightedMSELoss(BaseLoss):
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        指数加权均方误差损失，对每个元素进行加权，离真实值越远，权重越大。
        """
        # 计算预测值与真实值的绝对误差
        abs_errors = torch.abs(x_pred - x_true)
        
        # 使用固定的指数权重：权重 = exp(绝对误差)
        weights = torch.exp(abs_errors)
        
        # 计算加权均方误差损失
        loss = (x_pred - x_true) ** 2
        return (loss * weights).mean()

class MeanStdWeightedMSELoss(BaseLoss):
    def __init__(self, a1=1.0, a2=0.0, a3=0.1, a4=0.0, a5=0.0):
        super().__init__()
        self.alpha = a1  # MSE权重
        self.beta = a2    # 均值差异权重
        self.gamma = a3  # 标准差差异权重
    
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        均值方差加权 MSE 损失，同时约束数值精度、均值和方差
        """
        # 1. 基础MSE损失（数值精度）
        mse_loss = F.mse_loss(x_pred, x_true)
        
        # 2. 均值差异损失（分布中心对齐）
        mean_pred = x_pred.mean()
        mean_true = x_true.mean()
        # 使用相对差异，避免尺度问题
        mean_loss = torch.abs(mean_pred - mean_true) / (torch.abs(mean_true) + 1e-8)
        
        # 3. 标准差差异损失（分布形状对齐）
        std_pred = x_pred.std()
        std_true = x_true.std()
        std_loss = torch.abs(std_pred - std_true) / (std_true + 1e-8)
        
        # 组合损失
        total_loss = (self.alpha * mse_loss + 
                     self.beta * mean_loss + 
                     self.gamma * std_loss)
        
        return total_loss

class LinearWeightedMAELoss(BaseLoss):
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        weight = kwargs.get('weight', 1.0)  # 默认权重为 1.0（可以是 float 或 tensor）
        
        # # 对weight做zscore标准化再取绝对值
        # weight = torch.abs((weight - weight.mean()) / (weight.std() + 1e-8))
        
        # 对weight做max标准化再取绝对值
        maxx = weight.abs().max()
        weight = torch.abs(weight / maxx)

        # Step 1: 计算逐元素差值
        diff = x_pred - x_true
        
        # Step 2: 绝对值
        abs_diff = torch.abs(diff)
        
        # Step 3: 对每个位置的绝对值乘以权重
        # 注意：weight 可以是标量，也可以是与 x_pred shape 相同的张量
        weighted_abs_diff = abs_diff * weight
        
        # Step 4: 求平均，得到一个标量 loss（也可以用 .sum()）
        loss = weighted_abs_diff.mean()  # 或者用 .sum() 如果你想要总和
        
        return loss

class ExpWeightedMAELoss(BaseLoss):
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        # 可选：提取权重，假设传入的参数名叫 'weight'
        weight = kwargs.get('weight', 1.0)  # 默认权重为 1.0（可以是 float 或 tensor）
        # 对weight做zscore标准化再取绝对值
        weight = torch.abs((weight - weight.mean()) / (weight.std() + 1e-8))
        # 做exp变换放大权重差异
        weight = torch.exp(weight)
        
        # Step 1: 计算逐元素差值
        diff = x_pred - x_true
        
        # Step 2: 绝对值
        abs_diff = torch.abs(diff)
        
        # Step 3: 对每个位置的绝对值乘以权重
        # 注意：weight 可以是标量，也可以是与 x_pred shape 相同的张量
        weighted_abs_diff = abs_diff * weight
        
        # Step 4: 求平均，得到一个标量 loss（也可以用 .sum()）
        loss = weighted_abs_diff.mean()  # 或者用 .sum() 如果你想要总和
        
        return loss


class WeightedMSELoss(BaseLoss):
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        # 可选：提取权重，假设传入的参数名叫 'weight'
        weight = kwargs.get('weight', 1.0)  # 默认权重为 1.0（可以是 float 或 tensor）
        # 对weight做zscore标准化再取绝对值
        weight = torch.abs((weight - weight.mean()) / (weight.std() + 1e-8))
        # # 做exp变换放大权重差异
        # weight = torch.exp(weight)
        
        # Step 1: 计算逐元素差值
        diff = x_pred - x_true

        # Step 2: 平方差值
        squared_diff = diff ** 2

        # Step 3: 对每个位置的平方差乘以权重
        # 注意：weight 可以是标量，也可以是与 x_pred shape 相同的张量
        weighted_squared_diff = squared_diff * weight

        # Step 4: 求平均，得到一个标量 loss（也可以用 .sum()）
        loss = weighted_squared_diff.mean()  # 或者用 .sum() 如果你想要总和

        return loss

class SampleMSELoss(BaseLoss):
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        结合样本MSE损失
        """
        noise_loss = F.mse_loss(x_pred, x_true)
        
        # 2. 样本MSE损失
        sample_loss = F.mse_loss(kwargs['pred'], kwargs['true'])
        return noise_loss + sample_loss * kwargs['weight']

class MinDiffLoss1(BaseLoss):
    def __init__(self, a1=1.0, a2=0.5):
        super().__init__()
        self.alpha = a1 # MSE权重
        self.beta = a2  # 差异权重
    
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        最小化pred和true最大差值差异损失
        """
        # 1. 基础MSE损失
        mse_loss = F.mse_loss(x_pred, x_true)
        
        # 2. 基础最大差异损失
        max_diff_loss = torch.max(torch.abs(x_pred - x_true))

        return self.alpha * mse_loss + self.beta * max_diff_loss

class MinDiffLoss2(BaseLoss):
    def __init__(self, a1=1.0, a2=0.5, a3=0.2):
        super().__init__()
        self.alpha = a1
        self.beta = a2
        self.gamma = a3
    
    def forward(self, x_pred, x_true):
        # 1. MSE损失
        mse = F.mse_loss(x_pred, x_true)
        
        # 2. 改进的范围损失：只惩罚过大的范围，不惩罚正常变化
        pred_range = torch.max(x_pred) - torch.min(x_pred)
        true_range = torch.max(x_true) - torch.min(x_true)
        # 只有当预测范围明显大于真实范围时才惩罚
        range_penalty = F.relu(pred_range - true_range * (1 + self.gamma))  # 允许20%的浮动
        
        return self.alpha * mse + self.beta * range_penalty

class MinDiffLoss3(BaseLoss):
    def __init__(self, a1=1.0, a2=0.5, a3=0.5):
        super().__init__()
        self.alpha = a1 # MSE权重
        self.beta = a2  # 差异权重
        self.gamma = a3  # 范围权重
    
    def forward(self, x_pred: torch.Tensor, x_true: torch.Tensor, **kwargs) -> torch.Tensor:
        loss1 = torch.max(torch.abs(x_pred - x_true))  # 最大误差
        loss2 = torch.max(x_pred) - torch.min(x_pred)  # 输出范围
        mse = F.mse_loss(x_pred, x_true)

        return self.alpha * mse + self.beta * loss1 + self.gamma * loss2

class MinDiffLoss4(BaseLoss):
    def __init__(self, a1=1.0, a2=0.5, a3=0.3):
        super().__init__()
        self.alpha = a1
        self.beta = a2  
        self.gamma = a3
    
    def forward(self, x_pred, x_true):
        # 1. MSE损失
        mse = F.mse_loss(x_pred, x_true)
        
        # 2. 最大绝对误差
        max_abs_error = torch.max(torch.abs(x_pred - x_true))
        
        # 3. 改进的范围损失：只惩罚过大的范围，不惩罚正常变化
        pred_range = torch.max(x_pred) - torch.min(x_pred)
        true_range = torch.max(x_true) - torch.min(x_true)
        # 只有当预测范围明显大于真实范围时才惩罚
        range_penalty = F.relu(pred_range - true_range * 1.2)  # 允许20%的浮动
        
        return self.alpha * mse + self.beta * max_abs_error + self.gamma * range_penalty

def load_loss_fn(loss_type: str, **kwargs) -> BaseLoss:
    """
    根据损失类型加载对应的损失函数。

    参数:
    - loss_type: 损失类型，可选值为 'l1', 'l2', 'huber', 'linear_weighted_mse'。

    返回:
    - 对应的损失函数实例。
    """
    losses = {
        'MAELoss': MAELoss(),
        'MSELoss': MSELoss(),
        'HuberLoss': HuberLoss(),
        'LinearWeightedMSELoss': LinearWeightedMSELoss(),
        'ExpWeightedMSELoss': ExpWeightedMSELoss(),
        'ExpWeightedMAELoss': ExpWeightedMAELoss(),
        'WeightedMSELoss': WeightedMSELoss(),
        'SampleMSELoss': SampleMSELoss(),
        'LinearWeightedMSELoss': LinearWeightedMSELoss(),
        'MeanStdWeightedMSELoss': MeanStdWeightedMSELoss(),
        'MinDiffLoss1': MinDiffLoss1(),
        'MinDiffLoss2': MinDiffLoss2(),
        'MinDiffLoss3': MinDiffLoss3(),
        'MinDiffLoss4': MinDiffLoss4(),
    }
    if loss_type not in losses:
        raise ValueError(f"Unknown loss type: {loss_type}. "
                         f"Available types are: {list(losses.keys())}")
    
    return losses[loss_type]