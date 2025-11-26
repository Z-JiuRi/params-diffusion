"""
UNet噪声预测模型
功能：
1. 实现1D UNet架构，用于处理2048维向量
2. 支持时间嵌入和条件融合
3. 包含下采样和上采样结构
4. 支持eps/x/v三种预测模式
"""

import torch
import torch.nn as nn
from typing import List, Optional
from models.embedding import TimeEmbedding, ConditionEmbedding


class ResidualBlock(nn.Module):
    """
    残差块，用于UNet的基本构建单元
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: int,
        cond_emb_dim: int,
        dropout: float = 0.1
    ):
        """
        Args:
            in_channels: 输入通道数
            out_channels: 输出通道数
            time_emb_dim: 时间嵌入维度
            cond_emb_dim: 条件嵌入维度
            dropout: dropout率
        """
        super().__init__()
        
        # 第一个卷积块
        self.conv1 = nn.Sequential(
            nn.GroupNorm(8, in_channels),
            nn.SiLU(),
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)
        )
        
        # 时间和条件嵌入投影
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_channels)
        )
        
        self.cond_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_emb_dim, out_channels)
        )
        
        # 第二个卷积块
        self.conv2 = nn.Sequential(
            nn.GroupNorm(8, out_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)
        )
        
        # 残差连接
        if in_channels != out_channels:
            self.shortcut = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()
    
    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        cond_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: 输入特征，shape [B, C, L]
            time_emb: 时间嵌入，shape [B, time_emb_dim]
            cond_emb: 条件嵌入，shape [B, cond_emb_dim]
        
        Returns:
            输出特征，shape [B, out_channels, L]
        """
        h = self.conv1(x)
        
        # 添加时间和条件信息
        time_emb = self.time_mlp(time_emb)[:, :, None]
        cond_emb = self.cond_mlp(cond_emb)[:, :, None]
        h = h + time_emb + cond_emb
        
        h = self.conv2(h)
        
        return h + self.shortcut(x)


class DownsampleBlock(nn.Module):
    """下采样块"""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel_size=3, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UpsampleBlock(nn.Module):
    """上采样块"""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.ConvTranspose1d(channels, channels, kernel_size=4, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet1D(nn.Module):
    """
    1D UNet用于扩散模型
    处理2048维向量，输出相同维度的预测
    """
    
    def __init__(
        self,
        data_dim: int = 2048,
        hidden_dims: List[int] = [128, 256, 512, 1024, 2048],
        time_emb_dim: int = 512,
        num_rows: int = 128,
        row_emb_dim: int = 512,
        condition_dim: int = 512,
        fusion_type: str = "concat",
        num_res_blocks: int = 2,
        dropout: float = 0.1
    ):
        """
        Args:
            data_dim: 输入数据维度（2048）
            hidden_dims: 各层隐藏维度列表
            time_emb_dim: 时间嵌入维度
            num_rows: 行数（128）
            row_emb_dim: 行嵌入维度
            condition_dim: 外部条件维度（512）
            fusion_type: 条件融合方式
            num_res_blocks: 每个分辨率级别的残差块数量
            dropout: dropout率
        """
        super().__init__()
        self.data_dim = data_dim
        
        # 时间嵌入
        self.time_embedding = TimeEmbedding(time_emb_dim, time_emb_dim)
        
        # 条件嵌入和融合
        self.condition_embedding = ConditionEmbedding(
            num_rows=num_rows,
            row_emb_dim=row_emb_dim,
            condition_dim=condition_dim,
            fusion_type=fusion_type,
            output_dim=time_emb_dim
        )
        cond_emb_dim = self.condition_embedding.output_dim
        
        # 输入投影：将2048维向量投影到hidden_dims[0]通道
        # 这里将向量reshape为[B, 1, 2048]，然后投影到[B, C, 2048]
        self.input_proj = nn.Conv1d(1, hidden_dims[0], kernel_size=1)
        
        # 编码器（下采样路径）
        self.encoder_blocks = nn.ModuleList()
        self.downsample_blocks = nn.ModuleList()
        
        in_ch = hidden_dims[0]
        for i, out_ch in enumerate(hidden_dims):
            # 残差块
            blocks = nn.ModuleList()
            for _ in range(num_res_blocks):
                blocks.append(
                    ResidualBlock(in_ch, out_ch, time_emb_dim, cond_emb_dim, dropout)
                )
                in_ch = out_ch
            self.encoder_blocks.append(blocks)
            
            # 下采样（最后一层不下采样）
            if i < len(hidden_dims) - 1:
                self.downsample_blocks.append(DownsampleBlock(out_ch))
        
        # 中间层
        self.middle_block = ResidualBlock(
            hidden_dims[-1], hidden_dims[-1], time_emb_dim, cond_emb_dim, dropout
        )
        
        # 解码器（上采样路径）
        self.decoder_blocks = nn.ModuleList()
        self.upsample_blocks = nn.ModuleList()
        
        reversed_dims = list(reversed(hidden_dims))
        for i in range(len(reversed_dims)):
            in_ch = reversed_dims[i]
            out_ch = reversed_dims[i + 1] if i + 1 < len(reversed_dims) else reversed_dims[-1]
            
            # 上采样（第一层不上采样）
            if i > 0:
                self.upsample_blocks.append(UpsampleBlock(in_ch))
            
            # 残差块（输入通道加倍，因为有skip connection）
            blocks = nn.ModuleList()
            for j in range(num_res_blocks):
                blocks.append(
                    ResidualBlock(
                        in_ch * 2 if j == 0 else out_ch,
                        out_ch,
                        time_emb_dim,
                        cond_emb_dim,
                        dropout
                    )
                )
            self.decoder_blocks.append(blocks)
        
        # 输出投影：投影回原始维度
        self.output_proj = nn.Sequential(
            nn.GroupNorm(8, hidden_dims[0]),
            nn.SiLU(),
            nn.Conv1d(hidden_dims[0], 1, kernel_size=1)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        time: torch.Tensor,
        row_ids: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: 输入数据，shape [B, 2048]
            time: 时间步，shape [B]
            row_ids: 行编号，shape [B]
            condition: 外部条件，shape [B, 512]
        
        Returns:
            预测输出，shape [B, 2048]
        """
        # 获取嵌入
        time_emb = self.time_embedding(time)  # [B, time_emb_dim]
        cond_emb = self.condition_embedding(row_ids, condition)  # [B, cond_emb_dim]
        
        # 输入投影：[B, 2048] -> [B, 1, 2048] -> [B, C, 2048]
        h = x.unsqueeze(1)
        h = self.input_proj(h)
        
        # 编码器
        skip_connections = []
        for i, (blocks, downsample) in enumerate(
            zip(self.encoder_blocks, self.downsample_blocks + [None])
        ):
            for block in blocks:
                h = block(h, time_emb, cond_emb)
            skip_connections.append(h)
            
            if downsample is not None:
                h = downsample(h)
        
        # 中间层
        h = self.middle_block(h, time_emb, cond_emb)
        
        # 解码器
        skip_connections = skip_connections[::-1]
        for i, (upsample, blocks) in enumerate(
            zip([None] + list(self.upsample_blocks), self.decoder_blocks)
        ):
            if upsample is not None:
                h = upsample(h)
            
            # 添加skip connection
            skip = skip_connections[i]
            h = torch.cat([h, skip], dim=1)
            
            for block in blocks:
                h = block(h, time_emb, cond_emb)
        
        # 输出投影：[B, C, 2048] -> [B, 1, 2048] -> [B, 2048]
        out = self.output_proj(h)
        out = out.squeeze(1)
        
        return out
