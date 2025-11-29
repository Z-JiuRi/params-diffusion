"""
Diffusion Transformer (DiT) 模型
功能：
1. 使用Transformer替代UNet作为扩散模型的去噪网络
2. 支持时间嵌入和条件融合
3. 使用自注意力机制处理序列数据
4. 支持eps/x/v三种预测模式
"""

import torch
import torch.nn as nn
import math
from typing import Optional
from models.embedding import TimeEmbedding, ConditionEmbedding


class SinusoidalPositionEmbedding(nn.Module):
    """正弦位置编码"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            positions: shape [B, L]
        Returns:
            position embeddings: shape [B, L, dim]
        """
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=positions.device) * -emb)
        emb = positions.unsqueeze(-1) * emb.unsqueeze(0).unsqueeze(0)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class AdaptiveLayerNorm(nn.Module):
    """自适应层归一化（AdaLN）
    根据时间和条件嵌入调整归一化参数
    """
    
    def __init__(self, hidden_dim: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.scale_shift = nn.Linear(cond_dim, hidden_dim * 2)
        
        # 初始化为接近恒等映射
        nn.init.zeros_(self.scale_shift.weight)
        nn.init.zeros_(self.scale_shift.bias)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: shape [B, L, D]
            cond: shape [B, cond_dim]
        Returns:
            normalized output: shape [B, L, D]
        """
        scale_shift = self.scale_shift(cond).unsqueeze(1)  # [B, 1, D*2]
        scale, shift = scale_shift.chunk(2, dim=-1)  # [B, 1, D] each
        
        x = self.norm(x)
        x = x * (1 + scale) + shift
        return x


class TransformerBlock(nn.Module):
    """Transformer块，包含自注意力和前馈网络"""
    
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        use_adaln: bool = True,
        cond_dim: Optional[int] = None
    ):
        super().__init__()
        self.use_adaln = use_adaln
        
        # 归一化层
        if use_adaln:
            assert cond_dim is not None
            self.norm1 = AdaptiveLayerNorm(hidden_dim, cond_dim)
            self.norm2 = AdaptiveLayerNorm(hidden_dim, cond_dim)
        else:
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.norm2 = nn.LayerNorm(hidden_dim)
        
        # 多头自注意力
        self.attn = nn.MultiheadAttention(
            hidden_dim,
            num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 前馈网络
        mlp_hidden_dim = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, hidden_dim),
            nn.Dropout(dropout)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        cond: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x: shape [B, L, D]
            cond: shape [B, cond_dim] (only needed if use_adaln=True)
        Returns:
            output: shape [B, L, D]
        """
        # 自注意力
        if self.use_adaln:
            x_norm = self.norm1(x, cond)
        else:
            x_norm = self.norm1(x)
        
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # 前馈网络
        if self.use_adaln:
            x_norm = self.norm2(x, cond)
        else:
            x_norm = self.norm2(x)
        
        mlp_out = self.mlp(x_norm)
        x = x + mlp_out
        
        return x


class DiffusionTransformer(nn.Module):
    """
    Diffusion Transformer (DiT)
    使用Transformer架构作为扩散模型的去噪网络
    """
    
    def __init__(
        self,
        data_dim: int = 2048,
        hidden_dim: int = 512,
        num_layers: int = 12,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        time_emb_dim: int = 512,
        num_rows: int = 128,
        row_emb_dim: int = 512,
        condition_dim: int = 512,
        fusion_type: str = "concat",
        dropout: float = 0.1,
        patch_size: int = 16,
        use_adaln: bool = True
    ):
        """
        Args:
            data_dim: 输入数据维度（2048）
            hidden_dim: Transformer隐藏维度
            num_layers: Transformer层数
            num_heads: 注意力头数
            mlp_ratio: MLP隐藏层扩展比例
            time_emb_dim: 时间嵌入维度
            num_rows: 行数（128）
            row_emb_dim: 行嵌入维度
            condition_dim: 外部条件维度（512）
            fusion_type: 条件融合方式
            dropout: dropout率
            patch_size: 将数据分成多少个patch（用于序列化）
            use_adaln: 是否使用自适应层归一化
        """
        super().__init__()
        self.data_dim = data_dim
        self.hidden_dim = hidden_dim
        self.patch_size = patch_size
        self.num_patches = data_dim // patch_size
        self.use_adaln = use_adaln
        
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
        
        # 合并时间和条件嵌入
        cond_emb_dim = time_emb_dim + self.condition_embedding.output_dim
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_emb_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Patch嵌入：将数据分成patches
        self.patch_embed = nn.Linear(patch_size, hidden_dim)
        
        # 位置编码
        self.pos_embed = SinusoidalPositionEmbedding(hidden_dim)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                use_adaln=use_adaln,
                cond_dim=hidden_dim if use_adaln else None
            )
            for _ in range(num_layers)
        ])
        
        # 输出层
        if use_adaln:
            self.final_norm = AdaptiveLayerNorm(hidden_dim, hidden_dim)
        else:
            self.final_norm = nn.LayerNorm(hidden_dim)
        
        self.output_proj = nn.Linear(hidden_dim, patch_size)
        
        # 初始化
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        """初始化权重"""
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
    
    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        将数据分成patches
        Args:
            x: shape [B, D]
        Returns:
            patches: shape [B, num_patches, patch_size]
        """
        B, D = x.shape
        x = x.reshape(B, self.num_patches, self.patch_size)
        return x
    
    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        """
        将patches还原成数据
        Args:
            x: shape [B, num_patches, patch_size]
        Returns:
            data: shape [B, D]
        """
        B, L, P = x.shape
        x = x.reshape(B, L * P)
        return x
    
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
        B = x.shape[0]
        device = x.device
        
        # 获取嵌入
        time_emb = self.time_embedding(time)  # [B, time_emb_dim]
        cond_emb = self.condition_embedding(row_ids, condition)  # [B, cond_emb_dim]
        
        # 合并条件
        combined_cond = torch.cat([time_emb, cond_emb], dim=-1)  # [B, cond_emb_dim]
        cond = self.cond_proj(combined_cond)  # [B, hidden_dim]
        
        # 分patch
        x = self.patchify(x)  # [B, num_patches, patch_size]
        
        # Patch嵌入
        x = self.patch_embed(x)  # [B, num_patches, hidden_dim]
        
        # 添加位置编码
        positions = torch.arange(self.num_patches, device=device).unsqueeze(0).expand(B, -1)
        pos_emb = self.pos_embed(positions)  # [B, num_patches, hidden_dim]
        x = x + pos_emb
        
        # Transformer blocks
        for block in self.blocks:
            if self.use_adaln:
                x = block(x, cond)
            else:
                x = block(x)
        
        # 输出
        if self.use_adaln:
            x = self.final_norm(x, cond)
        else:
            x = self.final_norm(x)
        
        x = self.output_proj(x)  # [B, num_patches, patch_size]
        
        # 还原
        x = self.unpatchify(x)  # [B, 2048]
        
        return x


# 使用示例（在训练脚本中）
"""
# 创建Transformer模型替代UNet
model = DiffusionTransformer(
    data_dim=2048,
    hidden_dim=512,
    num_layers=12,
    num_heads=8,
    mlp_ratio=4.0,
    time_emb_dim=512,
    num_rows=128,
    row_emb_dim=512,
    condition_dim=512,
    fusion_type="concat",
    dropout=0.1,
    patch_size=16,  # 2048/16 = 128 patches
    use_adaln=True
)

# 创建扩散模型（与之前完全相同）
diffusion_model = DiffusionModel(
    model=model,
    num_timesteps=1000,
    beta_start=0.0001,
    beta_end=0.02,
    beta_schedule="linear",
    prediction_type="eps",
    result_dir="results",
    loss_type="l1"
)
"""