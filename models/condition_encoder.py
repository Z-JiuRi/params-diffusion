# models/condition_encoder.py
"""
条件编码器模块
处理外部条件和位置编码的融合
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class ConditionEncoder(nn.Module):
    """
    外部条件编码器
    将512维外部条件编码为更紧凑的表示
    """
    
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        output_dim: int = 128,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        """
        Args:
            condition: 外部条件，shape: [batch_size, input_dim]
        
        Returns:
            编码后的条件，shape: [batch_size, output_dim]
        """
        return self.encoder(condition)


class ConditionFusion(nn.Module):
    """
    条件融合模块
    融合位置编码和外部条件
    
    支持多种融合方式：
    1. concat: 简单拼接
    2. add: 投影后相加
    3. film: FiLM调制 (Feature-wise Linear Modulation)
    4. cross_attention: 交叉注意力
    """
    
    def __init__(
        self,
        pos_dim: int,
        cond_dim: int,
        output_dim: int,
        fusion_type: str = "concat"
    ):
        super().__init__()
        
        self.pos_dim = pos_dim
        self.cond_dim = cond_dim
        self.output_dim = output_dim
        self.fusion_type = fusion_type
        
        if fusion_type == "concat":
            # 拼接后投影
            self.fusion = nn.Sequential(
                nn.Linear(pos_dim + cond_dim, output_dim),
                nn.LayerNorm(output_dim),
                nn.SiLU(),
                nn.Linear(output_dim, output_dim)
            )
        
        elif fusion_type == "add":
            # 分别投影到相同维度后相加
            self.pos_proj = nn.Linear(pos_dim, output_dim)
            self.cond_proj = nn.Linear(cond_dim, output_dim)
            self.norm = nn.LayerNorm(output_dim)
        
        elif fusion_type == "film":
            # FiLM: 使用条件调制位置编码
            self.pos_proj = nn.Linear(pos_dim, output_dim)
            self.cond_to_scale = nn.Linear(cond_dim, output_dim)
            self.cond_to_shift = nn.Linear(cond_dim, output_dim)
            self.norm = nn.LayerNorm(output_dim)
        
        elif fusion_type == "cross_attention":
            # 交叉注意力
            self.pos_proj = nn.Linear(pos_dim, output_dim)
            self.cond_proj = nn.Linear(cond_dim, output_dim)
            self.attention = nn.MultiheadAttention(
                embed_dim=output_dim,
                num_heads=4,
                dropout=0.1,
                batch_first=True
            )
            self.norm = nn.LayerNorm(output_dim)
        
        elif fusion_type == "gated":
            # 门控融合
            self.pos_proj = nn.Linear(pos_dim, output_dim)
            self.cond_proj = nn.Linear(cond_dim, output_dim)
            self.gate = nn.Sequential(
                nn.Linear(output_dim * 2, output_dim),
                nn.Sigmoid()
            )
            self.norm = nn.LayerNorm(output_dim)
        
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")
    
    def forward(
        self, 
        pos_emb: torch.Tensor, 
        cond_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pos_emb: 位置编码，shape: [batch_size, pos_dim]
            cond_emb: 条件编码，shape: [batch_size, cond_dim]
        
        Returns:
            融合后的条件，shape: [batch_size, output_dim]
        """
        if self.fusion_type == "concat":
            combined = torch.cat([pos_emb, cond_emb], dim=-1)
            return self.fusion(combined)
        
        elif self.fusion_type == "add":
            pos_proj = self.pos_proj(pos_emb)
            cond_proj = self.cond_proj(cond_emb)
            return self.norm(pos_proj + cond_proj)
        
        elif self.fusion_type == "film":
            pos_proj = self.pos_proj(pos_emb)
            scale = self.cond_to_scale(cond_emb)
            shift = self.cond_to_shift(cond_emb)
            return self.norm(pos_proj * (1 + scale) + shift)
        
        elif self.fusion_type == "cross_attention":
            pos_proj = self.pos_proj(pos_emb).unsqueeze(1)  # [B, 1, D]
            cond_proj = self.cond_proj(cond_emb).unsqueeze(1)  # [B, 1, D]
            attn_out, _ = self.attention(pos_proj, cond_proj, cond_proj)
            return self.norm((pos_proj + attn_out).squeeze(1))
        
        elif self.fusion_type == "gated":
            pos_proj = self.pos_proj(pos_emb)
            cond_proj = self.cond_proj(cond_emb)
            gate = self.gate(torch.cat([pos_proj, cond_proj], dim=-1))
            fused = gate * pos_proj + (1 - gate) * cond_proj
            return self.norm(fused)


class ConditionEmbedding(nn.Module):
    """
    完整的条件处理模块
    整合位置编码、条件编码和融合模块
    支持多种融合方式：concat, add, film, cross_attention, gated
    """
    
    def __init__(
        self,
        pos_embedding: nn.Module,
        cond_input_dim: int = 512,
        cond_hidden_dim: int = 256,
        cond_output_dim: int = 128,
        fused_output_dim: int = 192,
        fusion_type: str = "concat",
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.pos_embedding = pos_embedding
        pos_dim = pos_embedding.embed_dim
        
        # 条件编码器
        self.cond_encoder = ConditionEncoder(
            input_dim=cond_input_dim,
            hidden_dim=cond_hidden_dim,
            output_dim=cond_output_dim,
            dropout=dropout
        )
        
        # 融合模块
        self.fusion = ConditionFusion(
            pos_dim=pos_dim,
            cond_dim=cond_output_dim,
            output_dim=fused_output_dim,
            fusion_type=fusion_type
        )
        
        self.output_dim = fused_output_dim
    
    def forward(
        self,
        layer_ids: torch.Tensor,
        row_ids: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            layer_ids: 层索引，shape: [batch_size]
            row_ids: 行索引，shape: [batch_size]
            condition: 外部条件，shape: [batch_size, cond_input_dim]
        
        Returns:
            融合后的条件，shape: [batch_size, fused_output_dim]
        """
        # 位置编码
        pos_emb = self.pos_embedding(layer_ids, row_ids)
        
        # 条件编码
        cond_emb = self.cond_encoder(condition)
        
        # 融合
        fused = self.fusion(pos_emb, cond_emb)
        
        return fused
