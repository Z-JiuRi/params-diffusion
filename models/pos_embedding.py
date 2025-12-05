# models/pos_embedding.py
"""
位置编码模块
将 (layer_id, row_index) 编码为固定维度的位置嵌入向量
"""

import math
import torch
import torch.nn as nn
from typing import Optional


class LearnablePositionalEmbedding(nn.Module):
    """
    可学习的位置编码模块
    将 (layer_id, row_index) 映射为固定维度的位置嵌入向量
    """
    
    def __init__(self, num_layers: int, num_rows: int, embed_dim: int):
        """
        Args:
            num_layers: 层数量 (2: linear1, linear2)
            num_rows: 每层最大行数 (64)
            embed_dim: 位置嵌入维度
        """
        super().__init__()
        self.num_layers = num_layers
        self.num_rows = num_rows
        self.embed_dim = embed_dim
        
        # 层嵌入 (layer_id -> 向量)
        self.layer_embedding = nn.Embedding(num_layers, embed_dim // 2)
        
        # 行嵌入 (row_index -> 向量)
        self.row_embedding = nn.Embedding(num_rows, embed_dim // 2)
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        nn.init.normal_(self.layer_embedding.weight, std=0.02)
        nn.init.normal_(self.row_embedding.weight, std=0.02)
        
        for module in self.fusion.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, layer_ids: torch.Tensor, row_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            layer_ids: 层索引，shape: [batch_size]
            row_ids: 行索引，shape: [batch_size]
        
        Returns:
            位置嵌入向量，shape: [batch_size, embed_dim]
        """
        # 获取嵌入
        layer_embed = self.layer_embedding(layer_ids)  # [batch_size, embed_dim//2]
        row_embed = self.row_embedding(row_ids)        # [batch_size, embed_dim//2]
        
        # 拼接
        combined = torch.cat([layer_embed, row_embed], dim=-1)  # [batch_size, embed_dim]
        
        # 融合
        output = self.fusion(combined)
        
        return output


class SinusoidalPositionalEmbedding(nn.Module):
    """
    正弦位置编码模块 (固定，不可学习)
    使用正弦函数将 (layer_id, row_index) 编码为位置向量
    """
    
    def __init__(self, num_layers: int, num_rows: int, embed_dim: int):
        super().__init__()
        self.num_layers = num_layers
        self.num_rows = num_rows
        self.embed_dim = embed_dim
        
        # 预计算位置编码表
        self.register_buffer('pe_table', self._build_pe_table())
        
        # 可选的投影层
        self.proj = nn.Linear(embed_dim, embed_dim)
    
    def _build_pe_table(self) -> torch.Tensor:
        """构建位置编码表"""
        pe = torch.zeros(self.num_layers, self.num_rows, self.embed_dim)
        
        for layer_id in range(self.num_layers):
            for row_idx in range(self.num_rows):
                # 组合位置: 将layer_id和row_idx组合成单一位置
                position = layer_id * self.num_rows + row_idx
                
                for i in range(0, self.embed_dim, 2):
                    div_term = math.exp(i * (-math.log(10000.0) / self.embed_dim))
                    pe[layer_id, row_idx, i] = math.sin(position * div_term)
                    if i + 1 < self.embed_dim:
                        pe[layer_id, row_idx, i + 1] = math.cos(position * div_term)
        
        return pe
    
    def forward(self, layer_ids: torch.Tensor, row_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            layer_ids: 层索引，shape: [batch_size]
            row_ids: 行索引，shape: [batch_size]
        
        Returns:
            位置嵌入向量，shape: [batch_size, embed_dim]
        """
        # 查表获取位置编码
        embeddings = self.pe_table[layer_ids, row_ids]  # [batch_size, embed_dim]
        
        # 投影
        embeddings = self.proj(embeddings)
        
        return embeddings


class HybridPositionalEmbedding(nn.Module):
    """
    混合位置编码：结合可学习和正弦编码
    """
    
    def __init__(self, num_layers: int, num_rows: int, embed_dim: int):
        super().__init__()
        self.num_layers = num_layers
        self.num_rows = num_rows
        self.embed_dim = embed_dim
        
        half_dim = embed_dim // 2
        
        # 可学习部分
        self.learnable = LearnablePositionalEmbedding(num_layers, num_rows, half_dim)
        
        # 正弦部分
        self.sinusoidal = SinusoidalPositionalEmbedding(num_layers, num_rows, half_dim)
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU()
        )
    
    def forward(self, layer_ids: torch.Tensor, row_ids: torch.Tensor) -> torch.Tensor:
        learnable_emb = self.learnable(layer_ids, row_ids)
        sinusoidal_emb = self.sinusoidal(layer_ids, row_ids)
        
        combined = torch.cat([learnable_emb, sinusoidal_emb], dim=-1)
        return self.fusion(combined)


def get_pos_embedding(config) -> nn.Module:
    """
    根据配置获取位置编码模块
    """
    pos_config = config.model.pos_embedding
    num_layers = config.data.num_layers
    num_rows = config.data.num_rows
    embed_dim = pos_config.embed_dim
    
    if pos_config.type == "learnable":
        return LearnablePositionalEmbedding(num_layers, num_rows, embed_dim)
    elif pos_config.type == "sinusoidal":
        return SinusoidalPositionalEmbedding(num_layers, num_rows, embed_dim)
    elif pos_config.type == "hybrid":
        return HybridPositionalEmbedding(num_layers, num_rows, embed_dim)
    else:
        raise ValueError(f"Unknown position embedding type: {pos_config.type}")
