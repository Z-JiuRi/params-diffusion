"""
嵌入和条件融合模块
功能：
1. 时间步嵌入：将扩散时间步映射到高维空间
2. 行编号嵌入：将0-127的行编号映射到512维空间
3. 条件融合：将嵌入后的行编号与外部条件向量融合
"""

import torch
import torch.nn as nn
import math
from typing import Optional


class SinusoidalPositionEmbedding(nn.Module):
    """
    正弦位置编码，用于时间步嵌入
    使用Transformer中的位置编码方式
    """
    
    def __init__(self, dim: int):
        """
        Args:
            dim: 嵌入维度
        """
        super().__init__()
        self.dim = dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        Args:
            time: 时间步张量，shape [batch_size]
        
        Returns:
            嵌入向量，shape [batch_size, dim]
        """
        device = time.device
        half_dim = self.dim // 2
        
        # 计算频率
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        
        # 应用正弦和余弦
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)
        
        return embeddings


class TimeEmbedding(nn.Module):
    """
    时间嵌入层，将时间步映射到指定维度
    """
    
    def __init__(self, time_dim: int, emb_dim: int):
        """
        Args:
            time_dim: 时间嵌入的基础维度
            emb_dim: 输出嵌入维度
        """
        super().__init__()
        self.time_emb = SinusoidalPositionEmbedding(time_dim)
        self.mlp = nn.Sequential(
            nn.Linear(time_dim, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim)
        )
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """
        Args:
            time: 时间步，shape [batch_size]
        
        Returns:
            时间嵌入，shape [batch_size, emb_dim]
        """
        time_emb = self.time_emb(time)
        return self.mlp(time_emb)


class RowEmbedding(nn.Module):
    def __init__(self, num_rows: int = 128, emb_dim: int = 512):
        """
        Args:
            num_rows: 行数
            emb_dim: 嵌入维度
        """
        super().__init__()
        self.embedding = nn.Embedding(num_rows, emb_dim)
        
        # 初始化嵌入权重
        nn.init.normal_(self.embedding.weight, mean=0, std=0.02)
    
    def forward(self, row_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            row_ids: 行编号，shape [batch_size]
        
        Returns:
            行嵌入，shape [batch_size, emb_dim]
        """
        return self.embedding(row_ids)


class ConditionFusion(nn.Module):
    """
    条件融合模块，将行编号嵌入与外部条件向量融合
    支持三种融合方式：add, concat, attention
    """
    
    def __init__(
        self,
        row_emb_dim: int = 512,
        condition_dim: int = 512,
        fusion_type: str = "concat",
        output_dim: Optional[int] = None
    ):
        """
        Args:
            row_emb_dim: 行嵌入维度
            condition_dim: 外部条件维度
            fusion_type: 融合方式 ("add", "concat", "attention")
            output_dim: 输出维度（如果为None，根据融合方式自动确定）
        """
        super().__init__()
        self.fusion_type = fusion_type
        
        if fusion_type == "add":
            # 相加融合：要求两个向量维度相同
            assert row_emb_dim == condition_dim, \
                "For 'add' fusion, row_emb_dim must equal condition_dim"
            self.output_dim = row_emb_dim
            self.fusion = None
            
        elif fusion_type == "concat":
            # 拼接融合：输出维度为两者之和
            concat_dim = row_emb_dim + condition_dim
            self.output_dim = output_dim if output_dim else concat_dim
            self.fusion = nn.Sequential(
                nn.Linear(concat_dim, self.output_dim),
                nn.SiLU(),
                nn.Linear(self.output_dim, self.output_dim)
            )
            
        elif fusion_type == "attention":
            # 注意力融合：使用交叉注意力机制
            self.output_dim = output_dim if output_dim else row_emb_dim
            self.query_proj = nn.Linear(row_emb_dim, self.output_dim)
            self.key_proj = nn.Linear(condition_dim, self.output_dim)
            self.value_proj = nn.Linear(condition_dim, self.output_dim)
            self.out_proj = nn.Linear(self.output_dim, self.output_dim)
            self.scale = self.output_dim ** -0.5
            
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")
    
    def forward(
        self,
        row_emb: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            row_emb: 行嵌入，shape [batch_size, row_emb_dim]
            condition: 外部条件，shape [batch_size, condition_dim]
        
        Returns:
            融合后的条件向量，shape [batch_size, output_dim]
        """
        if self.fusion_type == "add":
            # 简单相加
            return row_emb + condition
            
        elif self.fusion_type == "concat":
            # 拼接后通过MLP
            concat = torch.cat([row_emb, condition], dim=-1)
            return self.fusion(concat)
            
        elif self.fusion_type == "attention":
            # 交叉注意力融合
            batch_size = row_emb.shape[0]
            
            # 计算query, key, value
            query = self.query_proj(row_emb).unsqueeze(1)  # [B, 1, D]
            key = self.key_proj(condition).unsqueeze(1)    # [B, 1, D]
            value = self.value_proj(condition).unsqueeze(1)  # [B, 1, D]
            
            # 计算注意力分数
            attn_scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
            attn_weights = torch.softmax(attn_scores, dim=-1)
            
            # 应用注意力
            attn_output = torch.matmul(attn_weights, value).squeeze(1)
            return self.out_proj(attn_output)


class ConditionEmbedding(nn.Module):
    def __init__(
        self,
        num_rows: int = 128,
        row_emb_dim: int = 512,
        condition_dim: int = 512,
        fusion_type: str = "concat",
        output_dim: Optional[int] = None
    ):
        """
        Args:
            num_rows: 行数
            row_emb_dim: 行嵌入维度
            condition_dim: 外部条件维度
            fusion_type: 融合方式
            output_dim: 输出维度
        """
        super().__init__()
        self.row_embedding = RowEmbedding(num_rows, row_emb_dim)
        self.fusion = ConditionFusion(
            row_emb_dim, condition_dim, fusion_type, output_dim
        )
        self.output_dim = self.fusion.output_dim
    
    def forward(
        self,
        row_ids: torch.Tensor,
        condition: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            row_ids: 行编号，shape [batch_size]
            condition: 外部条件，shape [batch_size, condition_dim]
        
        Returns:
            融合后的条件向量，shape [batch_size, output_dim]
        """
        row_emb = self.row_embedding(row_ids)
        return self.fusion(row_emb, condition)
