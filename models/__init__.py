# models/__init__.py
"""
模型模块初始化
"""

from .pos_embedding import (
    LearnablePositionalEmbedding,
    SinusoidalPositionalEmbedding,
    HybridPositionalEmbedding,
    get_pos_embedding
)

from .condition_encoder import (
    ConditionEncoder,
    ConditionFusion,
    ConditionEmbedding
)

from .unet import (
    UNet,
    get_unet
)

from .ddpm import (
    GaussianDiffusion,
    ConditionalDiffusion,
    get_diffusion
)


def build_model(cfg):
    """
    根据配置构建完整模型
    """
    # 1. 位置编码
    pos_embedding = get_pos_embedding(cfg)
    
    # 2. 条件模块
    condition_module = ConditionEmbedding(
        pos_embedding=      pos_embedding,
        cond_input_dim=     cfg.model.condition.input_dim,
        cond_hidden_dim=    cfg.model.condition.hidden_dim,
        cond_output_dim=    cfg.model.condition.output_dim,
        fused_output_dim=   cfg.model.fused_cond_dim,
        fusion_type=        cfg.model.fusion_type,
        dropout=            cfg.model.unet.dropout
    )
    
    # 3. UNet
    unet = get_unet(cfg)
    
    # 4. 扩散模型
    diffusion_model = get_diffusion(cfg, unet, condition_module)
    
    return diffusion_model


__all__ = [
    'LearnablePositionalEmbedding',
    'SinusoidalPositionalEmbedding', 
    'HybridPositionalEmbedding',
    'get_pos_embedding',
    'ConditionEncoder',
    'ConditionFusion',
    'ConditionEmbedding',
    'UNet',
    'get_unet',
    'GaussianDiffusion',
    'ConditionalDiffusion',
    'get_diffusion',
    'build_model'
]
