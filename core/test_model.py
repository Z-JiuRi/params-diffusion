# test_model.py
"""
测试脚本 - 验证模型各组件是否正常工作
"""

import torch
from omegaconf import OmegaConf

from models import (
    LearnablePositionalEmbedding,
    ConditionEncoder,
    ConditionFusion,
    ConditionEmbedding,
    UNet,
    GaussianDiffusion,
    ConditionalDiffusion,
    build_model
)
from utils import load_cfg


def test_pos_embedding():
    """测试位置编码"""
    print("=" * 50)
    print("Testing Position Embedding...")
    
    pos_emb = LearnablePositionalEmbedding(
        num_layers=2,
        num_rows=64,
        embed_dim=64
    )
    
    batch_size = 4
    layer_ids = torch.tensor([0, 0, 1, 1])
    row_ids = torch.tensor([0, 32, 0, 63])
    
    output = pos_emb(layer_ids, row_ids)
    
    print(f"  Input: layer_ids={layer_ids.tolist()}, row_ids={row_ids.tolist()}")
    print(f"  Output shape: {output.shape}")
    print(f"  Expected shape: [{batch_size}, 64]")
    assert output.shape == (batch_size, 64), "Position embedding shape mismatch!"
    print("  ✓ Position Embedding test passed!")


def test_condition_encoder():
    """测试条件编码器"""
    print("=" * 50)
    print("Testing Condition Encoder...")
    
    encoder = ConditionEncoder(
        input_dim=512,
        hidden_dim=256,
        output_dim=128
    )
    
    batch_size = 4
    condition = torch.randn(batch_size, 512)
    
    output = encoder(condition)
    
    print(f"  Input shape: {condition.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Expected shape: [{batch_size}, 128]")
    assert output.shape == (batch_size, 128), "Condition encoder shape mismatch!"
    print("  ✓ Condition Encoder test passed!")


def test_condition_fusion():
    """测试条件融合"""
    print("=" * 50)
    print("Testing Condition Fusion...")
    
    fusion_types = ["concat", "add", "film", "gated"]
    
    for fusion_type in fusion_types:
        fusion = ConditionFusion(
            pos_dim=64,
            cond_dim=128,
            output_dim=192,
            fusion_type=fusion_type
        )
        
        batch_size = 4
        pos_emb = torch.randn(batch_size, 64)
        cond_emb = torch.randn(batch_size, 128)
        
        output = fusion(pos_emb, cond_emb)
        
        print(f"  Fusion type: {fusion_type}")
        print(f"    Output shape: {output.shape}")
        assert output.shape == (batch_size, 192), f"Fusion ({fusion_type}) shape mismatch!"
    
    print("  ✓ Condition Fusion test passed!")


def test_full_condition_module():
    """测试完整条件模块"""
    print("=" * 50)
    print("Testing Full Condition Module...")
    
    pos_emb = LearnablePositionalEmbedding(
        num_layers=2,
        num_rows=64,
        embed_dim=64
    )
    
    cond_module = ConditionEmbedding(
        pos_embedding=pos_emb,
        cond_input_dim=512,
        cond_hidden_dim=256,
        cond_output_dim=128,
        fused_output_dim=192
    )
    
    batch_size = 4
    layer_ids = torch.tensor([0, 0, 1, 1])
    row_ids = torch.tensor([0, 32, 0, 63])
    external_cond = torch.randn(batch_size, 512)
    
    output = cond_module(layer_ids, row_ids, external_cond)
    
    print(f"  Output shape: {output.shape}")
    print(f"  Expected shape: [{batch_size}, 192]")
    assert output.shape == (batch_size, 192), "Full condition module shape mismatch!"
    print("  ✓ Full Condition Module test passed!")


def test_unet():
    """测试UNet"""
    print("=" * 50)
    print("Testing UNet...")
    
    unet = UNet(
        dim=64,
        layer_channels=[64, 128, 256],
        init_ch=1,
        final_ch=1,
        cond_dim=192
    )
    
    batch_size = 4
    x = torch.randn(batch_size, 1, 64)
    time = torch.randint(0, 1000, (batch_size,))
    cond = torch.randn(batch_size, 192)
    
    output = unet(x, time, cond)
    
    print(f"  Input shape: {x.shape}")
    print(f"  Time shape: {time.shape}")
    print(f"  Cond shape: {cond.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Expected shape: [{batch_size}, 1, 64]")
    assert output.shape == x.shape, "UNet output shape mismatch!"
    print("  ✓ UNet test passed!")


def test_diffusion():
    """测试扩散模型"""
    print("=" * 50)
    print("Testing Gaussian Diffusion...")
    
    unet = UNet(
        dim=64,
        layer_channels=[64, 128, 256],
        init_ch=1,
        final_ch=1,
        cond_dim=192
    )
    
    for prediction_type in ["eps", "x", "v"]:
        print(f"  Testing prediction type: {prediction_type}")
        
        diffusion = GaussianDiffusion(
            model=unet,
            timesteps=100,
            prediction_type=prediction_type
        )
        
        batch_size = 4
        x_0 = torch.randn(batch_size, 1, 64)
        cond = torch.randn(batch_size, 192)
        
        # 测试训练
        loss_dict = diffusion(x_0, cond)
        print(f"    Training loss: {loss_dict['loss'].item():.6f}")
        
        # 测试采样
        samples = diffusion.sample(
            batch_size=2,
            cond=cond[:2],
            seq_length=64,
            channels=1
        )
        print(f"    Sample shape: {samples.shape}")
        assert samples.shape == (2, 1, 64), f"Sample shape mismatch for {prediction_type}!"
    
    print("  ✓ Gaussian Diffusion test passed!")


def test_conditional_diffusion():
    """测试条件扩散模型"""
    print("=" * 50)
    print("Testing Conditional Diffusion...")
    
    pos_emb = LearnablePositionalEmbedding(
        num_layers=2,
        num_rows=64,
        embed_dim=64
    )
    
    cond_module = ConditionEmbedding(
        pos_embedding=pos_emb,
        cond_input_dim=512,
        cond_hidden_dim=256,
        cond_output_dim=128,
        fused_output_dim=192
    )
    
    unet = UNet(
        dim=64,
        layer_channels=[64, 128, 256],
        init_ch=1,
        final_ch=1,
        cond_dim=192
    )
    
    model = ConditionalDiffusion(
        unet=unet,
        condition_module=cond_module,
        timesteps=100,
        prediction_type="eps"
    )
    
    batch_size = 4
    x_0 = torch.randn(batch_size, 1, 64)
    layer_ids = torch.tensor([0, 0, 1, 1])
    row_ids = torch.tensor([0, 32, 0, 63])
    external_cond = torch.randn(batch_size, 512)
    
    # 测试训练
    loss_dict = model(x_0, layer_ids, row_ids, external_cond)
    print(f"  Training loss: {loss_dict['loss'].item():.6f}")
    
    # 测试采样
    samples = model.sample(layer_ids[:2], row_ids[:2], external_cond[:2])
    print(f"  Sample shape: {samples.shape}")
    assert samples.shape == (2, 1, 64), "Conditional diffusion sample shape mismatch!"
    
    print("  ✓ Conditional Diffusion test passed!")


def test_build_model():
    """测试从配置构建模型"""
    print("=" * 50)
    print("Testing Build Model from Config...")
    
    # 创建测试配置
    cfg = OmegaConf.create({
        'data': {
            'num_layers': 2,
            'num_rows': 64
        },
        'model': {
            'pos_embedding': {
                'type': 'learnable',
                'embed_dim': 64
            },
            'condition': {
                'input_dim': 512,
                'hidden_dim': 256,
                'output_dim': 128
            },
            'fused_cond_dim': 192,
            'unet': {
                'dim': 64,
                'layer_channels': [64, 128, 256],
                'init_ch': 1,
                'final_ch': 1,
                'self_condition': False,
                'num_res_blocks': 2,
                'attention_resolutions': [16],
                'dropout': 0.1,
                'use_scale_shift_norm': True
            }
        },
        'diffusion': {
            'timesteps': 100,
            'beta_schedule': 'cosine',
            'prediction_type': 'eps',
            'loss_type': 'mse'
        }
    })
    
    model = build_model(cfg)
    
    # 测试
    batch_size = 4
    x_0 = torch.randn(batch_size, 1, 64)
    layer_ids = torch.tensor([0, 0, 1, 1])
    row_ids = torch.tensor([0, 32, 0, 63])
    external_cond = torch.randn(batch_size, 512)
    
    loss_dict = model(x_0, layer_ids, row_ids, external_cond)
    print(f"  Model built successfully!")
    print(f"  Training loss: {loss_dict['loss'].item():.6f}")
    
    # 计算参数量
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {num_params:,}")
    
    print("  ✓ Build Model test passed!")


def main():
    print("=" * 60)
    print(" Running All Tests ")
    print("=" * 60)
    
    test_pos_embedding()
    test_condition_encoder()
    test_condition_fusion()
    test_full_condition_module()
    # test_unet()
    # test_diffusion()
    test_conditional_diffusion()
    test_build_model()
    
    print("=" * 60)
    print(" All Tests Passed! ✓ ")
    print("=" * 60)


if __name__ == "__main__":
    main()
