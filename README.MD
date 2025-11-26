# 条件扩散模型 (Conditional Diffusion Model)

本项目实现了用于生成64×2048维参数矩阵的条件扩散模型，支持eps/x/v三种预测模式。

## 项目结构

```
.
├── config.yaml         # 配置文件
├── data_loader.py      # 数据加载和预处理
├── embedding.py        # 嵌入和条件融合模块
├── unet.py             # UNet模型架构
├── diffusion.py        # 扩散过程核心逻辑
├── train.py            # 训练脚本
├── inference.py        # 推理脚本
├── utils.py            # 工具函数
└── README.md           # 说明文档
```

## 功能特性

1. **数据处理**
   - 支持从多个路径加载64×2048维的PyTorch tensor数据
   - 自动拆分为64个2048维行向量
   - 为每个行向量分配0-63的编号
   - 加载512维外部条件向量

2. **模型架构**
   - 1D UNet用于处理2048维向量
   - 时间步嵌入（正弦位置编码）
   - 行编号嵌入（Embedding层）
   - 条件融合（支持add/concat/attention三种方式）
   - 残差连接和GroupNorm

3. **训练功能**
   - 分别训练linear1和linear2两个模型
   - 支持eps/x/v三种预测模式
   - 自动保存最佳模型和定期检查点
   - TensorBoard日志记录
   - 支持断点续训

4. **推理功能**
   - 加载训练好的模型
   - DDIM采样（可配置步数和eta参数）
   - 支持单样本和批量生成
   - 生成完整的64×2048矩阵

## 安装

```bash
# 创建虚拟环境（可选）
conda create -n diffusion python=3.9
conda activate diffusion

# 安装依赖
pip install -r requirements.txt
```

## 使用方法

### 1. 配置

编辑 `config.yaml` 文件，设置数据路径、模型参数和训练配置：

```yaml
data:
  linear1_processed: "/path/to/linear1/processed"
  linear2_processed: "/path/to/linear2/processed"
  conditions: "/path/to/conditions"
  
model:
  hidden_dims: [256, 512, 1024]
  fusion_type: "concat"  # add, concat, attention
  
diffusion:
  num_timesteps: 1000
  prediction_type: "eps"  # eps, x, v
```

### 2. 训练

```bash
# 从头开始训练
python train.py --config config.yaml

# 从检查点继续训练
python train.py \
    --config config.yaml \
    --resume_linear1 checkpoints/linear1/latest.pth \
    --resume_linear2 checkpoints/linear2/latest.pth
```

训练过程中：
- 模型检查点保存在 `checkpoints/` 目录
- TensorBoard日志保存在 `logs/` 目录
- 使用 `tensorboard --logdir logs/` 查看训练曲线

### 3. 推理

```bash
# 生成单个样本
python inference.py \
    --config config.yaml \
    --checkpoint_linear1 checkpoints/linear1/best.pth \
    --checkpoint_linear2 checkpoints/linear2/best.pth \
    --condition /path/to/condition.pth \
    --output_dir ./generated \
    --sampling_steps 100 \
    --eta 0.0

# 批量生成（使用相同条件，不同随机种子）
python inference.py \
    --config config.yaml \
    --checkpoint_linear1 checkpoints/linear1/best.pth \
    --checkpoint_linear2 checkpoints/linear2/best.pth \
    --condition /path/to/condition.pth \
    --output_dir ./generated \
    --num_samples 10 \
    --seed 42
```

### 4. 可视化和分析

```python
from utils import visualize_matrix, compare_distributions, compute_metrics
import torch

# 加载生成的数据
linear1 = torch.load('generated/generated_linear1.pth')
linear2 = torch.load('generated/generated_linear2.pth')

# 可视化矩阵
visualize_matrix(linear1, title="Generated Linear1", save_path="linear1_viz.png")
visualize_matrix(linear2, title="Generated Linear2", save_path="linear2_viz.png")

# 如果有真实数据，比较分布
real_linear1 = torch.load('path/to/real_linear1.pth')
compare_distributions(real_linear1, linear1, save_path="comparison.png")

# 计算指标
metrics = compute_metrics(real_linear1, linear1)
print(metrics)
```

## 三种预测模式

模型支持三种预测模式，通过 `config.yaml` 中的 `prediction_type` 设置：

1. **eps模式**（预测噪声）
   - 模型预测添加的噪声 ε
   - 最常用的模式，训练稳定
   - 原始DDPM使用的方式

2. **x模式**（预测原始数据）
   - 模型直接预测去噪后的数据 x₀
   - 可能收敛更快但不太稳定
   - 需要careful的loss scaling

3. **v模式**（v-prediction）
   - 预测 v = √(ᾱ) * ε - √(1-ᾱ) * x₀
   - 在某些情况下训练更稳定
   - Imagen论文中使用的方式

## 条件融合方式

支持三种条件融合方式，通过 `config.yaml` 中的 `fusion_type` 设置：

1. **add**：简单相加（要求维度相同）
   ```python
   fused = row_emb + condition
   ```

2. **concat**：拼接后通过MLP
   ```python
   fused = MLP(concat(row_emb, condition))
   ```

3. **attention**：交叉注意力机制
   ```python
   fused = CrossAttention(row_emb, condition)
   ```

## 数据格式

### 输入数据
- **参数文件**：`{data_id}_linear1.pth` / `{data_id}_linear2.pth`
  - PyTorch tensor，shape: `[64, 2048]`
  - 存储在指定的processed/raw目录

- **条件文件**：`{data_id}.pth`
  - PyTorch tensor，shape: `[512]`
  - 存储在conditions目录

### 输出数据
- **生成的矩阵**：`generated_{id}_linear1.pth` / `generated_{id}_linear2.pth`
  - PyTorch tensor，shape: `[64, 2048]`
  - 可以直接用于后续处理

## 模型分析

```python
from utils import analyze_model, print_model_analysis
from unet import UNet1D
from diffusion import DiffusionModel

# 创建模型
unet = UNet1D(data_dim=2048, hidden_dims=[256, 512, 1024])
model = DiffusionModel(unet)

# 分析模型
analysis = analyze_model(model)
print_model_analysis(analysis)
```

## 性能优化建议

1. **数据加载**
   - 使用 `num_workers=4` 加速数据加载
   - 启用 `pin_memory=True` 加速GPU传输

2. **训练**
   - 使用混合精度训练（需要PyTorch >= 1.6）
   - 调整batch size以充分利用GPU
   - 使用梯度累积处理大batch size

3. **推理**
   - 减少 `sampling_steps` 加快生成速度
   - 设置 `eta=0` 使用确定性采样
   - 批量生成时使用更大的batch size

## 常见问题

**Q: 训练损失不下降？**
- 检查学习率是否合适
- 尝试不同的预测模式（eps通常最稳定）
- 检查数据是否正确加载和归一化

**Q: 生成的样本质量差？**
- 增加训练epoch数
- 调整模型容量（hidden_dims）
- 尝试不同的条件融合方式
- 增加推理时的采样步数

**Q: 显存不足？**
- 减小batch_size
- 减小模型hidden_dims
- 使用梯度检查点（gradient checkpointing）

## 引用

如果您使用了本代码，请引用相关论文：

```bibtex
@article{ho2020denoising,
  title={Denoising diffusion probabilistic models},
  author={Ho, Jonathan and Jain, Ajay and Abbeel, Pieter},
  journal={NeurIPS},
  year={2020}
}
```

## 许可证

MIT License