"""
推理脚本
读取训练好的权重，构建完整模型（含位置编码与条件模块），
根据外部条件生成 linear1 / linear2 的全部 64 行参数并保存。
"""

import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf

from models import build_model
from utils import set_seed, get_device


def parse_args():
    parser = argparse.ArgumentParser(description="Inference to generate linear1/linear2 full parameters")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--external_cond", type=str, default=None, help="Path to external condition .pth file")
    parser.add_argument("--output_dir", type=str, default="./inference_outputs", help="Directory to save outputs")
    parser.add_argument("--use_ddim", action="store_true", help="Use DDIM sampling")
    parser.add_argument("--ddim_steps", type=int, default=50, help="DDIM sampling steps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def load_checkpoint(checkpoint_path: str):
    ckpt = torch.load(checkpoint_path, weights_only=False, map_location="cpu")
    # Train script saves final_model.pt with keys 'model_state_dict' and 'cfg'
    # CheckpointManager saves 'latest.pt' with 'cfg' under 'cfg' too
    cfg_container = ckpt.get("cfg")
    if cfg_container is None:
        raise RuntimeError("Checkpoint missing 'cfg'")
    cfg = OmegaConf.create(cfg_container)
    state_dict = ckpt["model_state_dict"]
    return cfg, state_dict


def build_and_load_model(cfg, state_dict, device: torch.device):
    model = build_model(cfg)
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model


@torch.no_grad()
def generate_params(model, device, external_cond: torch.Tensor, use_ddim: bool, ddim_steps: int):
    # Prepare per-row external condition: [64, 512]
    if external_cond.dim() == 1:
        batch_cond = external_cond.unsqueeze(0).expand(64, -1).to(device)
    else:
        assert external_cond.shape[0] == 64, "external_cond should be [64, 512] or vector [512]"
        batch_cond = external_cond.to(device)

    # Common row ids
    row_ids = torch.arange(64, dtype=torch.long, device=device)

    # linear1 (layer_id=0)
    layer_ids = torch.zeros(64, dtype=torch.long, device=device)
    linear1 = model.sample(
        layer_ids=layer_ids,
        row_ids=row_ids,
        external_cond=batch_cond,
        use_ddim=use_ddim,
        ddim_steps=ddim_steps
    ).squeeze(1)  # [64, 64]

    # linear2 (layer_id=1)
    layer_ids = torch.ones(64, dtype=torch.long, device=device)
    linear2 = model.sample(
        layer_ids=layer_ids,
        row_ids=row_ids,
        external_cond=batch_cond,
        use_ddim=use_ddim,
        ddim_steps=ddim_steps
    ).squeeze(1)  # [64, 64]

    return linear1, linear2


def main():
    args = parse_args()
    set_seed(args.seed)

    # Load checkpoint
    cfg, state_dict = load_checkpoint(args.checkpoint)

    # Device
    device = get_device(cfg)

    # Build model
    model = build_and_load_model(cfg, state_dict, device)

    # Load external condition
    external_cond = torch.load(args.external_cond).to(device)

    # Generate parameters
    with torch.no_grad():
        linear1, linear2 = generate_params(
            model=model,
            device=device,
            external_cond=external_cond,
            use_ddim=args.use_ddim,
            ddim_steps=args.ddim_steps
        )

    # Save
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(linear1.cpu(), out_dir / "linear1.pth")
    torch.save(linear2.cpu(), out_dir / "linear2.pth")
    print(f"Saved linear1 and linear2 to {out_dir}")


if __name__ == "__main__":
    main()

