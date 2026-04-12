import argparse

from model import MaskFormer, build_backbone_and_decoder
import torch
import torch.nn as nn


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone",
        type=str,
        choices=["swin_t", "resnet18"],
        default="resnet18",
        help="Backbone architecture used by the checkpoint.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./checkpoints/split_0/best.pt",
        help="Path to training checkpoint.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./model.pt",
        help="Path to save the traced TorchScript model.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device used for export. Use cpu to avoid CUDA/driver requirements.",
    )
    return parser.parse_args()


class ExportModel(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model.eval()

    def forward(self, x):
        # Export only inference output to keep the traced signature stable.
        return self.model(x)


if __name__ == "__main__":
    args = parse_args()
    device = torch.device(args.device)

    backbone, pixel_decoder = build_backbone_and_decoder(
        backbone_name=args.backbone,
        conv_dim=128,
        mask_dim=128,
        pretrained=True,
    )

    model = MaskFormer(
        backbone=backbone,
        pixel_decoder=pixel_decoder,
        num_classes=2,
        num_queries=1,
        d_model=128,
        nlayers=2,
        nheads=2,
        num_feature_levels=2,
    )

    checkpoint = torch.load(args.checkpoint, map_location=device)
    if isinstance(checkpoint, dict) and "backbone_name" in checkpoint:
        checkpoint_backbone = checkpoint["backbone_name"]
        if checkpoint_backbone != args.backbone:
            raise RuntimeError(
                f"Backbone mismatch: checkpoint backbone is '{checkpoint_backbone}' "
                f"but --backbone was '{args.backbone}'."
            )
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.to(device).eval()

    export_model = ExportModel(model).to(device).eval()
    dummy_input = torch.randn(1, 3, 436, 600, device=device)
    with torch.no_grad():
        traced_model = torch.jit.trace(
            export_model,
            dummy_input,
            check_trace=False,
            strict=False,
        )
    traced_model.save(args.output)
