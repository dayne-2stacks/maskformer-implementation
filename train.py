import argparse
from dataset import PersonDataset
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from torchvision.utils import save_image
from sklearn.model_selection import KFold
import numpy as np
import glob
import re
import math
import os
from model import MaskFormer, build_backbone_and_decoder
from loss import MaskFocalLoss, DiceLoss, WeightedCrossEntropyLoss, FocalLoss


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backbone",
        type=str,
        choices=["swin_t", "resnet18"],
        default="resnet18",
        help="Backbone architecture to use for training.",
    )
    return parser.parse_args()


args = parse_args()
backbone_name = args.backbone

batch_size=64
save_root = "./checkpoints"
min_delta = 0.0

transforms = v2.Compose([
    v2.ToTensor(),
    ])

path_url = './data'

image_urls = glob.glob(f"{path_url}/*_img*")
ids = [re.search(r'\d+', image).group(0) for image in image_urls ]

kf = KFold(n_splits=10, shuffle=True)
print(f"Using backbone: {backbone_name}")

for i, (train_idx, test_idx) in enumerate(kf.split(ids)):
    print(f"Processing split {i+1}/10...")
    ids = np.array(ids)
    train_ids = ids[train_idx]
    test_ids = ids[test_idx]

    print("Loading datasets...")
    train_dataset = PersonDataset(path_url, train_ids, transforms=transforms)
    test_dataset = PersonDataset(path_url, test_ids, split="test", transforms=transforms)

    train_dataloader=DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_dataloader=DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    backbone, pixel_decoder = build_backbone_and_decoder(
        backbone_name=backbone_name,
        conv_dim=128,
        mask_dim=128,
        pretrained=True,
    )

    model=MaskFormer(
            backbone=backbone,
            pixel_decoder=pixel_decoder,
            num_classes=2,
            num_queries=1,
            d_model=128,
            nlayers=2,
            nheads=2,
            num_feature_levels=2
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)


    epochs = 150
    patience = 10
    best_loss = math.inf
    best_epoch = -1
    epochs_no_improve = 0
    split_id = i
    split_save_dir = os.path.join(save_root, f"split_{split_id}")
    best_ckpt_path = os.path.join(split_save_dir, "best.pt")
    metrics_log_path = os.path.join(split_save_dir, "metrics.log")
    os.makedirs(split_save_dir, exist_ok=True)
    if test_dataloader is None or len(test_dataloader) == 0:
        raise RuntimeError("Validation dataloader is required for val-loss-based patience.")

    focal_loss_cls = FocalLoss(alpha=0.25, gamma=2, reduction="mean")
    weighted_ce_loss_cls = WeightedCrossEntropyLoss(
        weight=torch.tensor([1.0, 1.0, 0.1], device=device),
        reduction='mean'
    )
    dice_loss_mask=DiceLoss(reduction="mean")
    focal_loss_mask=MaskFocalLoss(alpha=0.25, gamma=2.0, reduction="mean")

    weight_focal_cls = 1.0
    weight_ce_cls = 2.0
    weight_dice_mask = 5.0
    weight_focal_mask = 2.0

    with open(metrics_log_path, "w") as f:
        f.write("epoch,train_loss,val_loss,train_acc,val_acc,best_val_loss,epochs_no_improve\n")

    def build_targets(pred_masks, pred_logits, images, masks_gt):
        h_feat, w_feat = pred_masks.shape[-2:]
        target_classes = torch.full(
            (images.shape[0], pred_logits.shape[1]),
            fill_value=1,
            dtype=torch.long,
            device=device
        )
        target_masks_resized = F.interpolate(
            masks_gt,
            size=(h_feat, w_feat),
            mode="bilinear",
            align_corners=False
        )
        target_masks_for_queries = target_masks_resized.repeat(1, pred_masks.shape[1], 1, 1)
        return target_classes, target_masks_for_queries

    def compute_train_loss_and_acc(outputs, images, masks_gt):
        pred_logits = outputs["pred_logits"]
        pred_masks = outputs["pred_masks"]
        target_classes, target_masks_for_queries = build_targets(pred_masks, pred_logits, images, masks_gt)
        loss_cls_focal = focal_loss_cls(
            pred_logits.flatten(0, 1),
            F.one_hot(target_classes.flatten(), num_classes=3).float()
        )
        loss_cls_ce = weighted_ce_loss_cls(pred_logits, target_classes)
        loss_mask_dice = dice_loss_mask(torch.sigmoid(pred_masks), target_masks_for_queries)
        loss_mask_focal = focal_loss_mask(pred_masks, target_masks_for_queries)
        loss = (
            weight_focal_cls * loss_cls_focal +
            weight_ce_cls * loss_cls_ce +
            weight_dice_mask * loss_mask_dice +
            weight_focal_mask * loss_mask_focal
        )
        with torch.no_grad():
            pred_binary = (torch.sigmoid(pred_masks) > 0.5).float()
            target_binary = (target_masks_for_queries > 0.5).float()
            acc = (pred_binary == target_binary).float().mean().item()
        return loss, acc

    def compute_val_loss_and_acc(mask_probs, masks_gt):
        if mask_probs.dim() == 3:
            mask_probs = mask_probs.unsqueeze(1)
        masks_gt_resized = F.interpolate(
            masks_gt,
            size=mask_probs.shape[-2:],
            mode="bilinear",
            align_corners=False
        )
        target_masks_for_queries = masks_gt_resized.repeat(1, mask_probs.shape[1], 1, 1)
        loss_mask_dice = dice_loss_mask(mask_probs, target_masks_for_queries)
        loss_mask_focal = focal_loss_mask(torch.logit(mask_probs.clamp(1e-6, 1 - 1e-6)), target_masks_for_queries)
        loss = (weight_dice_mask * loss_mask_dice + weight_focal_mask * loss_mask_focal)
        pred_binary = (mask_probs > 0.5).float()
        target_binary = (target_masks_for_queries > 0.5).float()
        acc = (pred_binary == target_binary).float().mean().item()
        return loss, acc

    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs} - Training...")
        model.train()
        total_loss = 0.0
        total_train_acc = 0.0
        for batch_idx, batch_data in enumerate(train_dataloader):
            images, masks_gt = batch_data
            images= images.to(device)
            masks_gt = masks_gt.to(device)

            optimizer.zero_grad()
            
            outputs= model(images)
            loss, train_acc = compute_train_loss_and_acc(outputs, images, masks_gt)

            # Backward pass and optimization
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_train_acc += train_acc

        train_loss = total_loss / len(train_dataloader)
        train_acc = total_train_acc / len(train_dataloader)

        model.eval()
        val_total_loss = 0.0
        val_total_acc = 0.0
        last_val_image = None
        last_val_pred_mask = None
        last_val_gt_mask = None
        with torch.no_grad():
            for batch_data in test_dataloader:
                images, masks_gt = batch_data
                images = images.to(device)
                masks_gt = masks_gt.to(device)
                mask_probs = model(images)
                val_loss_batch, val_acc_batch = compute_val_loss_and_acc(mask_probs, masks_gt)
                val_total_loss += val_loss_batch.item()
                val_total_acc += val_acc_batch
                last_val_image = images[0].detach().cpu()
                if mask_probs.dim() == 3:
                    last_val_pred_mask = mask_probs[0].unsqueeze(0).detach().cpu()
                else:
                    last_val_pred_mask = mask_probs[0, 0].unsqueeze(0).detach().cpu()
                if masks_gt.dim() == 3:
                    last_val_gt_mask = masks_gt[0].unsqueeze(0).detach().cpu()
                else:
                    last_val_gt_mask = masks_gt[0, 0].unsqueeze(0).detach().cpu()

        val_loss = val_total_loss / len(test_dataloader)
        val_acc = val_total_acc / len(test_dataloader)

        is_val_finite = math.isfinite(val_loss)
        improved = is_val_finite and ((best_loss - val_loss) > min_delta)
        if improved:
            best_loss = val_loss
            best_epoch = epoch + 1
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch + 1,
                    "split_id": split_id,
                    "best_val_loss": best_loss,
                    "backbone_name": backbone_name,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                best_ckpt_path
            )
            if (
                last_val_image is not None and
                last_val_pred_mask is not None and
                last_val_gt_mask is not None
            ):
                save_image(last_val_image.clamp(0, 1), os.path.join(split_save_dir, "best_val_image.png"))
                save_image(last_val_pred_mask.clamp(0, 1), os.path.join(split_save_dir, "best_val_pred_mask.png"))
                save_image(last_val_gt_mask.clamp(0, 1), os.path.join(split_save_dir, "best_val_gt_mask.png"))
            save_msg = f"saved best checkpoint: {best_ckpt_path}"
        else:
            epochs_no_improve += 1
            save_msg = "no checkpoint saved"

        print(
            f"Split {split_id} | Epoch {epoch+1}/{epochs} | "
            f"train_loss: {train_loss:.6f} | val_loss: {val_loss:.6f} | "
            f"train_acc: {train_acc:.6f} | val_acc: {val_acc:.6f} | "
            f"best_val_loss: {best_loss:.6f} | patience: {epochs_no_improve}/{patience} | {save_msg}"
        )

        with open(metrics_log_path, "a") as f:
            f.write(
                f"{epoch+1},{train_loss:.8f},{val_loss:.8f},{train_acc:.8f},{val_acc:.8f},"
                f"{best_loss:.8f},{epochs_no_improve}\n"
            )

        if epochs_no_improve >= patience:
            print(
                f"Early stopping split {split_id} at epoch {epoch+1}. "
                f"Best epoch: {best_epoch}, best_val_loss: {best_loss:.6f}"
            )
            break
