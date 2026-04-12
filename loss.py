import torch.nn.functional as F
import torch.nn as nn
import torch

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        F_loss = self.alpha * (1-pt)**self.gamma * BCE_loss

        if self.reduction == 'mean':
            return F_loss.mean()
        elif self.reduction == 'sum':
            return F_loss.sum()
        else:
            return F_loss

class WeightedCrossEntropyLoss(nn.Module):
    def __init__(self, weight=None, reduction='mean'):
        super().__init__()
        self.weight = weight
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: (B, Q, num_classes+1)
        # targets: (B, Q)
        loss = F.cross_entropy(inputs.permute(0, 2, 1), targets, weight=self.weight, reduction=self.reduction)
        return loss

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6, reduction='mean'):
        super().__init__()
        self.smooth = smooth
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Inputs and targets should be (B, Q, H, W) where Q is num_queries
        # Flatten label and prediction tensors
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        intersection = (inputs * targets).sum()
        dice = (2. * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)

        loss = 1 - dice

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss



class MaskFocalLoss(nn.Module):
    def __init__(self, alpha=0.0, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs and targets are expected to be (B, Q, H, W)
        # inputs are logits
        # targets are binary masks (0 or 1)

        inputs = inputs.float() # Ensure float type
        targets = targets.float() # Ensure float type

        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce)

        # For objects (target = 1)
        # For background (target = 0)
        # alpha argument from Detectron2, 0.25 is typical.
        # Here alpha=0 means no weight for foreground, alpha=1 for background.
        # So we use targets to weight alpha, if target = 1, alpha = 0.25, if target = 0, alpha = 0.75.
        alpha_factor = torch.ones_like(bce) * self.alpha
        alpha_factor = torch.where(targets == 1.0, alpha_factor, 1.0 - alpha_factor)

        focal_loss = alpha_factor * (1.0 - pt) ** self.gamma * bce

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
