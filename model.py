import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models.swin_transformer import Swin_T_Weights, swin_t


class SwinBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = swin_t(weights=weights)
        self.backbone.head = nn.Identity()

    def forward(self, x):
        features = {}

        x = self.backbone.features[0](x)
        x = self.backbone.features[1](x)
        features["stage1"] = x.permute(0, 3, 1, 2).contiguous()

        x = self.backbone.features[2](x)
        x = self.backbone.features[3](x)
        features["stage2"] = x.permute(0, 3, 1, 2).contiguous()

        x = self.backbone.features[4](x)
        x = self.backbone.features[5](x)
        features["stage3"] = x.permute(0, 3, 1, 2).contiguous()

        x = self.backbone.features[6](x)
        x = self.backbone.features[7](x)
        features["stage4"] = x.permute(0, 3, 1, 2).contiguous()

        return features


class ResNetBackbone(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)

    def forward(self, x):
        features = {}

        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        # features["stage1"] = x

        x = self.backbone.layer2(x)
        features["stage2"] = x

        x = self.backbone.layer3(x)
        features["stage3"] = x

        x = self.backbone.layer4(x)
        # features["stage4"] = x

        return features


class FPNPixelDecoder(nn.Module):
    def __init__(self, in_channels, conv_dim=256, mask_dim=256):
        super().__init__()
        # if len(in_channels) != 4:
        #     raise ValueError(f"Expected 4 feature levels, got {len(in_channels)}")

        self.lateral = nn.ModuleList([nn.Conv2d(c, conv_dim, 1) for c in in_channels])
        self.output = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(conv_dim, conv_dim, 3, padding=1),
                    nn.GroupNorm(32, conv_dim),
                    nn.ReLU(inplace=True),
                )
                for _ in in_channels
            ]
        )
        self.mask_proj = nn.Conv2d(conv_dim, mask_dim, 1)

    def forward(self, feats):
        # names = ["stage1", "stage2", "stage3", "stage4"]
        names = ["stage2", "stage3" ]
        feats_list = [feats[n] for n in names]

        results = [None] * len(feats_list)
        prev = None

        for i in reversed(range(len(feats_list))):
            lat = self.lateral[i](feats_list[i])
            if prev is None:
                y = lat
            else:
                y = lat + F.interpolate(prev, size=lat.shape[-2:], mode="nearest")
            y = self.output[i](y)
            results[i] = y
            prev = y

        mask_features = self.mask_proj(results[0])
        return mask_features, results


class SwinFPNPixelDecoder(FPNPixelDecoder):
    def __init__(self, conv_dim=256, mask_dim=256):
        super().__init__(in_channels=[96, 192, 384, 768], conv_dim=conv_dim, mask_dim=mask_dim)


def build_backbone_and_decoder(backbone_name, conv_dim=256, mask_dim=256, pretrained=True):
    if backbone_name == "swin_t":
        backbone = SwinBackbone(pretrained=pretrained)
        in_channels = [96, 192, 384, 768]
    elif backbone_name == "resnet18":
        backbone = ResNetBackbone(pretrained=pretrained)
        # in_channels = [64, 128, 256, 512]
        in_channels = [128, 256]
    else:
        raise ValueError(f"Unsupported backbone '{backbone_name}'. Expected one of: ['swin_t', 'resnet18']")

    pixel_decoder = FPNPixelDecoder(in_channels=in_channels, conv_dim=conv_dim, mask_dim=mask_dim)
    return backbone, pixel_decoder


class PositionEmbeddingSine2D(nn.Module):
    def __init__(self, num_pos_feats=128, temperature=10000, normalize=True, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = scale if scale is not None else 2 * math.pi

    @torch.no_grad()
    def forward(self, x):
        b, _, h, w = x.shape
        device = x.device

        y_embed = torch.arange(h, device=device, dtype=torch.float32).unsqueeze(1).repeat(1, w)
        x_embed = torch.arange(w, device=device, dtype=torch.float32).unsqueeze(0).repeat(h, 1)
        y_embed = y_embed.unsqueeze(0).repeat(b, 1, 1)
        x_embed = x_embed.unsqueeze(0).repeat(b, 1, 1)

        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (h - 1 + eps) * self.scale
            x_embed = x_embed / (w - 1 + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, device=device, dtype=torch.float32)
        dim_t = self.temperature ** (
            2 * torch.div(dim_t, 2, rounding_mode="floor") / self.num_pos_feats
        )

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t

        pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=4).flatten(3)

        pos = torch.cat((pos_y, pos_x), dim=3)
        return pos.permute(0, 3, 1, 2).contiguous()


def flatten_hw(x):
    return x.flatten(2).transpose(1, 2).contiguous()


class QueryEmbedding(nn.Module):
    def __init__(self, num_queries=1, d_model=256):
        super().__init__()
        self.num_queries = num_queries
        self.d_model = d_model
        self.query_pos = nn.Embedding(num_queries, d_model)

    def forward(self, batch_size, device):
        query_content = torch.zeros(batch_size, self.num_queries, self.d_model, device=device)
        query_pos = self.query_pos.weight.unsqueeze(0).repeat(batch_size, 1, 1)
        return query_content, query_pos


class MaskFormerDecoder(nn.Module):
    def __init__(self, d_model=256, num_layers=6, num_heads=8, dim_feedforward=2048, dropout=0.1):
        super().__init__()
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers)

    def forward(self, tgt, memory, query_pos, memory_pos):
        return self.decoder(tgt=tgt + query_pos, memory=memory + memory_pos)


class MaskFormerHead(nn.Module):
    def __init__(self, d_model=256, num_classes=150):
        super().__init__()
        self.class_embed = nn.Linear(d_model, num_classes + 1)
        self.mask_embed = nn.Linear(d_model, d_model)

    def forward(self, decoder_output):
        class_logits = self.class_embed(decoder_output)
        mask_embeddings = self.mask_embed(decoder_output)
        return class_logits, mask_embeddings


class MaskFormer(nn.Module):
    def __init__(
        self,
        backbone,
        pixel_decoder,
        num_classes=150,
        num_queries=100,
        d_model=256,
        nheads=8,
        nlayers=6,
        num_feature_levels=4,
        eval_output_size=(436, 600),
    ):
        super().__init__()
        self.backbone = backbone
        self.pixel_decoder = pixel_decoder

        self.pos2d = PositionEmbeddingSine2D(num_pos_feats=torch.div(d_model, 2, rounding_mode='floor'))
        self.query_embed = QueryEmbedding(num_queries=num_queries, d_model=d_model)
        self.transformer_decoder = MaskFormerDecoder(d_model=d_model, num_layers=nlayers, num_heads=nheads)
        self.head = MaskFormerHead(d_model=d_model, num_classes=num_classes)
        self.level_embed = nn.Embedding(num_feature_levels, d_model)
        self.eval_output_size = eval_output_size

    def forward(self, x):
        feats = self.backbone(x)
        mask_features, multi_scale = self.pixel_decoder(feats)

        b = x.shape[0]
        device = x.device

        mem_list = []
        mempos_list = []
        for lvl, feat in enumerate(multi_scale):
            pos = self.pos2d(feat) + self.level_embed.weight[lvl][None, :, None, None]
            mem_list.append(flatten_hw(feat))
            mempos_list.append(flatten_hw(pos))

        memory = torch.cat(mem_list, dim=1)
        memory_pos = torch.cat(mempos_list, dim=1)

        tgt, query_pos = self.query_embed(b, device=device)
        dec_out = self.transformer_decoder(tgt=tgt, memory=memory, query_pos=query_pos, memory_pos=memory_pos)
        class_logits, mask_embeddings = self.head(dec_out)

        mask_logits = torch.einsum("bqc,bchw->bqhw", mask_embeddings, mask_features)

        if self.training:
            return {
                "pred_logits": class_logits,
                "pred_masks": mask_logits,
            }

        output_size = self.eval_output_size if self.eval_output_size is not None else x.shape[-2:]
        mask_logits = F.interpolate(mask_logits, size=output_size, mode="bilinear", align_corners=False)
        return torch.sigmoid(mask_logits)
