"""DBEMNet: A DINOv3-Based Boundary-Enhanced Multitask Network for Agricultural Parcel Delineation.

Implements the DBEMNet architecture (31,515,384 trainable parameters = 31.515 M, 17.321 G FLOPs at
256x256 input) described in Manuscript Section 2.2 (Equations 1-9) and Table 10:
  - DINOv3-pretrained ConvNeXt-Tiny hierarchical encoder
  - Multi-scale progressive semantic decoder
  - Feature Edge Extraction Module (FEEM)
  - Boundary-Guided Fusion Module (BGFM)
  - Feature refinement and three task-specific output heads (mask, boundary, signed distance)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CBAM(nn.Module):
    """Convolutional Block Attention Module (channel + spatial attention)."""

    def __init__(self, channel: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        hidden = max(1, channel // reduction)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channel, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channel, 1, bias=False),
        )
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        max_out = self.mlp(self.max_pool(x))
        avg_out = self.mlp(self.avg_pool(x))
        channel_out = self.sigmoid(max_out + avg_out)
        x = channel_out * x

        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        return spatial_out * x


class Conv(nn.Module):
    """Basic Conv2d + BatchNorm2d + ReLU block."""

    def __init__(
        self,
        inp_dim: int,
        out_dim: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 1,
        dilation: int = 1,
        bn: bool = True,
        relu: bool = True,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            inp_dim, out_dim, kernel_size, stride, padding, dilation=dilation, bias=not bn
        )
        self.bn = nn.BatchNorm2d(out_dim) if bn else None
        self.relu = nn.ReLU(inplace=True) if relu else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class SimpleConvBlock(nn.Module):
    """3x3 Conv2d + BatchNorm2d + ReLU refinement block."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DepthwiseSeparableConv(nn.Module):
    """3x3 depthwise + 1x1 pointwise separable convolution with BN and ReLU."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FullResolutionEdgeStem(nn.Module):
    """Two-layer stride-1 full-resolution convolutional stem in FEEM (Equation 4)."""

    def __init__(self, out_channels: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class ProgressiveUpBlock(nn.Module):
    """2x transposed convolution upsampling + 3x3 refinement block (Equation 3)."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv = SimpleConvBlock(out_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.up(x))


class BoundaryGuidedModule(nn.Module):
    """Boundary-Guided Fusion Module (BGFM, Equations 5-7).

    Both spatial and channel gates operate on the 64-channel joint boundary-semantic context Z,
    injecting gated boundary cues via an unconstrained learnable residual scalar alpha (init 0.1).
    """

    def __init__(self, in_channel1: int, in_channel2: int, out_channel: int):
        super().__init__()
        gate_channels = max(8, out_channel // 4)

        self.edge_proj = Conv(in_channel1, out_channel, kernel_size=3, padding=1)
        self.semantic_proj = Conv(in_channel2, out_channel, kernel_size=1, padding=0)
        self.fusion = Conv(out_channel * 2, out_channel, kernel_size=3, padding=1)
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(out_channel, gate_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(gate_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(gate_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channel, gate_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(gate_channels, out_channel, kernel_size=1),
            nn.Sigmoid(),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, edge: torch.Tensor, semantic: torch.Tensor) -> torch.Tensor:
        if edge.shape[-2:] != semantic.shape[-2:]:
            edge = F.interpolate(edge, size=semantic.shape[-2:], mode="bilinear", align_corners=False)

        edge = self.edge_proj(edge)
        semantic = self.semantic_proj(semantic)
        boundary_context = self.fusion(torch.cat([semantic, edge], dim=1))
        gate = self.spatial_gate(boundary_context) * self.channel_gate(boundary_context)
        return semantic + self.res_scale * gate * boundary_context


class DBEMNet(nn.Module):
    """DBEMNet multi-task network for agricultural parcel delineation (Equations 1-9).

    Outputs:
        `[mask_logits, boundary_log_probs, signed_distance_pred]` at full `(H, W)` resolution:
          - `mask_logits`:          `(B, 1, H, W)` foreground parcel logits (apply `sigmoid`)
          - `boundary_log_probs`:   `(B, 2, H, W)` 2-class boundary `log_softmax`
          - `signed_distance_pred`: `(B, 1, H, W)` normalized signed Euclidean distance map
    """

    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int = 2,
        embed_dim: int = 768,
        drop_rate: float = 0.3,
        backbone_channels: list[int] | None = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.drop = nn.Dropout2d(drop_rate)

        if backbone_channels is None:
            backbone_channels = getattr(backbone, "embed_dims", None)
        if backbone_channels is None:
            backbone_channels = [embed_dim, embed_dim, embed_dim, embed_dim]
        if len(backbone_channels) != 4:
            raise ValueError(f"Expected 4 backbone stage channel dimensions, got {backbone_channels}")
        self.backbone_channels = list(backbone_channels)

        self.edge_stem = FullResolutionEdgeStem(out_channels=32)

        self.proj1 = Conv(self.backbone_channels[0], 64, kernel_size=1, padding=0)
        self.proj2 = Conv(self.backbone_channels[1], 128, kernel_size=1, padding=0)
        self.proj3 = Conv(self.backbone_channels[2], 256, kernel_size=1, padding=0)
        self.proj4 = Conv(self.backbone_channels[3], 512, kernel_size=1, padding=0)

        self.up4_to_3 = ProgressiveUpBlock(512, 256)
        self.fuse3 = SimpleConvBlock(256 + 256, 256)

        self.up3_to_2 = ProgressiveUpBlock(256, 128)
        self.fuse2 = SimpleConvBlock(128 + 128, 128)

        self.up2_to_1 = ProgressiveUpBlock(128, 64)
        self.fuse1 = SimpleConvBlock(64 + 64, 64)

        self.boundary2 = BoundaryGuidedModule(in_channel1=32, in_channel2=64, out_channel=64)

        self.p1_edge_proj = Conv(64, 16, kernel_size=1, padding=0)
        self.edge_attention = CBAM(32 + 16)
        self.edge_conv = DepthwiseSeparableConv(48, 32)

        self.final_fusion = SimpleConvBlock(64, 64)
        self.semantic_full_proj = Conv(64, 32, kernel_size=1, padding=0)
        self.mask_refine = DepthwiseSeparableConv(32, 32)

        self.edge_feature = nn.Conv2d(32, num_classes, 1)
        self.out_feature = nn.Conv2d(32, 1, 1)
        self.dis_feature = nn.Conv2d(32, 1, 1)

    def _to_feature_map(self, feature: torch.Tensor, h: int, w: int) -> torch.Tensor:
        if isinstance(feature, (tuple, list)):
            feature = feature[0]
        if feature.ndim == 4:
            return feature
        if feature.ndim != 3:
            raise ValueError(f"Unsupported backbone feature shape: {tuple(feature.shape)}")

        b, n, c = feature.shape
        patch_size = getattr(self.backbone, "patch_size", 16)
        map_h, map_w = h // patch_size, w // patch_size
        if map_h * map_w != n:
            side = int(n ** 0.5)
            if side * side != n:
                raise ValueError(f"Cannot reshape token sequence of length {n} into a 2D map.")
            map_h = map_w = side
        return feature.permute(0, 2, 1).reshape(b, c, map_h, map_w).contiguous()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        h, w = x.shape[-2:]
        edge_feat = self.edge_stem(x)

        features = self.backbone.get_intermediate_layers(x, n=[2, 5, 8, 11])
        if len(features) != 4:
            raise RuntimeError(f"Expected 4 multi-scale backbone features, got {len(features)}")

        f1 = self._to_feature_map(features[0], h, w)
        f2 = self._to_feature_map(features[1], h, w)
        f3 = self._to_feature_map(features[2], h, w)
        f4 = self._to_feature_map(features[3], h, w)

        p1 = F.interpolate(self.proj1(f1), size=(h // 4, w // 4), mode="bilinear", align_corners=False)
        p2 = F.interpolate(self.proj2(f2), size=(h // 8, w // 8), mode="bilinear", align_corners=False)
        p3 = F.interpolate(self.proj3(f3), size=(h // 16, w // 16), mode="bilinear", align_corners=False)
        p4 = F.interpolate(self.proj4(f4), size=(h // 32, w // 32), mode="bilinear", align_corners=False)

        p1, p2, p3, p4 = self.drop(p1), self.drop(p2), self.drop(p3), self.drop(p4)

        d3 = self.fuse3(torch.cat([self.up4_to_3(p4), p3], dim=1))
        d2 = self.fuse2(torch.cat([self.up3_to_2(d3), p2], dim=1))
        d1 = self.fuse1(torch.cat([self.up2_to_1(d2), p1], dim=1))

        p1_edge = self.p1_edge_proj(p1)
        p1_full = F.interpolate(p1_edge, size=(h, w), mode="bilinear", align_corners=False)

        edge_full = torch.cat([edge_feat, p1_full], dim=1)
        edge_full = self.edge_attention(edge_full)
        edge_full = self.edge_conv(edge_full)
        edge_out = F.log_softmax(self.edge_feature(edge_full), dim=1)

        edge4 = F.interpolate(edge_full, size=d1.shape[-2:], mode="area")
        bg1 = self.boundary2(edge4, d1)

        out4 = self.final_fusion(bg1)
        out_full = F.interpolate(out4, size=(h, w), mode="bilinear", align_corners=False)
        semantic_full = self.semantic_full_proj(out_full)
        out = self.mask_refine(semantic_full)

        mask_out = self.out_feature(out)
        dis_out = self.dis_feature(out)
        return [mask_out, edge_out, dis_out]


DINOv3HBGNet = DBEMNet
