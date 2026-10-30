# -*- coding: utf-8 -*-
"""
A2: Bidirectional Temporal Fusion

Fair-ablation design:
A0:
    2D Siamese baseline

A1:
    + single-direction 3D temporal branch

A2:
    + shared-weight forward/reverse temporal evidence
      z12 = G(F1, F2)
      z21 = G(F2, F1)
      stable = (z12 + z21) / 2

A2 intentionally does NOT use disagreement/reliability yet.
That is reserved for A3 so the ablation remains interpretable.

This corrected version also matches A0/A1 preprocessing and output size:
- configurable ImageNet normalization
- logits resized to original input spatial size
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


# ============================================================
# ResNet18 Encoder
# ============================================================

class ResNet18Encoder(nn.Module):

    def __init__(self, pretrained=True):
        super().__init__()

        weights = (
            ResNet18_Weights.IMAGENET1K_V1
            if pretrained
            else None
        )
        backbone = resnet18(weights=weights)

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
        )

        self.pool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(self, x):
        x = self.stem(x)
        x = self.pool(x)

        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        return x1, x2, x3, x4


# ============================================================
# Temporal 3D Block
# ============================================================

class Temporal3DBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv3d = nn.Sequential(
            nn.Conv3d(
                channels,
                channels,
                kernel_size=(2, 3, 3),
                padding=(0, 1, 1),
                bias=False,
            ),
            nn.BatchNorm3d(channels),
            nn.ReLU(inplace=True),
        )

        self.conv2d = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, f1, f2):
        x = torch.stack(
            [f1, f2],
            dim=2,
        )

        x = self.conv3d(x)
        x = x.squeeze(2)
        x = self.conv2d(x)

        return x


# ============================================================
# Shared-weight bidirectional temporal block
# ============================================================

class BidirectionalTemporalBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        # Same temporal encoder G is reused in both directions.
        self.temporal = Temporal3DBlock(
            channels
        )

    def forward(self, f1, f2):
        z12 = self.temporal(
            f1,
            f2,
        )

        z21 = self.temporal(
            f2,
            f1,
        )

        stable = 0.5 * (
            z12 + z21
        )

        return stable, z12, z21


# ============================================================
# Fusion Block
# ============================================================

class FusionBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                channels * 2,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, d, t):
        return self.conv(
            torch.cat([d, t], dim=1)
        )


# ============================================================
# Decoder
# ============================================================

class DecoderBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        skip_channels,
        out_channels,
    ):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels + skip_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ============================================================
# A2 Model
# ============================================================

class A2_BidirectionalTemporalFusion(nn.Module):

    def __init__(
        self,
        in_channels=6,
        out_channels=1,
        pretrained=True,
        fpn_channels=128,
        normalize_input=True,
    ):
        super().__init__()

        if in_channels != 6:
            raise ValueError(
                "A2 expects 6-channel input: T1 RGB + T2 RGB."
            )

        self.normalize_input = bool(
            normalize_input
        )

        self.register_buffer(
            "imagenet_mean",
            torch.tensor(
                [0.485, 0.456, 0.406],
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
            persistent=True,
        )

        self.register_buffer(
            "imagenet_std",
            torch.tensor(
                [0.229, 0.224, 0.225],
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
            persistent=True,
        )

        self.encoder = ResNet18Encoder(
            pretrained=pretrained
        )

        self.temporal3 = BidirectionalTemporalBlock(
            256
        )
        self.temporal4 = BidirectionalTemporalBlock(
            512
        )

        self.fuse3 = FusionBlock(256)
        self.fuse4 = FusionBlock(512)

        self.decode4 = DecoderBlock(
            512,
            256,
            256,
        )

        self.decode3 = DecoderBlock(
            256,
            128,
            128,
        )

        self.decode2 = DecoderBlock(
            128,
            64,
            64,
        )

        self.decode1 = nn.Sequential(
            nn.Conv2d(
                64,
                64,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.out = nn.Conv2d(
            64,
            out_channels,
            kernel_size=1,
        )

        self.fpn_channels = fpn_channels

    def _normalize(self, x):
        if not self.normalize_input:
            return x

        return (
            (x - self.imagenet_mean)
            / self.imagenet_std
        )

    def forward(self, x):
        input_size = x.shape[-2:]

        img1 = x[:, :3]
        img2 = x[:, 3:6]

        img1 = self._normalize(img1)
        img2 = self._normalize(img2)

        f1_1, f1_2, f1_3, f1_4 = self.encoder(img1)
        f2_1, f2_2, f2_3, f2_4 = self.encoder(img2)

        # 2D absolute difference branch.
        d1 = torch.abs(f1_1 - f2_1)
        d2 = torch.abs(f1_2 - f2_2)
        d3 = torch.abs(f1_3 - f2_3)
        d4 = torch.abs(f1_4 - f2_4)

        # A2: forward/reverse temporal evidence.
        t3_stable, _, _ = self.temporal3(
            f1_3,
            f2_3,
        )

        t4_stable, _, _ = self.temporal4(
            f1_4,
            f2_4,
        )

        # Keep A1 fusion form unchanged.
        f3 = self.fuse3(
            d3,
            t3_stable,
        )

        f4 = self.fuse4(
            d4,
            t4_stable,
        )

        x = self.decode4(
            f4,
            f3,
        )

        x = self.decode3(
            x,
            d2,
        )

        x = self.decode2(
            x,
            d1,
        )

        x = self.decode1(x)

        logits = self.out(x)

        if logits.shape[-2:] != input_size:
            logits = F.interpolate(
                logits,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )

        return logits


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = A2_BidirectionalTemporalFusion(
        pretrained=False,
        normalize_input=True,
    ).to(device)

    x = torch.randn(
        2,
        6,
        512,
        512,
        device=device,
    )

    with torch.no_grad():
        y = model(x)

    print("Device:", device)
    print("Input:", tuple(x.shape))
    print("Output:", tuple(y.shape))
    print(
        "Parameters:",
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.3f} M",
    )
