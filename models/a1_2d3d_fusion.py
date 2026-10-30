# -*- coding: utf-8 -*-
"""
A1: Siamese 2D + 3D Temporal Fusion

Fair-ablation corrections:
1) ImageNet normalization is configurable and aligned with A0.
2) Output logits are resized to the original input spatial size.
3) The final resize is applied to 1-channel logits rather than 64-channel
   feature maps, reducing GPU memory usage.

A0 -> A1 change:
    add the single-direction 3D temporal branch.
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
        self.layer1 = backbone.layer1   # 64,  1/4
        self.layer2 = backbone.layer2   # 128, 1/8
        self.layer3 = backbone.layer3   # 256, 1/16
        self.layer4 = backbone.layer4   # 512, 1/32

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
        # [B,C,H,W] -> [B,C,2,H,W]
        x = torch.stack([f1, f2], dim=2)

        # [B,C,2,H,W] -> [B,C,1,H,W]
        x = self.conv3d(x)

        # [B,C,1,H,W] -> [B,C,H,W]
        x = x.squeeze(2)

        return self.conv2d(x)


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
# A1 Model
# ============================================================

class A1_Siam_2D3D_Fusion(nn.Module):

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
                "A1 expects 6-channel input: T1 RGB + T2 RGB."
            )

        self.normalize_input = bool(normalize_input)

        # Same ImageNet normalization convention as A0.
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

        self.temporal3 = Temporal3DBlock(256)
        self.temporal4 = Temporal3DBlock(512)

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

        # Kept only for API consistency with train.py.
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

        # 2D absolute difference features.
        d1 = torch.abs(f1_1 - f2_1)
        d2 = torch.abs(f1_2 - f2_2)
        d3 = torch.abs(f1_3 - f2_3)
        d4 = torch.abs(f1_4 - f2_4)

        # Single-direction temporal feature.
        t3 = self.temporal3(f1_3, f2_3)
        t4 = self.temporal4(f1_4, f2_4)

        # Fusion.
        f3 = self.fuse3(d3, t3)
        f4 = self.fuse4(d4, t4)

        # Decoder.
        x = self.decode4(f4, f3)
        x = self.decode3(x, d2)
        x = self.decode2(x, d1)
        x = self.decode1(x)

        # Produce low-resolution logits first, then resize only 1 channel.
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

    model = A1_Siam_2D3D_Fusion(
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
