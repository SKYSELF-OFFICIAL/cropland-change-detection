# -*- coding: utf-8 -*-
"""
A3 Improved: Residual Direction-Disagreement Reliability Fusion

This version keeps the effective A1 main path:
    F_base = Fuse(D, Z12)

Then adds a small reliability-calibrated residual:
    Z12 = G(F1, F2)
    Z21 = G(F2, F1)
    Es = (Z12 + Z21) / 2
    Ed = |Z12 - Z21|
    R = sigmoid(phi(F_base, Es, Ed))
    F = F_base + gamma * Refine(R * Es)

Compared with the previous A3, this version is more conservative:
- It preserves the strong single-direction temporal response Z12.
- It keeps A1-style concat fusion as the main path.
- The residual branch starts small by using gamma=0.10 and gate bias=-2.0.
- It uses the same ImageNet normalization and output-size convention as corrected A1/A2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


class ResNet18Encoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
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
        x = torch.stack([f1, f2], dim=2)
        x = self.conv3d(x)
        x = x.squeeze(2)
        x = self.conv2d(x)
        return x


class BidirectionalTemporalEvidence(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.temporal = Temporal3DBlock(channels)

    def forward(self, f1, f2):
        z12 = self.temporal(f1, f2)
        z21 = self.temporal(f2, f1)

        stable = 0.5 * (z12 + z21)
        disagreement = torch.abs(z12 - z21)

        return z12, z21, stable, disagreement


class BaseFusionBlock(nn.Module):
    """
    A1-style fusion:
        Fuse(D, Z12) = Conv1x1([D, Z12])
    """
    def __init__(self, channels):
        super().__init__()

        self.fuse = nn.Sequential(
            nn.Conv2d(
                channels * 2,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, d, z12):
        x = torch.cat([d, z12], dim=1)
        return self.fuse(x)


class ResidualReliabilityBlock(nn.Module):
    """
    base = Fuse(D, Z12)
    R = sigmoid(phi(base, Es, Ed))
    residual = Refine(R * Es)
    output = base + gamma * residual
    """
    def __init__(self, channels, init_gamma=0.10, gate_bias=-2.0):
        super().__init__()

        hidden = max(channels // 2, 32)

        self.base_fuse = BaseFusionBlock(channels)

        self.gate_conv1 = nn.Sequential(
            nn.Conv2d(
                channels * 3,
                hidden,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )

        self.gate_conv2 = nn.Conv2d(
            hidden,
            channels,
            kernel_size=1,
            bias=True,
        )

        self.residual_refine = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.gamma = nn.Parameter(torch.tensor(float(init_gamma)))
        nn.init.constant_(self.gate_conv2.bias, gate_bias)

    def forward(self, d, z12, stable, disagreement):
        base = self.base_fuse(d, z12)

        gate_input = torch.cat(
            [base, stable, disagreement],
            dim=1,
        )

        reliability = torch.sigmoid(
            self.gate_conv2(
                self.gate_conv1(gate_input)
            )
        )

        residual = self.residual_refine(
            reliability * stable
        )

        fused = base + self.gamma * residual

        return fused, reliability


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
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


class A3_DisagreementReliabilityFusion(nn.Module):
    """
    Improved residual A3.

    At scales 3 and 4:
        z12, z21 = G(f1, f2), G(f2, f1)
        Es = (z12 + z21) / 2
        Ed = |z12 - z21|

        base = Fuse(D, z12)
        F = base + gamma * Refine(R(base, Es, Ed) * Es)
    """

    def __init__(
        self,
        in_channels=6,
        out_channels=1,
        pretrained=True,
        fpn_channels=128,
        normalize_input=True,
        return_aux=False,
    ):
        super().__init__()

        if in_channels != 6:
            raise ValueError("A3 expects 6-channel input: T1 RGB + T2 RGB.")

        self.normalize_input = bool(normalize_input)
        self.return_aux = bool(return_aux)

        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=True,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=True,
        )

        self.encoder = ResNet18Encoder(pretrained=pretrained)

        self.temporal3 = BidirectionalTemporalEvidence(256)
        self.temporal4 = BidirectionalTemporalEvidence(512)

        self.reliable3 = ResidualReliabilityBlock(
            256,
            init_gamma=0.10,
            gate_bias=-2.0,
        )
        self.reliable4 = ResidualReliabilityBlock(
            512,
            init_gamma=0.10,
            gate_bias=-2.0,
        )

        self.decode4 = DecoderBlock(512, 256, 256)
        self.decode3 = DecoderBlock(256, 128, 128)
        self.decode2 = DecoderBlock(128, 64, 64)

        self.decode1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.out = nn.Conv2d(64, out_channels, kernel_size=1)

        # Kept for train.py API consistency.
        self.fpn_channels = fpn_channels

    def _normalize(self, x):
        if not self.normalize_input:
            return x
        return (x - self.imagenet_mean) / self.imagenet_std

    def forward(self, x):
        input_size = x.shape[-2:]

        img1 = x[:, :3]
        img2 = x[:, 3:6]

        img1 = self._normalize(img1)
        img2 = self._normalize(img2)

        f1_1, f1_2, f1_3, f1_4 = self.encoder(img1)
        f2_1, f2_2, f2_3, f2_4 = self.encoder(img2)

        d1 = torch.abs(f1_1 - f2_1)
        d2 = torch.abs(f1_2 - f2_2)
        d3 = torch.abs(f1_3 - f2_3)
        d4 = torch.abs(f1_4 - f2_4)

        z12_3, z21_3, es3, ed3 = self.temporal3(f1_3, f2_3)
        z12_4, z21_4, es4, ed4 = self.temporal4(f1_4, f2_4)

        f3, r3 = self.reliable3(d3, z12_3, es3, ed3)
        f4, r4 = self.reliable4(d4, z12_4, es4, ed4)

        x = self.decode4(f4, f3)
        x = self.decode3(x, d2)
        x = self.decode2(x, d1)
        x = self.decode1(x)

        logits = self.out(x)

        if logits.shape[-2:] != input_size:
            logits = F.interpolate(
                logits,
                size=input_size,
                mode="bilinear",
                align_corners=False,
            )

        if not self.return_aux:
            return logits

        aux = {
            "r3": r3,
            "r4": r4,
            "gamma3": self.reliable3.gamma.detach(),
            "gamma4": self.reliable4.gamma.detach(),
            "es3": es3,
            "es4": es4,
            "ed3": ed3,
            "ed4": ed4,
            "z12_3": z12_3,
            "z21_3": z21_3,
            "z12_4": z12_4,
            "z21_4": z21_4,
        }
        return logits, aux


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = A3_DisagreementReliabilityFusion(
        in_channels=6,
        out_channels=1,
        pretrained=False,
        fpn_channels=128,
        normalize_input=True,
    ).to(device)

    x = torch.randn(2, 6, 512, 512, device=device)

    with torch.no_grad():
        y = model(x)

    params = sum(p.numel() for p in model.parameters())

    print("Device:", device)
    print("Input:", tuple(x.shape))
    print("Output:", tuple(y.shape))
    print("Parameters:", f"{params / 1e6:.3f} M")
    print("Gamma3:", float(model.reliable3.gamma.detach()))
    print("Gamma4:", float(model.reliable4.gamma.detach()))
