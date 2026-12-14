# -*- coding: utf-8 -*-
"""
A5-v2: Stable Residual Difference-Adaptive Direction-Disagreement Fusion

Design goal
-----------
Keep the formal A3-Residual model as the dominant optimization path and add
only one controlled FarmCD-inspired improvement:

- stage1: unchanged A3 absolute difference
- stage2: absolute difference + a lightweight learnable paired-interaction residual
- stage3/4: unchanged A3 bidirectional temporal evidence + disagreement reliability
- decoder: unchanged A3 DecoderBlock chain

This avoids the convergence slowdown observed when the whole A3 decoder was
replaced by a new adaptive decoder.

Stage2 residual:
    D = |F1 - F2|
    I = Conv1x1([F1, F2])
    A = sigmoid(phi([D, I]))
    D2 = D + beta * Refine(A * I)

The explicit difference remains the main path. beta is learnable and starts
small, so the model begins close to formal A3 while still giving the new branch
enough scale to learn.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


class ResNet18Encoder(nn.Module):
    def __init__(self, pretrained: bool = True):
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

        x1 = self.layer1(x)   # 64, 1/4
        x2 = self.layer2(x1)  # 128, 1/8
        x3 = self.layer3(x2)  # 256, 1/16
        x4 = self.layer4(x3)  # 512, 1/32
        return x1, x2, x3, x4


class Temporal3DBlock(nn.Module):
    """Formal A3 temporal block; kept unchanged."""

    def __init__(self, channels: int):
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
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, f1, f2):
        x = torch.stack([f1, f2], dim=2)
        x = self.conv3d(x).squeeze(2)
        return self.conv2d(x)


class BidirectionalTemporalEvidence(nn.Module):
    """Formal A3 bidirectional evidence; kept unchanged."""

    def __init__(self, channels: int):
        super().__init__()
        self.temporal = Temporal3DBlock(channels)

    def forward(self, f1, f2):
        z12 = self.temporal(f1, f2)
        z21 = self.temporal(f2, f1)
        stable = 0.5 * (z12 + z21)
        disagreement = torch.abs(z12 - z21)
        return z12, z21, stable, disagreement


class BaseFusionBlock(nn.Module):
    """Formal A1/A3 main fusion: Fuse(D, Z12)."""

    def __init__(self, channels: int):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, d, z12):
        return self.fuse(torch.cat([d, z12], dim=1))


class ResidualReliabilityBlock(nn.Module):
    """Formal A3 residual reliability block; kept unchanged."""

    def __init__(
        self,
        channels: int,
        init_gamma: float = 0.10,
        gate_bias: float = -2.0,
    ):
        super().__init__()
        hidden = max(channels // 2, 32)

        self.base_fuse = BaseFusionBlock(channels)

        self.gate_conv1 = nn.Sequential(
            nn.Conv2d(channels * 3, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.gate_conv2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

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

        gate_input = torch.cat([base, stable, disagreement], dim=1)
        reliability = torch.sigmoid(
            self.gate_conv2(self.gate_conv1(gate_input))
        )

        residual = self.residual_refine(reliability * stable)
        fused = base + self.gamma * residual
        return fused, reliability


class Stage2DifferenceResidual(nn.Module):
    """
    FarmCD-inspired difference enhancement, but implemented as a residual on
    top of the original A3 stage2 difference.

    D = |F1-F2|
    I = Conv1x1([F1,F2])
    A = sigmoid(phi([D,I]))
    D_ref = D + beta * Refine(A*I)

    The branch is intentionally used only at stage2 (1/8 resolution):
    - stage1 remains a clean explicit difference to avoid overfitting low-level
      appearance/texture variations;
    - stage2 still keeps enough spatial detail while having more semantic content.
    """

    def __init__(
        self,
        channels: int = 128,
        init_beta: float = 0.12,
        gate_bias: float = -0.75,
    ):
        super().__init__()

        hidden = max(channels // 2, 32)

        self.interaction = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.gate_conv1 = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.gate_conv2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=True)

        self.refine = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                groups=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.beta = nn.Parameter(torch.tensor(float(init_beta)))
        nn.init.constant_(self.gate_conv2.bias, gate_bias)

    def forward(self, f1, f2):
        d = torch.abs(f1 - f2)

        interaction = self.interaction(
            torch.cat([f1, f2], dim=1)
        )

        gate_input = torch.cat([d, interaction], dim=1)
        gate = torch.sigmoid(
            self.gate_conv2(
                self.gate_conv1(gate_input)
            )
        )

        residual = self.refine(gate * interaction)
        refined = d + self.beta * residual

        return refined, gate, interaction


class DecoderBlock(nn.Module):
    """Formal A3 decoder; kept unchanged."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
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


class A5_StableResidual(nn.Module):
    """
    A5-v2 stable formulation.

    Relative to formal A3:
      1) stage1 is unchanged: d1 = |F1_1 - F2_1|
      2) stage2 becomes residual difference refinement
      3) stage3/stage4 are unchanged A3
      4) decoder is unchanged A3
    """

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 1,
        pretrained: bool = True,
        fpn_channels: int = 128,
        normalize_input: bool = True,
        return_aux: bool = False,
        stage2_beta: float = 0.12,
        stage2_gate_bias: float = -0.75,
        a3_gamma: float = 0.10,
        a3_gate_bias: float = -2.0,
    ):
        super().__init__()

        if in_channels != 6:
            raise ValueError("A5-v2 expects 6-channel input: T1 RGB + T2 RGB.")

        self.normalize_input = bool(normalize_input)
        self.return_aux = bool(return_aux)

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

        self.encoder = ResNet18Encoder(pretrained=pretrained)

        # Only new A5-v2 component.
        self.stage2_refine = Stage2DifferenceResidual(
            channels=128,
            init_beta=stage2_beta,
            gate_bias=stage2_gate_bias,
        )

        # Formal A3 high-level temporal modeling.
        self.temporal3 = BidirectionalTemporalEvidence(256)
        self.temporal4 = BidirectionalTemporalEvidence(512)

        self.reliable3 = ResidualReliabilityBlock(
            256,
            init_gamma=a3_gamma,
            gate_bias=a3_gate_bias,
        )
        self.reliable4 = ResidualReliabilityBlock(
            512,
            init_gamma=a3_gamma,
            gate_bias=a3_gate_bias,
        )

        # Formal A3 decoder.
        self.decode4 = DecoderBlock(512, 256, 256)
        self.decode3 = DecoderBlock(256, 128, 128)
        self.decode2 = DecoderBlock(128, 64, 64)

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

        self.out = nn.Conv2d(64, out_channels, kernel_size=1)

        # Compatibility with your train API.
        self.fpn_channels = fpn_channels

    def _normalize(self, x):
        if not self.normalize_input:
            return x
        return (x - self.imagenet_mean) / self.imagenet_std

    def forward(self, x):
        input_size = x.shape[-2:]

        img1 = self._normalize(x[:, :3])
        img2 = self._normalize(x[:, 3:6])

        f1_1, f1_2, f1_3, f1_4 = self.encoder(img1)
        f2_1, f2_2, f2_3, f2_4 = self.encoder(img2)

        # Stage1: preserve formal A3.
        d1 = torch.abs(f1_1 - f2_1)

        # Stage2: only new A5-v2 branch.
        d2, stage2_gate, stage2_interaction = self.stage2_refine(
            f1_2,
            f2_2,
        )

        # Stage3/4: preserve formal A3.
        d3 = torch.abs(f1_3 - f2_3)
        d4 = torch.abs(f1_4 - f2_4)

        z12_3, z21_3, es3, ed3 = self.temporal3(f1_3, f2_3)
        z12_4, z21_4, es4, ed4 = self.temporal4(f1_4, f2_4)

        f3, r3 = self.reliable3(
            d3,
            z12_3,
            es3,
            ed3,
        )
        f4, r4 = self.reliable4(
            d4,
            z12_4,
            es4,
            ed4,
        )

        # Preserve formal A3 decoder path exactly.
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
            "stage2_gate": stage2_gate,
            "stage2_interaction": stage2_interaction,
            "r3": r3,
            "r4": r4,

            "beta2": self.stage2_refine.beta.detach(),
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


def build_a5_v2(**kwargs):
    return A5_StableResidual(**kwargs)


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = A5_StableResidual(
        pretrained=False,
        return_aux=True,
    ).to(device)

    x = torch.randn(
        2,
        6,
        128,
        128,
        device=device,
    )

    with torch.no_grad():
        y, aux = model(x)

    params = sum(p.numel() for p in model.parameters())

    print("Device:", device)
    print("Input:", tuple(x.shape))
    print("Output:", tuple(y.shape))
    print("Parameters:", f"{params / 1e6:.3f} M")
    print("Beta2:", float(aux["beta2"]))
    print("Gamma3:", float(aux["gamma3"]))
    print("Gamma4:", float(aux["gamma4"]))
    print("Stage2 gate mean:", float(aux["stage2_gate"].mean()))
    print("R3 mean:", float(aux["r3"].mean()))
    print("R4 mean:", float(aux["r4"].mean()))
