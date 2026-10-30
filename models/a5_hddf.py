# -*- coding: utf-8 -*-
"""
A5-HDDF: Hierarchical Difference-Adaptive Direction-Disagreement Fusion

Built directly on the user's formal A3-Residual model.

A3 high-level temporal path is preserved:
    Z12 = G(F1, F2)
    Z21 = G(F2, F1)
    Es  = (Z12 + Z21) / 2
    Ed  = |Z12 - Z21|
    R   = sigmoid(phi(F_base, Es, Ed))
    F   = F_base + gamma * Refine(R * Es)

A5 adds two lightweight ideas inspired by the strengths of farmland CD models:

1) DPDR (Dual-Path Difference Refinement) at stage1/stage2:
       D = |F1 - F2|
       I = Conv([F1, F2])
       G = sigmoid(Conv([D, I]))
       D_ref = D + beta * Refine(G * I)

   Explicit difference is kept as the main path; paired bi-temporal interaction is
   injected only as a small learnable residual.

2) ACFD (Adaptive Cross-scale Fusion Decoder):
   Instead of unconditional concat(low, up(high)), the decoder learns a channel-wise
   balance between local/detail evidence and high-level semantic evidence.

The design keeps:
- Shared ImageNet-pretrained ResNet18 encoder
- A3 bidirectional 3D temporal evidence at stages 3 and 4
- A3 disagreement-aware reliability residual
- Binary output logits
- No extra modality, farmland prior, or external segmentation model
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
        self.layer1 = backbone.layer1  # 64,  1/4
        self.layer2 = backbone.layer2  # 128, 1/8
        self.layer3 = backbone.layer3  # 256, 1/16
        self.layer4 = backbone.layer4  # 512, 1/32

    def forward(self, x):
        x = self.stem(x)
        x = self.pool(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        return x1, x2, x3, x4


class Temporal3DBlock(nn.Module):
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
    def __init__(self, channels: int):
        super().__init__()
        self.temporal = Temporal3DBlock(channels)

    def forward(self, f1, f2):
        # Same temporal module in both directions, matching formal A3.
        z12 = self.temporal(f1, f2)
        z21 = self.temporal(f2, f1)
        stable = 0.5 * (z12 + z21)
        disagreement = torch.abs(z12 - z21)
        return z12, z21, stable, disagreement


class BaseFusionBlock(nn.Module):
    """A1/A3 main path: Fuse(D, Z12) = Conv1x1([D, Z12])."""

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
    """Formal A3 block, intentionally preserved."""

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
                channels, channels, kernel_size=3, padding=1, bias=False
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


class DualPathDifferenceRefinement(nn.Module):
    """
    Lightweight low/mid-level change representation refinement.

    Main path is still explicit absolute difference:
        D = |F1-F2|

    Complementary paired interaction:
        I = Conv1x1([F1,F2])

    Adaptive residual injection:
        A = sigmoid(phi([D,I]))
        out = D + beta * Refine(A*I)

    beta starts small, so training begins close to the original A3 low-level path.
    """

    def __init__(
        self,
        channels: int,
        init_beta: float = 0.10,
        gate_bias: float = -1.0,
    ):
        super().__init__()
        hidden = max(channels // 2, 32)

        self.interaction = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )

        self.refine = nn.Sequential(
            nn.Conv2d(
                channels, channels, kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.beta = nn.Parameter(torch.tensor(float(init_beta)))
        nn.init.constant_(self.gate[-1].bias, gate_bias)

    def forward(self, f1, f2):
        d = torch.abs(f1 - f2)
        interaction = self.interaction(torch.cat([f1, f2], dim=1))
        gate = torch.sigmoid(self.gate(torch.cat([d, interaction], dim=1)))
        residual = self.refine(gate * interaction)
        out = d + self.beta * residual
        return out, gate


class AdaptiveCrossScaleFusionBlock(nn.Module):
    """
    Adaptive low/high-scale decoder fusion.

    Low/detail and upsampled high/semantic features are projected to the same
    channel count. Global channel context predicts a mixing coefficient A:

        F = A * L + (1-A) * H

    Then a lightweight 2-conv refinement is applied.
    """

    def __init__(
        self,
        high_channels: int,
        low_channels: int,
        out_channels: int,
        reduction: int = 16,
    ):
        super().__init__()

        self.high_proj = nn.Sequential(
            nn.Conv2d(high_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.low_proj = nn.Sequential(
            nn.Conv2d(low_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

        hidden = max(out_channels // reduction, 8)
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, out_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        self.refine = nn.Sequential(
            nn.Conv2d(
                out_channels, out_channels, kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels, out_channels, kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, high, low):
        high = F.interpolate(
            high,
            size=low.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        high = self.high_proj(high)
        low = self.low_proj(low)

        gate = self.channel_gate(high + low)
        fused = gate * low + (1.0 - gate) * high
        out = self.refine(fused)
        return out, gate


class A5_HDDF(nn.Module):
    """
    A5: Hierarchical Difference-Adaptive Direction-Disagreement Fusion.

    Relative to formal A3:
    - stage1/2 abs-difference -> DPDR refined difference
    - stage3/4 A3 temporal reliability path unchanged
    - concat decoder -> adaptive cross-scale decoder
    """

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 1,
        pretrained: bool = True,
        fpn_channels: int = 128,
        normalize_input: bool = True,
        return_aux: bool = False,
        dpdr_beta: float = 0.10,
        dpdr_gate_bias: float = -1.0,
        a3_gamma: float = 0.10,
        a3_gate_bias: float = -2.0,
    ):
        super().__init__()

        if in_channels != 6:
            raise ValueError("A5 expects 6-channel input: T1 RGB + T2 RGB.")

        self.normalize_input = bool(normalize_input)
        self.return_aux = bool(return_aux)
        self.fpn_channels = fpn_channels  # kept for API compatibility

        self.register_buffer(
            "imagenet_mean",
            torch.tensor(
                [0.485, 0.456, 0.406], dtype=torch.float32
            ).view(1, 3, 1, 1),
            persistent=True,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor(
                [0.229, 0.224, 0.225], dtype=torch.float32
            ).view(1, 3, 1, 1),
            persistent=True,
        )

        self.encoder = ResNet18Encoder(pretrained=pretrained)

        # New low/mid-level A5 refinement.
        self.dpdr1 = DualPathDifferenceRefinement(
            64,
            init_beta=dpdr_beta,
            gate_bias=dpdr_gate_bias,
        )
        self.dpdr2 = DualPathDifferenceRefinement(
            128,
            init_beta=dpdr_beta,
            gate_bias=dpdr_gate_bias,
        )

        # Formal A3 high-level path.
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

        # New adaptive decoder.
        self.decode4 = AdaptiveCrossScaleFusionBlock(512, 256, 256)
        self.decode3 = AdaptiveCrossScaleFusionBlock(256, 128, 128)
        self.decode2 = AdaptiveCrossScaleFusionBlock(128, 64, 64)

        self.decode1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(64, out_channels, kernel_size=1)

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

        # A5 low/mid-level refined change representation.
        d1, g1 = self.dpdr1(f1_1, f2_1)
        d2, g2 = self.dpdr2(f1_2, f2_2)

        # A3 high-level path remains explicit abs difference + directional evidence.
        d3 = torch.abs(f1_3 - f2_3)
        d4 = torch.abs(f1_4 - f2_4)

        z12_3, z21_3, es3, ed3 = self.temporal3(f1_3, f2_3)
        z12_4, z21_4, es4, ed4 = self.temporal4(f1_4, f2_4)

        f3, r3 = self.reliable3(d3, z12_3, es3, ed3)
        f4, r4 = self.reliable4(d4, z12_4, es4, ed4)

        x, dec_gate4 = self.decode4(f4, f3)
        x, dec_gate3 = self.decode3(x, d2)
        x, dec_gate2 = self.decode2(x, d1)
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
            "dpdr_gate1": g1,
            "dpdr_gate2": g2,
            "r3": r3,
            "r4": r4,
            "dec_gate4": dec_gate4,
            "dec_gate3": dec_gate3,
            "dec_gate2": dec_gate2,
            "beta1": self.dpdr1.beta.detach(),
            "beta2": self.dpdr2.beta.detach(),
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


def build_a5_hddf(
    pretrained: bool = True,
    return_aux: bool = False,
    **kwargs,
):
    return A5_HDDF(
        pretrained=pretrained,
        return_aux=return_aux,
        **kwargs,
    )


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = A5_HDDF(
        pretrained=False,
        normalize_input=True,
        return_aux=True,
    ).to(device)

    x = torch.randn(2, 6, 128, 128, device=device)

    with torch.no_grad():
        y, aux = model(x)

    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Device:", device)
    print("Input:", tuple(x.shape))
    print("Output:", tuple(y.shape))
    print("Parameters:", f"{params / 1e6:.3f} M")
    print("Trainable:", f"{trainable / 1e6:.3f} M")
    print("Beta1:", float(aux["beta1"]))
    print("Beta2:", float(aux["beta2"]))
    print("Gamma3:", float(aux["gamma3"]))
    print("Gamma4:", float(aux["gamma4"]))
