# -*- coding: utf-8 -*-
"""
A5-PVTv2-B2
============

Purpose:
    Backbone-controlled strong variant of A5-v2 for direct comparison against
    PVTv2-B2-based farmland change detection baselines such as FarmCD reimplementations.

Architecture:
    - Shared PVTv2-B2 encoder (timm)
      stages: [64, 128, 320, 512]
    - stage1: explicit absolute difference
    - stage2: A5-v2 lightweight paired-interaction residual
    - stage3/4: A3 bidirectional temporal evidence + disagreement reliability
    - decoder: same conservative A3-style concat decoder philosophy

Important:
    This file changes only the backbone family and the channel dimensions needed
    to accommodate PVTv2-B2. The A5-v2 method logic is otherwise preserved.

Requirements:
    pip install timm
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError as exc:
    raise ImportError(
        "A5-PVTv2-B2 requires timm. Install with: pip install timm"
    ) from exc


class PVTv2B2Encoder(nn.Module):
    """
    Shared PVTv2-B2 hierarchical encoder from timm.

    Expected feature channels:
        stage1: 64
        stage2: 128
        stage3: 320
        stage4: 512

    Expected strides:
        1/4, 1/8, 1/16, 1/32
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()

        self.backbone = timm.create_model(
            "pvt_v2_b2",
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )

        channels = list(self.backbone.feature_info.channels())
        reductions = list(self.backbone.feature_info.reduction())

        expected_channels = [64, 128, 320, 512]
        if channels != expected_channels:
            raise RuntimeError(
                f"Unexpected PVTv2-B2 channels: {channels}, "
                f"expected {expected_channels}. "
                "Please check your timm version."
            )

        self.channels = channels
        self.reductions = reductions

    def forward(self, x):
        feats = self.backbone(x)
        if len(feats) != 4:
            raise RuntimeError(f"Expected 4 PVT feature maps, got {len(feats)}")
        return feats[0], feats[1], feats[2], feats[3]


class Temporal3DBlock(nn.Module):
    """Formal A3 temporal block."""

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
    """Formal A3 bidirectional temporal evidence."""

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
    """A1/A3 main path: Fuse(D, Z12)."""

    def __init__(self, channels: int):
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
        return self.fuse(
            torch.cat([d, z12], dim=1)
        )


class ResidualReliabilityBlock(nn.Module):
    """Formal A3 disagreement-aware reliability residual."""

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

        self.gamma = nn.Parameter(
            torch.tensor(float(init_gamma))
        )

        nn.init.constant_(
            self.gate_conv2.bias,
            gate_bias,
        )

    def forward(
        self,
        d,
        z12,
        stable,
        disagreement,
    ):
        base = self.base_fuse(
            d,
            z12,
        )

        gate_input = torch.cat(
            [
                base,
                stable,
                disagreement,
            ],
            dim=1,
        )

        reliability = torch.sigmoid(
            self.gate_conv2(
                self.gate_conv1(
                    gate_input
                )
            )
        )

        residual = self.residual_refine(
            reliability * stable
        )

        fused = (
            base
            + self.gamma * residual
        )

        return fused, reliability


class Stage2DifferenceResidual(nn.Module):
    """
    A5-v2 stage2 difference refinement.

        D = |F1-F2|
        I = Conv([F1,F2])
        A = sigmoid(phi([D,I]))
        D_ref = D + beta * Refine(A*I)

    Only stage2 is refined. Stage1 remains explicit difference.
    """

    def __init__(
        self,
        channels: int = 128,
        init_beta: float = 0.12,
        gate_bias: float = -0.75,
    ):
        super().__init__()

        hidden = max(
            channels // 2,
            32,
        )

        self.interaction = nn.Sequential(
            nn.Conv2d(
                channels * 2,
                channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.gate_conv1 = nn.Sequential(
            nn.Conv2d(
                channels * 2,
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

        self.refine = nn.Sequential(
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

        self.beta = nn.Parameter(
            torch.tensor(
                float(init_beta)
            )
        )

        nn.init.constant_(
            self.gate_conv2.bias,
            gate_bias,
        )

    def forward(self, f1, f2):
        d = torch.abs(
            f1 - f2
        )

        interaction = self.interaction(
            torch.cat(
                [f1, f2],
                dim=1,
            )
        )

        gate_input = torch.cat(
            [
                d,
                interaction,
            ],
            dim=1,
        )

        gate = torch.sigmoid(
            self.gate_conv2(
                self.gate_conv1(
                    gate_input
                )
            )
        )

        residual = self.refine(
            gate * interaction
        )

        refined = (
            d
            + self.beta * residual
        )

        return (
            refined,
            gate,
            interaction,
        )


class DecoderBlock(nn.Module):
    """
    Conservative A3-style decoder block.
    Keeps concatenation rather than replacing it with competitive weighted fusion.
    """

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

    def forward(
        self,
        x,
        skip,
    ):
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        x = torch.cat(
            [
                x,
                skip,
            ],
            dim=1,
        )

        return self.conv(x)


class A5_PVTv2B2(nn.Module):
    """
    Strong-backbone A5 variant.

    PVT channels:
        c1=64
        c2=128
        c3=320
        c4=512
    """

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 1,
        pretrained_backbone: bool = True,
        fpn_channels: int = 128,
        return_aux: bool = False,
        stage2_beta: float = 0.12,
        stage2_gate_bias: float = -0.75,
        a3_gamma: float = 0.10,
        a3_gate_bias: float = -2.0,
    ):
        super().__init__()

        if in_channels != 6:
            raise ValueError(
                "A5-PVTv2-B2 expects 6-channel input: "
                "T1 RGB + T2 RGB."
            )

        self.return_aux = bool(
            return_aux
        )

        self.encoder = PVTv2B2Encoder(
            pretrained=pretrained_backbone
        )

        # Stage2 A5-v2 refinement.
        self.stage2_refine = Stage2DifferenceResidual(
            channels=128,
            init_beta=stage2_beta,
            gate_bias=stage2_gate_bias,
        )

        # A3 temporal reliability path adjusted only for PVT channel counts.
        self.temporal3 = BidirectionalTemporalEvidence(
            320
        )
        self.temporal4 = BidirectionalTemporalEvidence(
            512
        )

        self.reliable3 = ResidualReliabilityBlock(
            320,
            init_gamma=a3_gamma,
            gate_bias=a3_gate_bias,
        )
        self.reliable4 = ResidualReliabilityBlock(
            512,
            init_gamma=a3_gamma,
            gate_bias=a3_gate_bias,
        )

        # Same conservative decoder philosophy, channel-adjusted.
        self.decode4 = DecoderBlock(
            512,
            320,
            320,
        )
        self.decode3 = DecoderBlock(
            320,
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

        # API compatibility only.
        self.fpn_channels = fpn_channels

    def forward(self, x):
        input_size = x.shape[-2:]

        img1 = x[:, :3]
        img2 = x[:, 3:6]

        # timm PVTv2 pretrained model internally uses its expected input
        # normalization convention through pretrained_cfg metadata, but because
        # we feed tensors directly to the model, normalization must be explicit.
        # Standard ImageNet mean/std are used here.
        mean = torch.tensor(
            [0.485, 0.456, 0.406],
            device=x.device,
            dtype=x.dtype,
        ).view(1, 3, 1, 1)

        std = torch.tensor(
            [0.229, 0.224, 0.225],
            device=x.device,
            dtype=x.dtype,
        ).view(1, 3, 1, 1)

        img1 = (
            img1 - mean
        ) / std

        img2 = (
            img2 - mean
        ) / std

        f1_1, f1_2, f1_3, f1_4 = self.encoder(
            img1
        )
        f2_1, f2_2, f2_3, f2_4 = self.encoder(
            img2
        )

        # Stage1: explicit difference.
        d1 = torch.abs(
            f1_1 - f2_1
        )

        # Stage2: A5-v2 paired interaction residual.
        d2, stage2_gate, stage2_interaction = (
            self.stage2_refine(
                f1_2,
                f2_2,
            )
        )

        # Stage3/4: A3 direction-disagreement reliability.
        d3 = torch.abs(
            f1_3 - f2_3
        )
        d4 = torch.abs(
            f1_4 - f2_4
        )

        z12_3, z21_3, es3, ed3 = (
            self.temporal3(
                f1_3,
                f2_3,
            )
        )

        z12_4, z21_4, es4, ed4 = (
            self.temporal4(
                f1_4,
                f2_4,
            )
        )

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

        if not self.return_aux:
            return logits

        aux = {
            "stage2_gate":
                stage2_gate,
            "stage2_interaction":
                stage2_interaction,

            "r3":
                r3,
            "r4":
                r4,

            "beta2":
                self.stage2_refine.beta.detach(),
            "gamma3":
                self.reliable3.gamma.detach(),
            "gamma4":
                self.reliable4.gamma.detach(),

            "es3":
                es3,
            "es4":
                es4,
            "ed3":
                ed3,
            "ed4":
                ed4,

            "z12_3":
                z12_3,
            "z21_3":
                z21_3,
            "z12_4":
                z12_4,
            "z21_4":
                z21_4,
        }

        return (
            logits,
            aux,
        )


def build_a5_pvtv2_b2(**kwargs):
    return A5_PVTv2B2(**kwargs)


if __name__ == "__main__":
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = A5_PVTv2B2(
        pretrained_backbone=False,
        return_aux=True,
    ).to(device)

    x = torch.randn(
        1,
        6,
        256,
        256,
        device=device,
    )

    with torch.no_grad():
        y, aux = model(x)

    params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("Device:", device)
    print("Input:", tuple(x.shape))
    print("Output:", tuple(y.shape))
    print("Parameters:", f"{params / 1e6:.3f} M")
    print(
        "PVT channels:",
        model.encoder.channels,
    )
    print(
        "PVT reductions:",
        model.encoder.reductions,
    )
    print(
        "Beta2:",
        float(aux["beta2"]),
    )
    print(
        "Gamma3:",
        float(aux["gamma3"]),
    )
    print(
        "Gamma4:",
        float(aux["gamma4"]),
    )
