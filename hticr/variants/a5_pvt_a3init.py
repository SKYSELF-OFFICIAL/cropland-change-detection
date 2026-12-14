"""Original A5-PVT graph with A3-style common-path initialization and beta2=0.

This is a PVT initialization experiment, not an import of a trained ResNet18 A3
checkpoint. The original PVT forward, normalization, layers and tensor names are
preserved. Only construction order and the initial middle residual coefficient
change. Fresh training still uses the normal PVTv2-B2 backbone pretraining.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn as nn


def _load_original():
    path = Path(__file__).with_name('a5_pvtv2_b2.py')
    name = '_a5_pvt_a3init_original_' + str(path.resolve()).encode('utf-8').hex()
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


_Original = _load_original()


class A5_PVT_A3Init(_Original.A5_PVTv2B2):
    """Same A5-PVT architecture; initialize its base before its middle residual."""

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 1,
        pretrained_backbone: bool = True,
        fpn_channels: int = 128,
        return_aux: bool = False,
        stage2_beta: float = 0.0,
        stage2_gate_bias: float = -0.75,
        a3_gamma: float = 0.10,
        a3_gate_bias: float = -2.0,
    ):
        nn.Module.__init__(self)
        if in_channels != 6:
            raise ValueError('A5-PVT-A3Init expects T1 RGB followed by T2 RGB (6 channels).')
        if float(stage2_beta) != 0.0:
            raise ValueError('A5-PVT-A3Init requires stage2_beta=0.0 at fresh initialization')
        if float(stage2_gate_bias) != -0.75:
            raise ValueError('A5-PVT-A3Init preserves stage2_gate_bias=-0.75')
        if float(a3_gamma) != 0.10 or float(a3_gate_bias) != -2.0:
            raise ValueError('A5-PVT-A3Init preserves deep gamma=0.10 and gate_bias=-2.0')

        self.return_aux = bool(return_aux)
        # Build the PVT analogue of the A3 common path first. These dimensions
        # remain those of the original PVT model, not those of ResNet18 A3.
        self.encoder = _Original.PVTv2B2Encoder(pretrained=pretrained_backbone)
        self.temporal3 = _Original.BidirectionalTemporalEvidence(320)
        self.temporal4 = _Original.BidirectionalTemporalEvidence(512)
        self.reliable3 = _Original.ResidualReliabilityBlock(320, init_gamma=a3_gamma, gate_bias=a3_gate_bias)
        self.reliable4 = _Original.ResidualReliabilityBlock(512, init_gamma=a3_gamma, gate_bias=a3_gate_bias)
        self.decode4 = _Original.DecoderBlock(512, 320, 320)
        self.decode3 = _Original.DecoderBlock(320, 128, 128)
        self.decode2 = _Original.DecoderBlock(128, 64, 64)
        self.decode1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.out = nn.Conv2d(64, out_channels, kernel_size=1)
        self.fpn_channels = fpn_channels

        # All layers are constructed on CPU before the trainer moves the model.
        # Restore CPU RNG so adding this branch does not alter subsequent draws.
        with torch.random.fork_rng(devices=[]):
            self.stage2_refine = _Original.Stage2DifferenceResidual(
                channels=128, init_beta=0.0, gate_bias=stage2_gate_bias,
            )

    # Reuse the exact original function, including its one internal ImageNet
    # normalization, final-size logits and optional auxiliary feature outputs.
    forward = _Original.A5_PVTv2B2.forward


def build_a5_pvt_a3init(**kwargs):
    return A5_PVT_A3Init(**kwargs)
