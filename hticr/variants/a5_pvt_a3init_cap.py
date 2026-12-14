"""PVTv2-B2 A3-style initialization with a bounded stage-two coefficient.

The PVT common path and middle branch have the same initial tensors and CPU
RNG trajectory as A5-PVT-A3Init. Only the middle coefficient is reparameterized:
    beta_effective = 0.05 * tanh(beta_raw / 0.05).
The bound applies to the scalar coefficient, not to the residual/base feature
norm ratio. Neither accuracy improvements nor training stability are assumed.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

import torch
import torch.nn as nn


def _load_adjacent(filename):
    path = Path(__file__).resolve().with_name(filename)
    name = '_a5_pvt_a3init_cap_source_' + hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:16]
    cached = sys.modules.get(name)
    if cached is not None:
        if Path(cached.__file__).resolve() != path:
            raise RuntimeError(f'Frozen source path conflict: {filename}')
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


_A3Init = _load_adjacent('a5_pvt_a3init.py')
_Original = _A3Init._Original
STAGE2_BETA_CAP = 0.05


class CappedStage2DifferenceResidual(_Original.Stage2DifferenceResidual):
    """Unchanged PVT middle-branch tensors with a bounded effective scalar."""

    def __init__(self, channels=128, init_beta=0.0, gate_bias=-0.75,
                 beta_cap=STAGE2_BETA_CAP):
        if float(beta_cap) != STAGE2_BETA_CAP:
            raise ValueError('This named recipe requires stage2_beta_cap=0.05')
        if float(init_beta) != 0.0:
            raise ValueError('This named recipe requires the raw beta to start at zero')
        super().__init__(channels=channels, init_beta=init_beta, gate_bias=gate_bias)
        # The existing beta key remains the raw trainable scalar. The persistent
        # cap distinguishes this recipe from historical PVT checkpoint schemas.
        self.register_buffer('beta_cap', torch.tensor(STAGE2_BETA_CAP, dtype=torch.float32), persistent=True)

    def effective_beta(self):
        return self.beta_cap * torch.tanh(self.beta / self.beta_cap)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        key = prefix + 'beta_cap'
        value = state_dict.get(key)
        if value is not None:
            expected = torch.tensor(STAGE2_BETA_CAP, dtype=torch.float32)
            if (not isinstance(value, torch.Tensor) or value.shape != torch.Size([])
                    or value.dtype != torch.float32
                    or not torch.equal(value.detach().cpu(), expected)):
                error_msgs.append(f'{key}: checkpoint must record the fixed float32 cap 0.05')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                      missing_keys, unexpected_keys, error_msgs)

    def forward(self, f1, f2):
        difference = torch.abs(f1 - f2)
        interaction = self.interaction(torch.cat([f1, f2], dim=1))
        gate = torch.sigmoid(self.gate_conv2(self.gate_conv1(
            torch.cat([difference, interaction], dim=1))))
        residual = self.refine(gate * interaction)
        return difference + self.effective_beta() * residual, gate, interaction


class A5_PVT_A3InitCap(_Original.A5_PVTv2B2):
    """PVT common-path-first initialization; effective middle beta in [-.05,.05]."""

    def __init__(self, in_channels: int = 6, out_channels: int = 1,
                 pretrained_backbone: bool = True, fpn_channels: int = 128,
                 return_aux: bool = False, stage2_beta: float = 0.0,
                 stage2_gate_bias: float = -0.75, a3_gamma: float = 0.10,
                 a3_gate_bias: float = -2.0,
                 stage2_beta_cap: float = STAGE2_BETA_CAP):
        nn.Module.__init__(self)
        if in_channels != 6:
            raise ValueError('A5-PVT-A3Init-Cap005 expects T1 RGB followed by T2 RGB (6 channels).')
        if float(stage2_beta) != 0.0:
            raise ValueError('A5-PVT-A3Init-Cap005 requires stage2_beta=0.0')
        if float(stage2_gate_bias) != -0.75:
            raise ValueError('A5-PVT-A3Init-Cap005 preserves stage2_gate_bias=-0.75')
        if float(a3_gamma) != 0.10 or float(a3_gate_bias) != -2.0:
            raise ValueError('A5-PVT-A3Init-Cap005 preserves deep gamma=0.10 and gate_bias=-2.0')
        if float(stage2_beta_cap) != STAGE2_BETA_CAP:
            raise ValueError('A5-PVT-A3Init-Cap005 requires stage2_beta_cap=0.05')
        self.return_aux = bool(return_aux)
        # Preserve the PVT channels and base-first construction order exactly.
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
        with torch.random.fork_rng(devices=[]):
            self.stage2_refine = CappedStage2DifferenceResidual(
                channels=128, init_beta=0.0, gate_bias=stage2_gate_bias,
                beta_cap=stage2_beta_cap)

    def forward(self, x):
        # The historical PVT forward retains one internal ImageNet normalization,
        # native-size output logits, and the original deep and decoder paths.
        output = _Original.A5_PVTv2B2.forward(self, x)
        if not self.return_aux:
            return output
        logits, aux = output
        aux['beta2'] = self.stage2_refine.effective_beta().detach().clone()
        aux['beta2_raw'] = self.stage2_refine.beta.detach().clone()
        aux['beta2_cap'] = self.stage2_refine.beta_cap.detach().clone()
        return logits, aux


def build_a5_pvt_a3init_cap(**kwargs):
    return A5_PVT_A3InitCap(**kwargs)
