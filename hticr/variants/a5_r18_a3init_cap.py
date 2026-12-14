"""A3-aligned A5-R18 with a bounded learnable stage-two coefficient.

The only forward-rule change from A5-R18-A3Init is
    beta_effective = 0.05 * tanh(beta_raw / 0.05).
The bound is on the scalar coefficient, not on the feature correction's norm
relative to the difference feature. It does not guarantee better accuracy.
All historical source files remain unchanged.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

import torch


def _load_adjacent(filename):
    path = Path(__file__).resolve().with_name(filename)
    name = '_a5_r18_a3init_cap_source_' + hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:16]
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


_A3Init = _load_adjacent('a5_r18_a3init.py')
_A3 = _A3Init._A3
_A5 = _A3Init._A5
STAGE2_BETA_CAP = 0.05


class CappedStage2DifferenceResidual(_A5.Stage2DifferenceResidual):
    """Original middle branch with unchanged parameter shapes and a new buffer."""

    def __init__(self, channels=128, init_beta=0.0, gate_bias=-0.75,
                 beta_cap=STAGE2_BETA_CAP):
        if float(beta_cap) != STAGE2_BETA_CAP:
            raise ValueError('This named recipe requires stage2_beta_cap=0.05')
        if float(init_beta) != 0.0:
            raise ValueError('This named recipe requires the raw beta to start at zero')
        super().__init__(channels=channels, init_beta=init_beta, gate_bias=gate_bias)
        # ``beta`` remains the raw learnable parameter. Persistent cap prevents
        # silently loading a historical A5 checkpoint as this new recipe.
        self.register_buffer('beta_cap', torch.tensor(STAGE2_BETA_CAP), persistent=True)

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


class A5_R18_A3InitCap(_A3.A3_DisagreementReliabilityFusion):
    """A3-matched initialization; stage-two effective coefficient in [-.05,.05]."""

    def __init__(self, in_channels: int = 6, out_channels: int = 1,
                 pretrained: bool = True, fpn_channels: int = 128,
                 normalize_input: bool = True, return_aux: bool = False,
                 stage2_beta: float = 0.0, stage2_gate_bias: float = -0.75,
                 a3_gamma: float = 0.10, a3_gate_bias: float = -2.0,
                 stage2_beta_cap: float = STAGE2_BETA_CAP):
        if float(a3_gamma) != 0.10 or float(a3_gate_bias) != -2.0:
            raise ValueError('Preserve historical A3 gamma=0.10 and gate_bias=-2.0')
        if float(stage2_beta) != 0.0:
            raise ValueError('A5-R18-A3InitCap requires stage2_beta=0.0')
        if float(stage2_beta_cap) != STAGE2_BETA_CAP:
            raise ValueError('A5-R18-A3InitCap requires stage2_beta_cap=0.05')
        super().__init__(in_channels=in_channels, out_channels=out_channels,
                         pretrained=pretrained, fpn_channels=fpn_channels,
                         normalize_input=normalize_input, return_aux=return_aux)
        with torch.random.fork_rng(devices=[]):
            self.stage2_refine = CappedStage2DifferenceResidual(
                channels=128, init_beta=0.0, gate_bias=stage2_gate_bias,
                beta_cap=stage2_beta_cap)

    def forward(self, x):
        output = _A5.A5_StableResidual.forward(self, x)
        if not self.return_aux:
            return output
        logits, aux = output
        # Downstream analysis must use the effective forward coefficient.
        aux['beta2'] = self.stage2_refine.effective_beta().detach().clone()
        aux['beta2_raw'] = self.stage2_refine.beta.detach().clone()
        aux['beta2_cap'] = self.stage2_refine.beta_cap.detach().clone()
        return logits, aux


def build_a5_r18_a3init_cap(**kwargs):
    return A5_R18_A3InitCap(**kwargs)
