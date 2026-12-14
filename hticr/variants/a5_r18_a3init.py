"""A5-R18-A3Init: preserve fresh A3 initialization and learn a middle residual.

This is an initialization variant of the historical A5-R18 architecture. The
complete historical A3 model is constructed first. Its parameters, buffers and
CPU RNG trajectory are preserved when the historical A5 stage-two branch is
added, with beta initialized to zero. No pretrained task checkpoint is reused.
The forward computation is the unchanged historical A5 forward method.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

import torch


def _load_adjacent(filename):
    """Private import of an adjacent frozen source; never project ``models``."""
    path = Path(__file__).resolve().with_name(filename)
    name = '_a5_r18_a3init_original_' + hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:16]
    cached = sys.modules.get(name)
    if cached is not None:
        if Path(cached.__file__).resolve() != path:
            raise RuntimeError(f'Historical source import path conflict: {filename}')
        return cached
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot import historical source: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


_A3 = _load_adjacent('a3_disagreement_reliability.py')
_A5 = _load_adjacent('a5_v2_stable_residual.py')


class A5_R18_A3Init(_A3.A3_DisagreementReliabilityFusion):
    """Historical A5 forward with A3-matched main-path initialization and beta=0."""

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 1,
        pretrained: bool = True,
        fpn_channels: int = 128,
        normalize_input: bool = True,
        return_aux: bool = False,
        stage2_beta: float = 0.0,
        stage2_gate_bias: float = -0.75,
        a3_gamma: float = 0.10,
        a3_gate_bias: float = -2.0,
    ):
        # The historical A3 constructor fixes its deep coefficients internally.
        # Reject incompatible requests instead of accepting ignored arguments.
        if float(a3_gamma) != 0.10 or float(a3_gate_bias) != -2.0:
            raise ValueError('A5-R18-A3Init preserves historical A3 gamma=0.10 and gate_bias=-2.0')
        if float(stage2_beta) != 0.0:
            raise ValueError('A5-R18-A3Init requires stage2_beta=0.0 at fresh initialization')
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            pretrained=pretrained,
            fpn_channels=fpn_channels,
            normalize_input=normalize_input,
            return_aux=return_aux,
        )
        # Keep every main-path draw and all subsequent CPU RNG draws equal to
        # a standalone A3 construction under the same seed.
        with torch.random.fork_rng(devices=[]):
            self.stage2_refine = _A5.Stage2DifferenceResidual(
                channels=128, init_beta=0.0, gate_bias=stage2_gate_bias)

    def forward(self, x):
        # This is safe because A3 exposes the same encoder, deep temporal and
        # reliability modules, decoder, normalization and output fields as A5.
        return _A5.A5_StableResidual.forward(self, x)


def build_a5_r18_a3init(**kwargs):
    return A5_R18_A3Init(**kwargs)
