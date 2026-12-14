"""Cap005 ablation: remove Q information only from the two deep gates.

The inherited constructor preserves every Cap005 parameter, buffer, initial
tensor, and random-number draw. Each original three-part gate receives
``cat([B, S, zeros_like(Q)])``; its input width and weights remain unchanged.
Both temporal directions still run, B still uses Z12, and the residual still
uses S. The stage-two branch retains beta_raw=0 and 0.05*tanh(beta_raw/0.05).

Auxiliary ``ed3``/``ed4`` retain the actual computed temporal disagreement Q.
``q_gate3``/``q_gate4`` expose the zero tensors supplied to the gates. Zero
loss gradients on Q-input weight columns do not disable optimizer weight decay.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


def _load_cap():
    path = Path(__file__).resolve().with_name('a5_pvt_a3init_cap.py')
    name = '_a5_pvt_cap_no_q_source_' + hashlib.sha256(str(path).encode('utf-8')).hexdigest()[:16]
    cached = sys.modules.get(name)
    if cached is not None:
        if Path(cached.__file__).resolve() != path:
            raise RuntimeError('Frozen Cap005 source path conflict')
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


_Cap = _load_cap()
STAGE2_BETA_CAP = _Cap.STAGE2_BETA_CAP


class A5_PVT_CapNoQ(_Cap.A5_PVT_A3InitCap):
    """Exact Cap005 construction; only deep-gate Q inputs are replaced by zero."""

    # Inherit __init__ without constructing/replacing any modules or tensors.
    def forward(self, x):
        input_size = x.shape[-2:]
        img1 = x[:, :3]
        img2 = x[:, 3:6]
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device,
                            dtype=x.dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device,
                           dtype=x.dtype).view(1, 3, 1, 1)
        img1 = (img1 - mean) / std
        img2 = (img2 - mean) / std

        f1_1, f1_2, f1_3, f1_4 = self.encoder(img1)
        f2_1, f2_2, f2_3, f2_4 = self.encoder(img2)
        d1 = torch.abs(f1_1 - f2_1)
        d2, stage2_gate, stage2_interaction = self.stage2_refine(f1_2, f2_2)
        d3 = torch.abs(f1_3 - f2_3)
        d4 = torch.abs(f1_4 - f2_4)
        z12_3, z21_3, es3, ed3 = self.temporal3(f1_3, f2_3)
        z12_4, z21_4, es4, ed4 = self.temporal4(f1_4, f2_4)

        # The only intervention: preserve [B,S,Q] channels but zero Q's values.
        q_gate3 = torch.zeros_like(ed3)
        q_gate4 = torch.zeros_like(ed4)
        f3, r3 = self.reliable3(d3, z12_3, es3, q_gate3)
        f4, r4 = self.reliable4(d4, z12_4, es4, q_gate4)

        x = self.decode4(f4, f3)
        x = self.decode3(x, d2)
        x = self.decode2(x, d1)
        x = self.decode1(x)
        logits = self.out(x)
        if logits.shape[-2:] != input_size:
            logits = F.interpolate(logits, size=input_size, mode='bilinear',
                                   align_corners=False)
        if not self.return_aux:
            return logits
        return logits, {
            'stage2_gate': stage2_gate,
            'stage2_interaction': stage2_interaction,
            'r3': r3,
            'r4': r4,
            'beta2': self.stage2_refine.effective_beta().detach().clone(),
            'beta2_raw': self.stage2_refine.beta.detach().clone(),
            'beta2_cap': self.stage2_refine.beta_cap.detach().clone(),
            'gamma3': self.reliable3.gamma.detach(),
            'gamma4': self.reliable4.gamma.detach(),
            'es3': es3,
            'es4': es4,
            'ed3': ed3,
            'ed4': ed4,
            'z12_3': z12_3,
            'z21_3': z21_3,
            'z12_4': z12_4,
            'z21_4': z21_4,
            'q_gate3': q_gate3,
            'q_gate4': q_gate4,
        }


def build_a5_pvt_cap_no_q(**kwargs):
    return A5_PVT_CapNoQ(**kwargs)
