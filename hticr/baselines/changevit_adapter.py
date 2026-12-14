"""Pinned author ChangeViT-S, adapted to the common native-resolution trainer.

The bundled upstream files retain the author's architecture and license. The
reviewed implementation removes constructor weight I/O, handles native token
maps, uses equivalent memory-efficient SDPA, and returns pre-sigmoid logits.
This module only handles RGB input, verified initialization, and provenance.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch
from torch import nn

PACKAGE = Path(__file__).resolve().parent
VENDOR = PACKAGE / "vendor" / "changevit"
REPOSITORY = "https://github.com/zhuduowang/ChangeViT"
COMMIT = "165422b341a52b3d30c18696667900d4c9c01482"
_INPUT_SIZE = None
_WEIGHTS_DIR = None
_BACKEND = None


def _backend():
    global _BACKEND
    if _BACKEND is None:
        spec = importlib.util.spec_from_file_location(
            "_third_batch_changevit_initialization", VENDOR / "backend_changevit.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _BACKEND = module
    return _BACKEND


def configure(project_root, input_size, weights_dir=None):
    """Configure a single-process experiment without initializing a network."""
    global _INPUT_SIZE, _WEIGHTS_DIR
    if input_size not in (256, 512):
        raise ValueError("ChangeViT-S common protocol requires native 256 or 512 inputs")
    _INPUT_SIZE = int(input_size)
    _WEIGHTS_DIR = (
        Path(weights_dir) if weights_dir is not None
        else Path(project_root) / "pretrained" / "changevit"
    ).expanduser().resolve()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_manifest():
    """Verify vendored source and declare assets without loading initialization."""
    if _INPUT_SIZE is None:
        raise RuntimeError("Call configure(project_root, input_size) first")
    backend = _backend()
    root = VENDOR / "implementation"
    backend.parse_config(root, _INPUT_SIZE, seed=42, pretrained=False)
    provenance = json.loads((VENDOR / "PROVENANCE.json").read_text(encoding="utf-8"))
    # parse_config verified the shipped implementation against PROVENANCE.json.
    return {
        "method": "ChangeViT-S",
        "repository": REPOSITORY,
        "commit": COMMIT,
        "provenance": provenance,
        "adapter_sha256": _sha(__file__),
        "initialization_loader_sha256": _sha(VENDOR / "backend_changevit.py"),
        "input_size": _INPUT_SIZE,
        "initialization_files": {
            name: {"path": str(_WEIGHTS_DIR / name), "url": url,
                   "expected_sha256": backend.ASSET_SHA256[name]}
            for name, url in backend.ASSETS.items()
        },
        "pretraining_policy": "Author DINOv2 ViT-S/14 plus author ImageNet ResNet18; no random fallback",
        "trainability": "No backbone freezing in pinned author Trainer/Encoder/main.py; unchanged",
        "output": "Final classifier logits before author sigmoid; exact author state keys",
        "size_adaptation": "Keep learned 16x16 positional parameter; interpolate positions and native token-map shape",
        "attention_adaptation": "Same attention scale/parameters; equivalent PyTorch SDPA; dense CUDA fallback disabled",
    }


class ChangeViTSCommon(nn.Module):
    """N6 RGB/255 -> N1 raw logits with author's encoder/decoder state keys."""

    def __init__(self, pretrained_backbone=True, in_channels=6, out_channels=1):
        super().__init__()
        if in_channels != 6 or out_channels != 1:
            raise ValueError("ChangeViT-S requires six-channel paired RGB and one change logit")
        provenance = source_manifest()
        backend = _backend()
        Trainer, _ = backend.import_model(VENDOR / "implementation")
        author = Trainer(model_type="small")
        initialization = {"enabled": False, "asset_io": False,
                          "reason": "Resume/evaluation requires strict loading of complete task checkpoint"}
        if pretrained_backbone:
            records = backend.asset_records(_WEIGHTS_DIR, require_manifest=False)
            initialization = {
                "enabled": True, "asset_io": True, "files": records,
                "dino": backend.load_dino_initialization(
                    author.encoder.vit,
                    backend.read_state(_WEIGHTS_DIR / "dinov2_vits14_pretrain.pth"),
                ),
                "resnet18": backend.load_resnet_initialization(
                    author.encoder.resnet,
                    backend.read_state(_WEIGHTS_DIR / "resnet18-5c106cde.pth"),
                ),
            }
        # Register the exact author submodules at the same names. There is no
        # extra network/model prefix and no replacement prediction head.
        self.encoder = author.encoder
        self.decoder = author.decoder
        if set(self.state_dict()) != set(author.state_dict()):
            raise RuntimeError("ChangeViT adapter unexpectedly changed author checkpoint keys")
        if not all(p.requires_grad for p in self.parameters()):
            raise RuntimeError("Pinned author ChangeViT parameters were unexpectedly frozen")
        self.input_size = _INPUT_SIZE
        self.details = {
            **provenance,
            "pretrained_backbone_initialization": bool(pretrained_backbone),
            "initialization": initialization,
            "normalization": {"location": "adapter once", "input": "RGB/255",
                              "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
            "time_order": "First three channels=T1; last three channels=T2",
            "loss": "External common 0.5 BCEWithLogits + 0.5 per-image soft Dice; not author native loss",
            "checkpoint_loading": "model_state_dict loaded by launcher with strict=True; author keys retained",
            "parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def forward(self, x):
        if not isinstance(x, torch.Tensor) or x.ndim != 4 or x.shape[1] != 6:
            raise ValueError("Expected paired RGB tensor [N,6,H,W]")
        if x.dtype != torch.float32:
            raise TypeError("ChangeViT-S common protocol requires FP32 input")
        if tuple(x.shape[-2:]) != (self.input_size, self.input_size):
            raise ValueError("Input differs from configured native size; no image resize or crop is applied")
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        t1, t2 = (x[:, :3] - mean) / std, (x[:, 3:] - mean) / std
        fx, fy = self.encoder(t1, t2)
        logits = self.decoder(fx, fy)
        if logits.shape != (x.shape[0], 1, self.input_size, self.input_size):
            raise ValueError(f"Unexpected native ChangeViT logits shape: {tuple(logits.shape)}")
        if logits.dtype != torch.float32:
            raise TypeError("ChangeViT returned non-FP32 logits")
        return logits
