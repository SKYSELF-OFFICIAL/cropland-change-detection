"""Expose the locked author architecture to the existing unified trainer.

The caller must verify the upstream source lock before ``configure``.  This
module does not edit upstream files or import the project's ``models`` package.
Only the backbone's declared input size is adapted during construction.  The
author's auxiliary outputs remain present, but the unified trainer receives
only main-head logits and therefore applies only its own BCE + Dice loss.
"""
from __future__ import annotations

import importlib
import hashlib
import json
from pathlib import Path
import sys
import threading
import types

import torch
from torch import nn


_AUTHOR_PACKAGE = "_swin_common_fp32_author_models"
_SETTINGS = None
_CONSTRUCTION_LOCK = threading.RLock()


def verify_source(official_root):
    """Verify all imported author model Python sources against the bundled lock."""
    root = Path(official_root).expanduser().resolve()
    lock_path = Path(__file__).with_name("UPSTREAM_LOCK.json")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    expected = {
        rel: digest for rel, digest in lock["git_blob_sha1"].items()
        if rel.startswith("models/") and rel.endswith(".py")
    }
    if "models/swin_eadformer.py" not in expected or not any(rel.startswith("models/modules/") for rel in expected):
        raise RuntimeError("Source lock is missing the author model or component sources")
    verified = {}
    failures = []
    for rel, digest in sorted(expected.items()):
        path = root / rel
        if not path.is_file():
            failures.append(f"missing: {rel}")
            continue
        content = path.read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(content)).encode("ascii") + b"\0" + content).hexdigest()
        if actual != digest:
            failures.append(f"hash mismatch: {rel}")
        else:
            verified[rel] = actual
    if failures:
        raise RuntimeError("Author source does not match the pinned snapshot:\n" + "\n".join(failures))
    return verified


def configure(official_root, input_size):
    """Configure a verified source snapshot and native square input size."""
    global _SETTINGS
    if isinstance(input_size, bool) or input_size not in (256, 512):
        raise ValueError("input_size must be 256 or 512")
    root = Path(official_root).expanduser().resolve()
    verify_source(root)
    if not (root / "models" / "swin_eadformer.py").is_file():
        raise FileNotFoundError(root / "models" / "swin_eadformer.py")
    with _CONSTRUCTION_LOCK:
        package = sys.modules.get(_AUTHOR_PACKAGE)
        if package is not None and list(package.__path__) != [str(root / "models")]:
            raise RuntimeError("A different author source is already loaded; start a fresh process")
        _SETTINGS = (root, int(input_size))


def source_manifest():
    if _SETTINGS is None:
        raise RuntimeError('Call configure first')
    from .pretraining import pretrained_config
    import timm
    root, size = _SETTINGS
    lock_path = Path(__file__).with_name('UPSTREAM_LOCK.json')
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    return {'method': 'SwinEADFormer', 'repository': lock['repository'],
            'commit': lock['commit'], 'official_root': str(root),
            'official_model_sources': verify_source(root),
            'source_lock_sha256': hashlib.sha256(lock_path.read_bytes()).hexdigest(),
            'input_size': size, 'timm': str(timm.__version__),
            'pretrained_cfg': pretrained_config(),
            'pretraining_policy': 'Pinned timm Swin-T ms_in1k; verified actual state loading; no random fallback',
            'output': 'Original main pred logits only; no auxiliary/boundary/router loss',
            'normalization': 'RGB/255 -> ImageNet mean/std exactly once in adapter'}


def _author_module(root):
    directory = root / "models"
    package = sys.modules.get(_AUTHOR_PACKAGE)
    if package is None:
        package = types.ModuleType(_AUTHOR_PACKAGE)
        package.__package__ = _AUTHOR_PACKAGE
        package.__path__ = [str(directory)]
        package.__file__ = str(directory / "__init__.py")
        sys.modules[_AUTHOR_PACKAGE] = package
    elif list(package.__path__) != [str(directory)]:
        raise RuntimeError("Author module alias refers to a different source directory")
    module = importlib.import_module(_AUTHOR_PACKAGE + ".swin_eadformer")
    if Path(module.__file__).resolve() != (directory / "swin_eadformer.py").resolve():
        raise RuntimeError("Unexpected author model module origin")
    return module


class _TimmInputSizeProxy:
    def __init__(self, original, input_size, pretrained):
        self.original = original
        self.input_size = input_size
        self.pretrained = pretrained
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.original, name)

    def create_model(self, model_name, *args, **kwargs):
        if model_name != "swin_tiny_patch4_window7_224":
            raise RuntimeError(f"Unexpected author backbone: {model_name}")
        if args or kwargs.get("img_size") != 256:
            raise RuntimeError("Author backbone construction differs from the pinned implementation")
        if kwargs.get("pretrained") is not self.pretrained:
            raise RuntimeError("Pretrained choice was not passed through to the author backbone")
        if kwargs.get("features_only") is not True or tuple(kwargs.get("out_indices", ())) != (0, 1, 2, 3):
            raise RuntimeError("Unexpected author feature extraction settings")
        self.calls += 1
        if self.calls != 1:
            raise RuntimeError("Expected exactly one author backbone construction")
        kwargs["img_size"] = self.input_size
        from .pretraining import create_verified_backbone
        backbone, self.initialization = create_verified_backbone(self.original, model_name, kwargs)
        return backbone


class SwinEADFormerControlled(nn.Module):
    """Six-channel RGB pair -> main logits; normalize each date exactly once."""

    def __init__(self, pretrained_backbone=True, normalize_input=True, return_aux=False):
        super().__init__()
        pretrained = pretrained_backbone
        if type(pretrained) is not bool:
            raise TypeError("pretrained must be an explicit bool")
        if normalize_input is not True:
            raise ValueError("This adapter requires its single ImageNet normalization")
        if return_aux is not False:
            raise ValueError("The controlled BCE + Dice experiment uses only main-head logits")
        with _CONSTRUCTION_LOCK:
            if _SETTINGS is None:
                raise RuntimeError("Call configure(verified_official_root, input_size) first")
            root, self.input_size = _SETTINGS
            module = _author_module(root)
            original_timm = module.timm
            proxy = _TimmInputSizeProxy(original_timm, self.input_size, pretrained)
            module.timm = proxy
            try:
                author_model = module.SwinEADFormer(
                    pretrained=pretrained,
                    symmetric=True,
                    router_mode="ead",
                    router_cues="ers",
                    fusion_mode="phi",
                    gate_position="after",
                )
                if proxy.calls != 1:
                    raise RuntimeError("The author model did not construct the expected Swin backbone")
            finally:
                module.timm = original_timm
        self.author_model = author_model
        if pretrained:
            from .pretraining import tensor_digest
            completed_hash = tensor_digest(author_model.backbone.state_dict())
            if completed_hash != proxy.initialization['returned_backbone_state_sha256']:
                raise RuntimeError('Author constructor modified the verified pretrained backbone')
            proxy.initialization['author_constructor_preserves_pretrained_backbone'] = True
        self.details = {**source_manifest(), 'initialization': proxy.initialization,
                        'parameters': sum(p.numel() for p in self.parameters()),
                        'trainable_parameters': sum(p.numel() for p in self.parameters() if p.requires_grad),
                        'checkpoint_loading': 'Strict full model_state_dict with author_model prefix retained'}
        self._validated_first_forward = False
        self.register_buffer("_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1), persistent=False)

    def forward(self, pair):
        if not torch.is_tensor(pair) or pair.ndim != 4 or pair.shape[1] != 6:
            raise ValueError("Expected one BCHW tensor with six channels: RGB(t1), RGB(t2)")
        expected = (self.input_size, self.input_size)
        if tuple(pair.shape[-2:]) != expected:
            raise ValueError(f"Expected native {expected} inputs, got {tuple(pair.shape[-2:])}; no resizing is performed")
        if pair.dtype != torch.float32:
            raise ValueError("Model inputs must be FP32 RGB values")
        # Value checks synchronize a GPU, so perform them on the first smoke
        # forward. Shape checks remain active for every training/eval batch.
        if not self._validated_first_forward:
            if not bool(torch.isfinite(pair).all()):
                raise ValueError("Model inputs must be finite floating-point RGB values")
            if bool((pair < -1e-6).any()) or bool((pair > 1.0 + 1e-6).any()):
                raise ValueError("Model inputs must be RGB values in [0, 1] before normalization")
        mean = self._mean.to(dtype=pair.dtype)
        std = self._std.to(dtype=pair.dtype)
        outputs = self.author_model((pair[:, :3] - mean) / std, (pair[:, 3:6] - mean) / std)
        if not isinstance(outputs, dict) or "pred" not in outputs:
            raise RuntimeError("The author model did not return its main prediction")
        logits = outputs["pred"]
        if torch.is_tensor(logits) and logits.dtype != torch.float32:
            raise TypeError('Swin must return FP32 main logits')
        if not torch.is_tensor(logits) or tuple(logits.shape) != (pair.shape[0], 1, *expected):
            shape = tuple(logits.shape) if torch.is_tensor(logits) else type(logits).__name__
            raise RuntimeError(f"Unexpected author main-logit shape: {shape}")
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("The author model produced non-finite main logits")
        self._validated_first_forward = True
        return logits
