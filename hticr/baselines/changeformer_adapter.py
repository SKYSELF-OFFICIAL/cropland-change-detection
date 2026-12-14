"""Pinned author ChangeFormerV6, partially initialized from NVIDIA ADE20K B2.

V6 is NOT MiT-B2: its stage 2--4 patch kernels are 7x7 rather than 3x3,
its depths are [3,3,4,3], and its stage-3 attention has four rather than
five heads. We retain V6 verbatim, transfer only compatible encoder tensors,
and disclose the exact partial initialization. The task decoder stays random.
No LEVIR/DSIFN-trained weights or geometric kernel conversions are used.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import types

import torch
from torch import nn

PACKAGE = Path(__file__).resolve().parent
VENDOR = PACKAGE / "vendor" / "changeformer"
REPOSITORY = "https://github.com/wgcban/ChangeFormer"
COMMIT = "afd1b7ed640aa265a2c730de958416ae7356a2f9"
ASSET_NAME = "segformer_b2_ade20k_nvidia.bin"
ASSET_REPOSITORY = "https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512"
ASSET_REVISION = "de01bae28967510f9ddd496c60a969357195400c"
ASSET_URL = ASSET_REPOSITORY + "/resolve/" + ASSET_REVISION + "/pytorch_model.bin"
ASSET_SHA256 = "187ca07bea003a5717c63d04ea90b07f33cd033c0ebf44b4b89fce5070d6c8f3"
ASSET_BYTES = 110000905
ALLOWED_MISSING = frozenset(f"patch_embed{i}.proj.weight" for i in (2, 3, 4))
TARGET_DEPTHS = (3, 3, 4, 3)
SOURCE_DEPTHS = (3, 4, 6, 3)
_INPUT_SIZE = None
_WEIGHTS = None


def configure(project_root, input_size, pretrained_path=None):
    global _INPUT_SIZE, _WEIGHTS
    if input_size not in (256, 512):
        raise ValueError("ChangeFormerV6 requires native CLCD 512 or PX-CLCD 256")
    _INPUT_SIZE = int(input_size)
    _WEIGHTS = (Path(pretrained_path) if pretrained_path is not None else
                Path(project_root) / "pretrained" / "pretrain_two_fp32" / ASSET_NAME).expanduser().resolve()


def _hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def source_manifest():
    if _INPUT_SIZE is None:
        raise RuntimeError("Call configure(project_root, input_size) first")
    provenance = json.loads((VENDOR / "SOURCE.json").read_text(encoding="utf-8"))
    if provenance["repository"] != REPOSITORY or provenance["commit"] != COMMIT:
        raise RuntimeError("Unexpected official ChangeFormer source identity")
    for relative, expected in provenance["files"].items():
        path = (VENDOR / relative).resolve()
        if not path.is_relative_to(VENDOR.resolve()) or not path.is_file() or _hash(path) != expected:
            raise RuntimeError(f"Pinned ChangeFormer source missing or changed: {relative}")
    return {
        "method": "ChangeFormerV6", "repository": REPOSITORY, "commit": COMMIT,
        "official_class": "models.ChangeFormer.ChangeFormerV6",
        "provenance": provenance, "adapter_sha256": _hash(__file__), "input_size": _INPUT_SIZE,
        "initialization_files": {ASSET_NAME: {"path": str(_WEIGHTS), "url": ASSET_URL,
            "expected_sha256": ASSET_SHA256, "expected_bytes": ASSET_BYTES,
            "source": ASSET_REPOSITORY, "revision": ASSET_REVISION}},
        "initialization_policy": "partial ADE20K semantic-segmentation encoder transfer; not a matched ImageNet-only initialization",
        "original_author_pretraining_file_reproduced": False,
        "original_author_pretraining_note": "Author's deleted pretrained_changeformer.pt is unavailable; this is a documented replacement following the README ADE160k initialization intent, not byte-identical reproduction",
        "architecture": {"embedding_dims": [64, 128, 320, 512], "depths": list(TARGET_DEPTHS),
            "heads": [1, 2, 4, 8], "patch_kernels": [7, 7, 7, 7]},
        "pretraining_source_architecture": {"embedding_dims": [64, 128, 320, 512],
            "depths": list(SOURCE_DEPTHS), "heads": [1, 2, 5, 8], "patch_kernels": [7, 3, 3, 3]},
        "transfer_caveats": [
            "Three incompatible 3x3 source kernels are discarded; unchanged V6 7x7 kernels keep author random initialization",
            "Stage-3 projection matrices match shapes but are repartitioned into four V6 heads instead of five source heads; function preservation is not claimed",
            "Unused source stage-2 block 3 and stage-3 blocks 4/5 are discarded (zero-based indices)",
            "The ADE20K decoder is discarded; all ChangeFormer task-decoder parameters keep author random initialization"],
        "expected_encoder_coverage": {"loaded_tensors": 269, "total_tensors": 272,
            "loaded_numel": 18500800, "total_numel": 28937408,
            "loaded_numel_fraction": 18500800 / 28937408},
        "common_input_normalization": "RGB/255 input; ImageNet mean/std once inside adapter",
        "output": "Unchanged primary two-class head: change logit minus unchanged logit",
        "native_author_training_recipe": False,
    }


@contextmanager
def _author_models(directory):
    saved = {k: v for k, v in sys.modules.items() if k == "models" or k.startswith("models.")}
    for key in saved:
        del sys.modules[key]
    package = types.ModuleType("models")
    package.__path__ = [str(directory)]
    sys.modules["models"] = package
    try:
        yield
    finally:
        for key in list(sys.modules):
            if key == "models" or key.startswith("models."):
                del sys.modules[key]
        sys.modules.update(saved)


def _author_model():
    with _author_models(VENDOR / "models"):
        spec = importlib.util.spec_from_file_location("_pretrain_author_changeformer", VENDOR / "models/ChangeFormer.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        model = module.ChangeFormerV6(input_nc=3, output_nc=2, decoder_softmax=False, embed_dim=256)
    encoder = model.Tenc_x2
    if (list(encoder.depths) != list(TARGET_DEPTHS)
            or list(encoder.embed_dims) != [64, 128, 320, 512]
            or [getattr(encoder, f"block{i}")[0].attn.num_heads for i in range(1, 5)] != [1, 2, 4, 8]
            or [getattr(encoder, f"patch_embed{i}").proj.kernel_size for i in range(1, 5)] != [(7, 7)] * 4):
        raise RuntimeError("Unexpected author V6 architecture")
    return model


def _source_keys(target_key):
    """Exact HF SegFormer -> author encoder names; only K/V concatenation."""
    match = re.fullmatch(r"patch_embed([1-4])\.(proj|norm)\.(weight|bias)", target_key)
    if match:
        stage, part, suffix = match.groups()
        part = "layer_norm" if part == "norm" else part
        return (f"segformer.encoder.patch_embeddings.{int(stage)-1}.{part}.{suffix}",)
    match = re.fullmatch(r"norm([1-4])\.(weight|bias)", target_key)
    if match:
        stage, suffix = match.groups()
        return (f"segformer.encoder.layer_norm.{int(stage)-1}.{suffix}",)
    match = re.fullmatch(r"block([1-4])\.(\d+)\.(.+)\.(weight|bias)", target_key)
    if not match:
        raise RuntimeError(f"Unknown V6 encoder tensor: {target_key}")
    stage, block, part, suffix = match.groups()
    prefix = f"segformer.encoder.block.{int(stage)-1}.{block}."
    names = {"norm1": "layer_norm_1", "norm2": "layer_norm_2",
        "attn.q": "attention.self.query", "attn.proj": "attention.output.dense",
        "attn.sr": "attention.self.sr", "attn.norm": "attention.self.layer_norm",
        "mlp.fc1": "mlp.dense1", "mlp.fc2": "mlp.dense2", "mlp.dwconv.dwconv": "mlp.dwconv.dwconv"}
    if part == "attn.kv":
        return tuple(prefix + "attention.self." + name + "." + suffix for name in ("key", "value"))
    if part not in names:
        raise RuntimeError(f"Unknown V6 block tensor: {target_key}")
    return (prefix + names[part] + "." + suffix,)


def _convert_encoder_state(encoder, source):
    target = encoder.state_dict()
    if len(target) != 272 or sum(v.numel() for v in target.values()) != 28937408:
        raise RuntimeError("Unexpected V6 encoder tensor schema")
    if not isinstance(source, dict) or not all(isinstance(k, str) and torch.is_tensor(v) for k, v in source.items()):
        raise RuntimeError("Expected plain tensor state_dict in pinned NVIDIA asset")
    mapping = {key: _source_keys(key) for key in target}
    expected_encoder_keys = {name for names in mapping.values() for name in names}
    discarded_blocks = set()
    for stage, target_depth, source_depth in zip(range(1, 5), TARGET_DEPTHS, SOURCE_DEPTHS):
        prefix = f"block{stage}.0."
        for block in range(target_depth, source_depth):
            for key in target:
                if key.startswith(prefix):
                    discarded_blocks.update(_source_keys(f"block{stage}.{block}." + key[len(prefix):]))
    expected_encoder_keys.update(discarded_blocks)
    actual_encoder_keys = {key for key in source if key.startswith("segformer.encoder.")}
    if actual_encoder_keys != expected_encoder_keys:
        raise RuntimeError("NVIDIA encoder keys differ: " + json.dumps({
            "missing": sorted(expected_encoder_keys - actual_encoder_keys),
            "unexpected": sorted(actual_encoder_keys - expected_encoder_keys)}))
    other = set(source) - actual_encoder_keys
    if not other or any(not key.startswith("decode_head.") for key in other):
        raise RuntimeError("Unexpected non-encoder keys in NVIDIA ADE20K asset")
    converted, mismatches = {}, []
    for key, names in mapping.items():
        values = [source[name] for name in names]
        if any(value.dtype != torch.float32 or not torch.isfinite(value).all().item() for value in values):
            raise RuntimeError(f"Non-FP32 or non-finite pretrained tensor for {key}")
        value = values[0] if len(values) == 1 else torch.cat(values, dim=0)
        if key in ALLOWED_MISSING:
            expected_source_shape = tuple(target[key].shape[:2]) + (3, 3)
            if tuple(value.shape) != expected_source_shape or tuple(target[key].shape[-2:]) != (7, 7):
                raise RuntimeError(f"Unexpected allowed patch mismatch: {key}")
            mismatches.append({"target": key, "source": list(names),
                "source_shape": list(value.shape), "target_shape": list(target[key].shape),
                "action": "discard source kernel; retain original author random initialization"})
        else:
            if value.shape != target[key].shape:
                raise RuntimeError(f"Disallowed shape mismatch for {key}: {tuple(value.shape)} != {tuple(target[key].shape)}")
            converted[key] = value
    missing = set(target) - set(converted)
    if missing != ALLOWED_MISSING:
        raise RuntimeError(f"Unexpected uninitialized V6 tensors: {sorted(missing)}")
    report = {"loaded_tensors": len(converted), "total_tensors": len(target),
        "loaded_numel": sum(v.numel() for v in converted.values()),
        "total_numel": sum(v.numel() for v in target.values()),
        "missing_keys": sorted(missing), "allowed_shape_mismatches": mismatches,
        "discarded_extra_encoder_keys": sorted(discarded_blocks),
        "discarded_segmentation_decoder_keys": sorted(other),
        "key_mapping": {key: list(mapping[key]) for key in converted},
        "tensor_conversion": "Only concatenate source key then value along dimension 0 for author attn.kv",
        "decoder_loaded": False, "source_task": "ADE20K semantic segmentation"}
    report["loaded_numel_fraction"] = report["loaded_numel"] / report["total_numel"]
    if (report["loaded_tensors"], report["loaded_numel"]) != (269, 18500800):
        raise RuntimeError("Unexpected initialization coverage")
    return converted, report


def load_encoder_pretraining(encoder, path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing verified ADE20K backbone asset: {path}; obtain {ASSET_URL}")
    if path.stat().st_size != ASSET_BYTES or _hash(path) != ASSET_SHA256:
        raise RuntimeError(f"NVIDIA ADE20K checkpoint size/SHA256 mismatch: {path}")
    source = torch.load(path, map_location="cpu", weights_only=True)
    converted, report = _convert_encoder_state(encoder, source)
    untouched = {key: encoder.state_dict()[key].clone() for key in ALLOWED_MISSING}
    result = encoder.load_state_dict(converted, strict=False)
    if set(result.missing_keys) != ALLOWED_MISSING or result.unexpected_keys:
        raise RuntimeError("Unexpected load_state_dict result after validated conversion")
    after = encoder.state_dict()
    if any(not torch.equal(after[key], value) for key, value in converted.items()):
        raise RuntimeError("Pretrained tensors did not survive loading exactly")
    if any(not torch.equal(after[key], value) for key, value in untouched.items()):
        raise RuntimeError("Unmatched V6 patch kernels changed during loading")
    report["verification"] = "Every compatible target encoder tensor loaded exactly; exact three missing kernels unchanged; no permissive fallback"
    return {"enabled": True, "asset_io": True,
        "asset": {"path": str(path.resolve()), "bytes": ASSET_BYTES, "sha256": ASSET_SHA256,
            "url": ASSET_URL, "revision": ASSET_REVISION}, "load_report": report}


class ChangeFormerCommon(nn.Module):
    def __init__(self, pretrained_backbone=True, in_channels=6, out_channels=1):
        super().__init__()
        if in_channels != 6 or out_channels != 1:
            raise ValueError("Expected paired RGB six-channel input and one change logit")
        provenance = source_manifest()
        self.model = _author_model()
        initialization = {"enabled": False, "asset_io": False,
            "reason": "Resume/evaluation must strictly load the entire task checkpoint"}
        if pretrained_backbone:
            initialization = load_encoder_pretraining(self.model.Tenc_x2, _WEIGHTS)
        self.input_size = _INPUT_SIZE
        self.details = {**provenance, "initialization": initialization,
            "pretrained_backbone_initialization": bool(pretrained_backbone),
            "primary_output_only": True, "additional_supervision": False,
            "normalization": {"location": "adapter once", "input": "RGB/255",
                "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}}

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (6, self.input_size, self.input_size) or x.dtype != torch.float32:
            raise ValueError("Expected native FP32 N6 RGB/255 input")
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        outputs = self.model((x[:, :3] - mean) / std, (x[:, 3:] - mean) / std)[-1]
        if outputs.shape != (x.shape[0], 2, self.input_size, self.input_size) or outputs.dtype != torch.float32:
            raise ValueError(f"Unexpected author output: {tuple(outputs.shape)}, {outputs.dtype}")
        return outputs[:, 1:2] - outputs[:, 0:1]
