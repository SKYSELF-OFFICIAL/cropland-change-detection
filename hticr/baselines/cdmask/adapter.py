"""CDMask-BCEVariant: official architecture, new common pixel supervision.

This is explicitly NOT the author's CDMask training/readout. The five official
queries are aggregated by a parameter-free noisy-OR rule, implemented through
stable first-success log probabilities. It is a chosen modeling rule, not a
claim that learned query events are statistically independent. No-object is a
query-level class; it is never reinterpreted as a pixel-background prediction.
Native Hungarian matching, query classification loss and auxiliary losses are
not constructed. The external frozen trainer supplies the common BCE + Dice.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib
import inspect
import io
import json
import os
from pathlib import Path
import sys
from collections.abc import Mapping
from contextlib import contextmanager
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

METHOD = "CDMask-BCEVariant"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
WEIGHTS = "rscd/models/backbones/review_pretrain/SeaFormer_L_cls_79.9.pth.tar"
ASSET_SHA256 = "dd37cdfab51a52b92f58f14c4dc34c8f39a349691a820a542cf5befb0d6c3c3c"
LOCK_SHA256 = "53deeb0f78f899f0550843789b1bff07808e0347353699f063e820a7a6a2b9fb"
EXPECTED_MODEL_CONFIG = {
    "backbone": {"type": "Base", "name": "Seaformer"},
    "decoderhead": {"type": "CDMask", "channels": [64, 128, 192, 256],
                    "num_classes": 1, "num_queries": 5, "dec_layers": 14},
}
_OFFICIAL_ROOT = None
_INPUT_SIZE = None


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ast_value(node):
    if node is Ellipsis:
        return ["literal", "Ellipsis"]
    if isinstance(node, bytes):
        return ["bytes", node.hex()]
    if isinstance(node, complex):
        return ["complex", node.real, node.imag]
    if isinstance(node, ast.AST):
        # Python 3.12 adds empty type_params; it has no meaning in these sources.
        return [type(node).__name__, [[key, _ast_value(value)]
                for key, value in ast.iter_fields(node) if key != "type_params"]]
    if isinstance(node, list):
        return [_ast_value(value) for value in node]
    return node


def _ast_digest(text):
    canonical = json.dumps(_ast_value(ast.parse(text)), ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def source_manifest(official_root=None):
    """Check reviewed source without importing models or reading initializer bytes."""
    supplied = official_root if official_root is not None else _OFFICIAL_ROOT
    if supplied is None:
        raise RuntimeError("Call configure or pass official_root before source_manifest")
    root = Path(supplied).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    lock_path = Path(__file__).with_name("source_lock.json")
    if sha256(lock_path) != LOCK_SHA256:
        raise RuntimeError("CDMask-BCEVariant source lock changed; audit required")
    record = json.loads(lock_path.read_text(encoding="utf-8"))
    observed = {}
    for name, expected in record["files"].items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        text = path.read_text(encoding="utf-8-sig")
        digest = _ast_digest(text)
        if digest != expected["ast_sha256"]:
            raise RuntimeError(f"Reviewed CDMask source differs: {path}; no model constructed")
        observed[name] = {"ast_sha256": digest, "file_sha256": sha256(path)}
    return {
        "method": METHOD, "method_variant": True, "official_root": str(root),
        "source_archive": record["source_archive"], "source_archive_sha256": record["archive_sha256"],
        "source_lock_sha256": LOCK_SHA256, "source_scope": record["lock_scope"],
        "reviewed_sources": observed, "adapter_sha256": sha256(__file__),
        "model_config": copy.deepcopy(EXPECTED_MODEL_CONFIG), "native_input_size": _INPUT_SIZE,
        "initialization_files": {"SeaFormer": {"path": str(root / WEIGHTS),
            "expected_sha256": ASSET_SHA256,
            "source": "Existing SeaFormer-L classification asset; SHA256 confirmed in user fresh-training log",
            "downloaded_by_adapter": False}},
        "aggregation": "noisy-OR of query foreground events; stable first-success logit",
        "aggregation_is_author_readout": False,
        "aggregation_independence_claim": False,
        "native_loss_preserved": False,
    }


def configure(official_root, input_size):
    global _OFFICIAL_ROOT, _INPUT_SIZE
    if type(input_size) is not int or input_size not in (256, 512):
        raise ValueError("Native input_size must be 256 or 512")
    root = Path(official_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    _OFFICIAL_ROOT, _INPUT_SIZE = root, input_size


def noisy_or_query_logits(class_logits, mask_logits):
    """Return [B,1,H,W] logits for 1-prod_q(1-a_q*sigmoid(m_q)).

    a_q=softmax(class_logits_q)[change=1]. log(1-event) uses the exhaustive
    query-class partition (no-object OR change with mask off). log(any event)
    uses mutually exclusive first-success terms, avoiding subtraction from 1.
    Float64 is accepted only for numerical tests; the model interface enforces
    FP32 before calling this function.
    """
    if not isinstance(class_logits, torch.Tensor) or not isinstance(mask_logits, torch.Tensor):
        raise TypeError("Query outputs must be tensors")
    if (class_logits.ndim != 3 or class_logits.shape[-1] != 2 or mask_logits.ndim != 4
            or class_logits.shape[:2] != mask_logits.shape[:2]
            or min(mask_logits.shape) < 1):
        raise ValueError("Expected class logits [B,Q,2] and masks [B,Q,H,W] with Q>=1")
    if class_logits.dtype not in (torch.float32, torch.float64) or mask_logits.dtype != class_logits.dtype:
        raise TypeError("Query logits must share float32 (or float64 for numerical tests) dtype")
    if class_logits.device != mask_logits.device:
        raise ValueError("Query logits must share a device")
    if not torch.isfinite(class_logits).all() or not torch.isfinite(mask_logits).all():
        raise FloatingPointError("Non-finite query logits")
    log_class = F.log_softmax(class_logits, dim=-1)
    log_change = log_class[..., 1, None, None]
    log_no_object = log_class[..., 0, None, None]
    log_event = log_change + F.logsigmoid(mask_logits)
    log_not_event = torch.logaddexp(log_no_object, log_change + F.logsigmoid(-mask_logits))
    prefix = torch.cat((torch.zeros_like(log_not_event[:, :1]),
                        torch.cumsum(log_not_event[:, :-1], dim=1)), dim=1)
    log_any = torch.logsumexp(prefix + log_event, dim=1, keepdim=True)
    log_none = log_not_event.sum(dim=1, keepdim=True)
    logits = log_any - log_none
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite noisy-OR aggregation result")
    return logits


aggregate_query_logits = noisy_or_query_logits


def _semantic_inference(self, class_logits, mask_logits):
    if class_logits.dtype != torch.float32 or mask_logits.dtype != torch.float32:
        raise TypeError("CDMask-BCEVariant query tensors must remain FP32")
    if class_logits.ndim != 3 or class_logits.shape[1] != 5:
        raise ValueError("Expected the original five-query CDMask decoder")
    return noisy_or_query_logits(class_logits, mask_logits)


def bind_variant_readout(author_model):
    """Change this instance only; preserve every official parameter and buffer."""
    head = getattr(author_model, "decoderhead", None)
    if head is None or not callable(getattr(head, "semantic_inference", None)):
        raise RuntimeError("Expected official CDMask decoderhead.semantic_inference")
    state_before = set(author_model.state_dict())
    parameter_ids = {key: id(value) for key, value in author_model.named_parameters()}
    head.semantic_inference = MethodType(_semantic_inference, head)
    if (state_before != set(author_model.state_dict()) or parameter_ids !=
            {key: id(value) for key, value in author_model.named_parameters()}):
        raise RuntimeError("Readout binding changed the official model state")


def load_seaformer_pretraining(backbone, path):
    """Verify one immutable asset snapshot and load the complete backbone strictly."""
    path = Path(path).expanduser().resolve(strict=True)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != ASSET_SHA256:
        raise RuntimeError(f"SeaFormer pretrained SHA256 mismatch: {path}; no random fallback")
    # This is the exact hash-pinned user asset. Its training tar may contain
    # metadata beyond weights; deserialize only after the byte-level check.
    checkpoint = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("state_dict"), Mapping):
        raise RuntimeError("SeaFormer asset must contain state_dict as in the official loader")
    source = dict(checkpoint["state_dict"])
    target = backbone.state_dict()
    if set(source) != set(target) or not target:
        raise RuntimeError("SeaFormer pretrained keys differ from complete official backbone")
    for key, expected in target.items():
        actual = source[key]
        if (not isinstance(actual, torch.Tensor) or actual.shape != expected.shape
                or actual.dtype != expected.dtype):
            raise RuntimeError(f"SeaFormer pretrained shape/dtype mismatch: {key}")
        if actual.is_floating_point() and (actual.dtype != torch.float32 or not torch.isfinite(actual).all()):
            raise RuntimeError(f"SeaFormer pretrained non-FP32/non-finite tensor: {key}")
    # Validate all keys before modifying any tensor; no prefix stripping,
    # filtering, strict=False, or catch-and-random-initialize path is allowed.
    backbone.load_state_dict(source, strict=True)
    loaded = backbone.state_dict()
    if any(not torch.equal(loaded[key].detach().cpu(), value) for key, value in source.items()):
        raise RuntimeError("SeaFormer pretrained tensors failed exact post-load verification")
    count = sum(value.numel() for value in target.values())
    return {"enabled": True, "asset_io": True,
        "asset": {"path": str(path), "sha256": digest, "bytes": len(data),
                  "deserialization": "Hash-verified immutable snapshot, original training-tar metadata allowed"},
        "load_report": {"loaded_tensors": len(target), "total_tensors": len(target),
                        "loaded_numel": count, "total_numel": count, "loaded_numel_fraction": 1.0,
                        "parameter_tensors": len(dict(backbone.named_parameters())),
                        "buffer_tensors": len(dict(backbone.named_buffers())),
                        "missing_keys": [], "unexpected_keys": [],
                        "verification": "Every complete SeaFormer parameter/buffer exactly equals the pinned asset after strict loading"}}


def _inside(path, root):
    try:
        Path(path).resolve().relative_to(root)
        return True
    except ValueError:
        return False


def _check_namespace(root):
    for name, module in list(sys.modules.items()):
        if module is None or not any(name == p or name.startswith(p + ".")
                                     for p in ("rscd", "utils", "loss_util")):
            continue
        paths = list(getattr(module, "__path__", []))
        if getattr(module, "__file__", None):
            paths.append(module.__file__)
        if not paths or any(not _inside(path, root) for path in paths):
            raise RuntimeError(f"Conflicting official package {name}: {paths}; use a fresh process")


@contextmanager
def _official_context(root):
    _check_namespace(root)
    previous = Path.cwd()
    previous_entries = set(sys.path)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)
    try:
        yield
        _check_namespace(root)
    finally:
        sys.path[:] = [str((root / value).resolve()) if value and value not in previous_entries
                      and not Path(value).is_absolute() else value for value in sys.path]
        os.chdir(previous)


@contextmanager
def _without_constructor_pretraining(backbone_module):
    original = backbone_module.SeaFormer_L
    parameters = inspect.signature(original).parameters
    if "pretrained" not in parameters or "weights" not in parameters:
        raise RuntimeError("Official SeaFormer_L factory API differs from the audited source")
    def factory(*args, **kwargs):
        if args:
            raise RuntimeError("Unexpected positional SeaFormer_L constructor arguments")
        kwargs["pretrained"] = False
        return original(**kwargs)
    backbone_module.SeaFormer_L = factory
    try:
        yield
    finally:
        backbone_module.SeaFormer_L = original


def _plain(value):
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _build_author(official, pretrained):
    provenance = source_manifest(official)
    if pretrained and not (official / WEIGHTS).is_file():
        raise FileNotFoundError(f"Required existing SeaFormer initializer missing: {official / WEIGHTS}")
    with _official_context(official):
        Config = importlib.import_module("utils.config").Config
        build_model = importlib.import_module("rscd.models.build_model").build_model
        backbone_module = importlib.import_module("rscd.models.backbones.backbone")
        config = Config.fromfile(str(official / "configs/cdmask.py"))
        model_config = copy.deepcopy(config.model_config)
        if _plain(model_config) != EXPECTED_MODEL_CONFIG:
            raise RuntimeError("Official CDMask model configuration differs from audited five-query architecture")
        with _without_constructor_pretraining(backbone_module):
            author = build_model(model_config)
    if not isinstance(author, nn.Module):
        raise TypeError("Official builder must return nn.Module")
    initialization = {"enabled": False, "asset_io": False,
                      "reason": "Resume/evaluation constructs architecture then strictly restores the full task checkpoint"}
    if pretrained:
        # Do this AFTER all author constructors have completed initialization.
        initialization = load_seaformer_pretraining(author.backbone.backbone, official / WEIGHTS)
    bind_variant_readout(author)
    binaries = {}
    for name, module in list(sys.modules.items()):
        if "MultiScaleDeformableAttention" in name or name == "mmcv._ext":
            path = getattr(module, "__file__", None)
            if path and Path(path).is_file():
                binaries[name] = {"path": str(Path(path).resolve()), "sha256": sha256(path)}
    return author, {**provenance, "initialization": initialization,
                    "runtime_extension_modules": binaries}


class CDMaskCommonBCEDice(nn.Module):
    def __init__(self, pretrained_backbone=True):
        super().__init__()
        if _OFFICIAL_ROOT is None or _INPUT_SIZE is None:
            raise RuntimeError("Call configure(official_root, input_size) first")
        if not isinstance(pretrained_backbone, bool):
            raise TypeError("pretrained_backbone must be Boolean")
        self.input_size = _INPUT_SIZE
        self.author_model, self.details = _build_author(_OFFICIAL_ROOT, pretrained_backbone)
        self.register_buffer("_mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)
        self.details.update({
            "method": METHOD, "method_variant": True,
            "architecture": "Official complete SeaFormer-L + TFF + five-query CDMask decoder, unchanged trainable tensors",
            "input_size": self.input_size, "input_resize_or_crop": False,
            "normalization": {"input": "RGB/255", "mean": list(MEAN), "std": list(STD), "applications": 1},
            "aggregation_formula": "p=1-product_q(1-softmax(class_logits_q)[1]*sigmoid(mask_logits_q)); logit=logp-log(1-p)",
            "aggregation_computation": "log(any)=logsumexp(log(event_q)+exclusive_cumsum(log(no_event_q))); no subtraction from 1",
            "aggregation_is_author_readout": False, "aggregation_independence_claim": False,
            "no_object_semantics": "Query no-object class only; never used as a pixel-background class",
            "semantic_readout_binding": "This model instance only; upstream files and classes unchanged",
            "author_mask_logit_upsampling": "Retained original x4 bilinear, align_corners=False before aggregation",
            "loss": "External common 0.5 BCEWithLogits + 0.5 per-image soft Dice, epsilon=1e-6",
            "native_loss_preserved": False, "native_loss_constructed": False,
            "matching_supervision": False, "auxiliary_supervision": False,
            "additional_parameters": 0, "pretrained_backbone_initialization": pretrained_backbone,
            "parameters": sum(value.numel() for value in self.parameters()),
            "validation_scope": "Requires target-environment native CUDA deformable-attention forward/backward check"})

    def forward(self, x):
        expected = (6, self.input_size, self.input_size)
        if not isinstance(x, torch.Tensor) or x.ndim != 4 or tuple(x.shape[1:]) != expected:
            raise ValueError(f"Expected native [N,6,{self.input_size},{self.input_size}] paired RGB")
        if x.dtype != torch.float32:
            raise TypeError("CDMask-BCEVariant requires FP32 input; disable AMP")
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("Expected finite RGB/255 input in [0,1]; do not normalize externally")
        outputs = self.author_model((x[:, :3] - self._mean) / self._std,
                                    (x[:, 3:] - self._mean) / self._std)
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 2:
            raise RuntimeError("Expected original author return structure [main, query_outputs]")
        logits = outputs[0]
        if (not isinstance(logits, torch.Tensor) or logits.shape != (x.shape[0], 1, self.input_size, self.input_size)
                or logits.device != x.device or logits.dtype != torch.float32):
            raise RuntimeError("CDMask-BCEVariant must return native-size FP32 one-channel logits")
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite CDMask-BCEVariant logits")
        return logits


def factory(root, official=None, input_size=256, pretrained=True):
    configure(official or Path(root) / "baselines/CDMask_CLCD/official", input_size)
    return CDMaskCommonBCEDice(pretrained_backbone=pretrained)


build = factory
