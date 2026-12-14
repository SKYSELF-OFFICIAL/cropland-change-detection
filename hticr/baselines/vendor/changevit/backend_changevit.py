"""Pinned ChangeViT model and encoder initialization helpers."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import torch

UPSTREAM_COMMIT = "165422b341a52b3d30c18696667900d4c9c01482"
UPSTREAM_REPOSITORY = "https://github.com/zhuduowang/ChangeViT"
ASSETS = {
    "dinov2_vits14_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
    "resnet18-5c106cde.pth": "https://download.pytorch.org/models/resnet18-5c106cde.pth",
}
# SHA256 of the author-linked files downloaded directly from these official
# HTTPS endpoints during this package's preparation on 2026-11-08.
ASSET_SHA256 = {
    "dinov2_vits14_pretrain.pth": "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
    "resnet18-5c106cde.pth": "5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8",
}
DEFAULT_WEIGHTS = Path("pretrained/changevit")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def weights_directory() -> Path:
    return Path(os.environ.get("CHANGEVIT_WEIGHTS", str(DEFAULT_WEIGHTS))).expanduser().resolve()


def _check_namespace(root: Path) -> None:
    for name, module in tuple(sys.modules.items()):
        if module is None or not (name == "model" or name.startswith("model.")):
            continue
        filename = getattr(module, "__file__", None)
        locations = [Path(filename)] if filename else [Path(p) for p in getattr(module, "__path__", ())]
        if not locations or any(not p.resolve().is_relative_to(root) for p in locations):
            raise RuntimeError(f"ChangeViT namespace conflict: {name} was already imported outside {root}; use a fresh Python process")


def import_model(root: Path):
    root = Path(root).resolve(strict=True)
    _check_namespace(root)
    # The model uses ordinary tensor batches; xFormers is unnecessary. Avoid an
    # installed optional package silently selecting a different execution path.
    os.environ["XFORMERS_DISABLED"] = "1"
    root_string = str(root)
    if root_string in sys.path:
        sys.path.remove(root_string)
    sys.path.insert(0, root_string)
    importlib.invalidate_caches()
    from model.trainer import Trainer
    from model.utils import BCEDiceLoss
    _check_namespace(root)
    return Trainer, BCEDiceLoss


def read_state(path: Path) -> dict[str, torch.Tensor]:
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing pretrained asset {path}; run prepare_assets.py first")
    # Deserialize a single immutable byte snapshot: the fallback must load
    # exactly the bytes whose digest was verified, not a subsequently replaced
    # pathname. Only the pinned official legacy ResNet18 asset may use it.
    import tempfile
    payload = path.read_bytes()
    expected_digest = ASSET_SHA256.get(path.name)
    digest = hashlib.sha256(payload).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise RuntimeError(f"Pretrained asset SHA256 mismatch before loading: {path}")
    # Legacy PyTorch .tar loading requires a real file descriptor, not BytesIO.
    with tempfile.TemporaryFile() as stream:
        stream.write(payload)
        del payload
        stream.seek(0)
        try:
            state = torch.load(stream, map_location="cpu", weights_only=True)
        except RuntimeError as exc:
            is_verified_legacy_resnet = (
                path.name == "resnet18-5c106cde.pth"
                and digest == ASSET_SHA256["resnet18-5c106cde.pth"]
                and "weights_only=True" in str(exc)
                and "legacy .tar format" in str(exc)
            )
            if not is_verified_legacy_resnet:
                raise
            print("[COMPAT] Verified official ResNet18 SHA256; loading its legacy .tar checkpoint", flush=True)
            stream.seek(0)
            state = torch.load(stream, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or not state or any(not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in state.items()):
        raise TypeError(f"Expected an unwrapped tensor state dictionary: {path}")
    for key, value in state.items():
        if value.is_floating_point() and not torch.isfinite(value).all().item():
            raise FloatingPointError(f"Non-finite pretrained tensor {path.name}:{key}")
    return state


def load_dino_initialization(vit: torch.nn.Module, state: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Exactly reproduce the author's intentional DINO-to-ChangeViT omissions."""
    target = vit.state_dict()
    skipped = {"pos_embed", "patch_embed.proj.weight"}
    extra = {"cls_token"} | {f"blocks.{i}.ls{j}.gamma" for i in range(12) for j in (1, 2)}
    expected_source = set(target) | extra
    if set(state) != expected_source:
        raise ValueError(f"DINOv2-S checkpoint keys differ: missing={sorted(expected_source-set(state))}, extra={sorted(set(state)-expected_source)}")
    for key in set(target) - skipped:
        if state[key].shape != target[key].shape:
            raise ValueError(f"DINO tensor shape mismatch {key}: {tuple(state[key].shape)} vs {tuple(target[key].shape)}")
    expected_shapes = {"pos_embed": (1, 1370, 384), "patch_embed.proj.weight": (384, 3, 14, 14), "cls_token": (1, 1, 384)}
    expected_shapes.update({k: (384,) for k in extra if k != "cls_token"})
    for key, shape in expected_shapes.items():
        if tuple(state[key].shape) != shape:
            raise ValueError(f"Unexpected DINOv2-S source tensor {key}: {tuple(state[key].shape)}, expected {shape}")
    merged = {key: target[key] if key in skipped else state[key] for key in target}
    vit.load_state_dict(merged, strict=True)
    return {"loaded_tensors": len(target) - len(skipped), "intentionally_fresh": sorted(skipped), "not_used_by_author_architecture": sorted(extra), "strict_reconstructed_load": True}


def load_resnet_initialization(resnet: torch.nn.Module, state: dict[str, torch.Tensor]) -> dict[str, Any]:
    target = resnet.state_dict()
    missing = set(target) - set(state)
    extra = set(state) - set(target)
    if extra or any(not key.endswith(".num_batches_tracked") for key in missing):
        raise ValueError(f"ResNet18 checkpoint mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    merged = {}
    for key, value in target.items():
        if key in state:
            if state[key].shape != value.shape:
                raise ValueError(f"ResNet18 tensor shape mismatch: {key}")
            merged[key] = state[key]
        else:
            merged[key] = torch.zeros_like(value)
    resnet.load_state_dict(merged, strict=True)
    return {"loaded_tensors": len(state), "legacy_bn_counters_initialized_zero": sorted(missing), "strict_load": True}


def asset_records(directory: Path, require_manifest: bool = True) -> dict[str, Any]:
    directory = Path(directory)
    manifest_path = directory / "asset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    if require_manifest and manifest is None:
        raise FileNotFoundError(f"Missing {manifest_path}; run prepare_assets.py to verify and record the assets")
    if manifest is not None and (manifest.get("schema") != "changevit-assets-v1" or set(manifest.get("files", {})) != set(ASSETS)):
        raise ValueError("Invalid ChangeViT asset manifest")
    records = {}
    for name, url in ASSETS.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(path)
        record = {"path": str(path.resolve()), "sha256": sha256(path), "bytes": path.stat().st_size, "expected_official_url": url}
        if record["sha256"] != ASSET_SHA256[name]:
            raise RuntimeError(f"Pretrained asset does not match the fixed official-file SHA256: {path}; expected {ASSET_SHA256[name]}, got {record['sha256']}")
        if manifest is not None:
            previous = manifest["files"][name]
            if previous.get("sha256") != record["sha256"] or previous.get("bytes") != record["bytes"] or previous.get("expected_official_url") != url:
                raise RuntimeError(f"Pretrained asset changed since verification: {path}")
            record["acquisition"] = previous.get("acquisition", "unknown")
        records[name] = record
    return records


class Config(dict):
    def as_dict(self):
        return dict(self)


def parse_config(official_root: Path, input_size: int, seed: int, pretrained: bool = True) -> Config:
    root = Path(official_root).expanduser().resolve(strict=True)
    if int(input_size) not in (256, 512):
        raise ValueError("This protocol requires native CLCD512 or PX-CLCD256")
    for rel in ("model/encoder.py", "model/decoder.py", "model/trainer.py", "model/utils.py", "model/resnet.py", "model/layers/attention.py"):
        if not (root / rel).is_file():
            raise FileNotFoundError(root / rel)
    provenance_path = root.parent / "PROVENANCE.json"
    if not provenance_path.is_file():
        raise FileNotFoundError(f"Missing reviewed source provenance: {provenance_path}")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("commit") != UPSTREAM_COMMIT:
        raise RuntimeError("ChangeViT source commit differs from the reviewed package")
    for relative, expected_hash in provenance["implementation_files"].items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path) != expected_hash:
            raise RuntimeError(f"Reviewed ChangeViT implementation file changed or missing: {relative}")
    return Config(model="ChangeViT-S", model_type="small", upstream_commit=UPSTREAM_COMMIT,
                  input_size=int(input_size), seed=int(seed), pretrained=bool(pretrained),
                  patch_size=16, positional_grid=[16, 16], encoder_width=384,
                  decoder_output="logits")
