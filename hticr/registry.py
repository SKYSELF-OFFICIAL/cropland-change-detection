"""Lazy entry points for the paper models. Preserve the original state keys."""
import hashlib
import json
from importlib import import_module
from pathlib import Path

VARIANTS = {
    "V0": ("siam_resnet18_fpn", "SiameseResNet18FPN"),
    "V1": ("a1_2d3d_fusion", "A1_Siam_2D3D_Fusion"),
    "V2": ("a2_bidirectional_temporal", "A2_BidirectionalTemporalFusion"),
    "V3": ("a3_disagreement_reliability", "A3_DisagreementReliabilityFusion"),
    "V4": ("a5_r18_a3init_cap", "A5_R18_A3InitCap"),
    "V5": ("a5_pvt_a3init_cap", "A5_PVT_A3InitCap"),
    "V5-no-Q": ("a5_pvt_cap_no_q", "A5_PVT_CapNoQ"),
}
BASELINES = {
    "FC-Siam-Diff-R18": ("r18_adapters", "FCSiamDiffR18"),
    "SNUNet-CD-R18": ("r18_adapters", "SNUNetCDR18"),
    "ChangeFormerV6": ("changeformer_adapter", "ChangeFormerCommon"),
    "ChangeViT-S": ("changevit_adapter", "ChangeViTSCommon"),
    "SwinEADFormer": ("swin.adapter", "SwinEADFormerControlled"),
    "CDMask-BCEVariant": ("cdmask.adapter", "CDMaskCommonBCEDice"),
    "CD-Lamba": ("cdlamba_adapter", "CDLambaBCEDice"),
}
EXTERNAL = {
    "SwinEADFormer": "EAD-Former",
    "CDMask-BCEVariant": "rschange",
    "CD-Lamba": "rschange",
}
_BASE = Path(__file__).resolve().parent / "baselines"


def verify_external(name, official_root=None):
    """Check the Git blob IDs of the external snapshot before any model import."""
    if name not in EXTERNAL:
        raise ValueError(f"{name} does not need an external source tree")
    root = Path(official_root or Path("external") / EXTERNAL[name]).expanduser().resolve()
    swin = name == "SwinEADFormer"
    path = _BASE / ("swin/UPSTREAM_LOCK.json" if swin else "rschange_sources.json")
    lock = json.loads(path.read_text(encoding="utf-8"))
    checked = 0
    for rel, expected in lock["git_blob_sha1"].items():
        if swin and not (rel.startswith("models/") and rel.endswith(".py")):
            continue
        source = root / rel
        if not source.is_file():
            raise FileNotFoundError(f"{source} is missing. See docs/BASELINES.md")
        data = source.read_bytes()
        blob = b"blob " + str(len(data)).encode("ascii") + b"\x00" + data
        if hashlib.sha1(blob).hexdigest() != expected:
            raise ValueError(f"Source differs from {lock['commit']}: {source}")
        checked += 1
    if not checked:
        raise ValueError("Empty source lock")
    return {"root": str(root), "commit": lock["commit"], "files": checked}


def build_model(name="HTICR-Net", *, size=256, pretrained=False,
                weights_dir="pretrained", official_root=None):
    """Build a model for [N,6,H,W] RGB/255 pairs. Pretraining is opt-in."""
    if size not in (256, 512):
        raise ValueError("Choose a native input size of 256 or 512")
    if not isinstance(pretrained, bool):
        raise TypeError("pretrained must be a boolean")
    if name == "HTICR-Net":
        name = "V5"
    if name in VARIANTS:
        module, cls = VARIANTS[name]
        constructor = getattr(import_module(f".variants.{module}", __package__), cls)
        if name in ("V5", "V5-no-Q"):
            return constructor(pretrained_backbone=pretrained)
        return constructor(pretrained=pretrained)
    if name not in BASELINES:
        raise ValueError(f"Unknown model {name!r}. Run python -m hticr --list")
    module, cls = BASELINES[name]
    adapter = import_module(f".baselines.{module}", __package__)
    constructor = getattr(adapter, cls)
    weights = Path(weights_dir).expanduser().resolve()
    if name in EXTERNAL:
        root = Path(verify_external(name, official_root)["root"])
        if name == "CD-Lamba" and pretrained:
            from .baselines.cdmask.adapter import ASSET_SHA256
            asset = root / adapter.WEIGHTS
            if hashlib.sha256(asset.read_bytes()).hexdigest() != ASSET_SHA256:
                raise ValueError(f"Unexpected SeaFormer-L weight file: {asset}")
        adapter.configure(root, size)
    elif module == "r18_adapters":
        return constructor(pretrained_backbone=pretrained,
                           pretrained_path=str(weights / "resnet18-5c106cde.pth"),
                           expected_sha256=adapter.TRUSTED_LEGACY_SHA256)
    elif name == "ChangeFormerV6":
        adapter.configure(Path.cwd(), size, pretrained_path=weights / adapter.ASSET_NAME)
    elif name == "ChangeViT-S":
        adapter.configure(Path.cwd(), size, weights_dir=weights)
    return constructor(pretrained_backbone=pretrained)
