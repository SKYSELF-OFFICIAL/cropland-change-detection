"""ResNet18-pretrained *variants* of FC-Siam-Diff and SNUNet-CD.

These are newly adapted architectures, NOT pretrained versions of the unchanged
author networks. Both replace the original convolutional encoder with one shared
torchvision ResNet18. The original stem stride and max-pooling are preserved.

FCSiamDiffR18 retains a T2 bottleneck and absolute-difference skip connections.
SNUNetCDR18 retains the five-level dense nested connections and ECAM rule from
Kaiyu Li's SNUNet implementation (MIT, see THIRD_PARTY_NOTICES/SNUNet_LICENSE).
Its decoder widths are adapted to the actual ResNet18 feature pyramid.

Pretraining is local-file-only and fail-closed. All official ResNet18 parameters
and buffers are checked and strictly loaded before the unused classifier is
removed. No resized/repeated/reinitialized encoder tensors count as pretraining.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import resnet18


FEATURE_CHANNELS = (64, 64, 128, 256, 512)
FEATURE_STRIDES = (2, 4, 8, 16, 32)
ARCHITECTURE_VERSION = "r18_encoder_variants_v1_20261111"
# Only this known official ImageNet artifact may use the legacy pickle loader.
TRUSTED_LEGACY_SHA256 = "5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_resnet18(path: str, expected_sha256: str):
    """Validate the complete canonical torchvision state before loading it."""
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"ResNet18 pretraining file is missing: {source}")
    expected = expected_sha256.lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("An explicit complete SHA256 is required for pretraining")
    actual = _sha256(source)
    if actual != expected:
        raise ValueError(f"ResNet18 weight SHA256 mismatch: {actual} != {expected}")
    # PyTorch >=2.6 rejects weights_only=True for this original tar-format
    # checkpoint. The digest above is checked BEFORE deserialization; arbitrary
    # caller-supplied digests do not authorize the unrestricted legacy loader.
    # Do not catch a load error and retry all files with weights_only=False.
    trusted_legacy = actual == TRUSTED_LEGACY_SHA256
    state = torch.load(source, map_location="cpu", weights_only=not trusted_legacy)
    if not isinstance(state, Mapping) or not all(isinstance(k, str) for k in state):
        raise TypeError("Expected the canonical torchvision ResNet18 state dictionary")
    net = resnet18(weights=None)
    target = net.state_dict()
    missing, extra = sorted(set(target) - set(state)), sorted(set(state) - set(target))
    # torchvision's original ImageNet1K weights predate these integer BN
    # counters. They are not learned tensors or running moments. The only
    # permitted schema migration is to create missing counters as integer zero.
    absent_counters = [key for key in missing if key.endswith(".num_batches_tracked")]
    illegal_missing = sorted(set(missing) - set(absent_counters))
    if illegal_missing or extra:
        raise ValueError(f"ResNet18 state mismatch: missing={illegal_missing}, extra={extra}")
    state = dict(state)
    for key in absent_counters:
        state[key] = torch.zeros_like(target[key])
    for key, expected_tensor in target.items():
        value = state[key]
        if not isinstance(value, Tensor):
            raise TypeError(f"ResNet18 state entry is not a tensor: {key}")
        if value.shape != expected_tensor.shape or value.dtype != expected_tensor.dtype:
            raise ValueError(f"ResNet18 shape/dtype mismatch: {key}: "
                             f"{value.shape}/{value.dtype} vs "
                             f"{expected_tensor.shape}/{expected_tensor.dtype}")
        if value.is_floating_point() and not torch.isfinite(value).all():
            raise ValueError(f"Non-finite pretrained ResNet18 tensor: {key}")
    net.load_state_dict(state, strict=True)
    info = {
        "enabled": True,
        "loaded": True,
        "scheme": "torchvision legacy ResNet18 ImageNet-1K (official resnet18-5c106cde)",
        "source_file": str(source),
        "source_sha256": actual,
        "deserialization": "pinned official legacy tar; weights_only=False" if trusted_legacy else "weights_only=True",
        "strict_complete_state_loaded_after_documented_counter_migration": True,
        "classification_state_keys": len(target),
        "excluded_from_segmentation": ["fc.weight", "fc.bias"],
        "encoder_parameter_coverage": 1.0,
        "encoder_running_mean_var_coverage": 1.0,
        "initialized_legacy_bn_integer_counters": absent_counters,
        "encoder_tensor_transformations": "none",
    }
    return net, info


class SharedResNet18Encoder(nn.Module):
    """Actual ResNet18 stages, keeping their original state-dictionary names."""
    def __init__(self, net: nn.Module):
        super().__init__()
        for name in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4"):
            setattr(self, name, getattr(net, name))

    def forward(self, x: Tensor):
        stem = self.relu(self.bn1(self.conv1(x)))
        s1 = self.layer1(self.maxpool(stem))
        s2 = self.layer2(s1)
        s3 = self.layer3(s2)
        s4 = self.layer4(s3)
        return stem, s1, s2, s3, s4


class _R18Variant(nn.Module):
    METHOD = "abstract"

    def __init__(self, in_channels=6, out_channels=1, pretrained_backbone=True,
                 pretrained_path="", expected_sha256="", normalize_input=True,
                 return_aux=False):
        super().__init__()
        if in_channels != 6 or out_channels != 1:
            raise ValueError("The common binary-change adapter requires in_channels=6, out_channels=1")
        if not normalize_input:
            raise ValueError("Supply RGB/255 and normalize once inside the adapter")
        if return_aux:
            raise ValueError("This adapter exposes only the primary binary logit")
        if pretrained_backbone:
            if not pretrained_path:
                raise ValueError("pretrained_path is mandatory; no random fallback or download")
            net, initialization = _load_resnet18(pretrained_path, expected_sha256)
        else:
            net = resnet18(weights=None)
            initialization = {
                "enabled": False,
                "loaded": False,
                "scheme": "full task checkpoint must be restored by the caller",
                "source_file": None,
                "source_sha256": None,
                "encoder_parameter_coverage": None,
                "encoder_running_mean_var_coverage": None,
            }
        self.encoder = SharedResNet18Encoder(net)
        initialization["encoder_parameter_count"] = sum(p.numel() for p in self.encoder.parameters())
        initialization["encoder_state_keys"] = len(self.encoder.state_dict())
        parameter_tensors = len(list(self.encoder.parameters()))
        initialization["load_report"] = {
            "scope": "encoder trainable parameter tensors, excluding buffers and classification head",
            "loaded_tensors": parameter_tensors if pretrained_backbone else 0,
            "total_tensors": parameter_tensors,
            "loaded_numel_fraction": 1.0 if pretrained_backbone else 0.0,
            "running_moments": "all strictly loaded" if pretrained_backbone else "pending full task checkpoint",
        }
        self.initialization_info = initialization
        self.details = {
            "method": self.METHOD,
            "architecture_version": ARCHITECTURE_VERSION,
            "native_author_architecture": False,
            "encoder": "shared torchvision ResNet18, original strides and pooling",
            "feature_channels": list(FEATURE_CHANNELS),
            "feature_strides": list(FEATURE_STRIDES),
            "initialization": initialization,
            "input": "N x 6 x H x W, T1 RGB then T2 RGB, float32 [0,1]",
            "input_normalization": "ImageNet mean/std exactly once inside adapter",
            "output": "N x 1 x H x W raw binary logits; no output sigmoid",
            "additional_supervision": False,
        }
        self.register_buffer("input_mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("input_std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1), persistent=False)

    def _encode(self, x: Tensor):
        if x.ndim != 4 or x.shape[1] != 6 or x.dtype != torch.float32:
            raise ValueError("Expected FP32 N6 RGB/255 input")
        if min(x.shape[-2:]) < 32 or any(size % 32 for size in x.shape[-2:]):
            raise ValueError("Native input dimensions must be positive multiples of 32, with no adapter resizing")
        t1 = (x[:, :3] - self.input_mean) / self.input_std
        t2 = (x[:, 3:] - self.input_mean) / self.input_std
        return self.encoder(t1), self.encoder(t2)

    @staticmethod
    def _restore(logits: Tensor, x: Tensor):
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


class _DifferenceDecode(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.refine = nn.Sequential(
            nn.Conv2d(out_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, lower, difference):
        up = self.up(lower)
        if up.shape[-2:] != difference.shape[-2:]:
            raise ValueError("Inconsistent ResNet18 pyramid dimensions")
        return self.refine(torch.cat((up, difference), dim=1))


class FCSiamDiffR18(_R18Variant):
    """R18 encoder variant preserving T2 bottleneck plus difference skip fusion."""
    METHOD = "FC-Siam-Diff-R18"

    def __init__(self, in_channels=6, out_channels=1, pretrained_backbone=True,
                 pretrained_path="", expected_sha256="", normalize_input=True,
                 return_aux=False):
        super().__init__(in_channels, out_channels, pretrained_backbone, pretrained_path,
                         expected_sha256, normalize_input, return_aux)
        self.decode4 = _DifferenceDecode(512, 256, 256)
        self.decode3 = _DifferenceDecode(256, 128, 128)
        self.decode2 = _DifferenceDecode(128, 64, 64)
        self.decode1 = _DifferenceDecode(64, 64, 64)
        self.predict = nn.Conv2d(64, 1, kernel_size=1)
        self.details.update(
            retained_design="shared temporal encoder; T2 deepest feature; absolute-difference multiscale skips",
            modified_design="ResNet18 five-scale encoder; channel-adapted 4-stage transpose-convolution decoder; "
                            "one-channel head; bilinear logit restoration; no original decoder Dropout2d",
            source_design="FC-Siam-Diff (Daudt et al., ICIP 2018), adapted architecture",
        )

    def forward(self, x: Tensor):
        a, b = self._encode(x)
        u = self.decode4(b[4], (a[3] - b[3]).abs())
        u = self.decode3(u, (a[2] - b[2]).abs())
        u = self.decode2(u, (a[1] - b[1]).abs())
        u = self.decode1(u, (a[0] - b[0]).abs())
        return self._restore(self.predict(u), x)


class _NestedBlock(nn.Module):
    """SNUNet conv_block_nested: conv1 identity added after conv2 BN."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.conv1(x)
        x = self.activation(self.bn1(identity))
        return self.activation(self.bn2(self.conv2(x)) + identity)


class _ChannelAttention(nn.Module):
    def __init__(self, channels, ratio):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(channels, channels // ratio, 1, bias=False)
        self.fc2 = nn.Conv2d(channels // ratio, channels, 1, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        return torch.sigmoid(self.fc2(self.relu(self.fc1(self.avg_pool(x)))) +
                             self.fc2(self.relu(self.fc1(self.max_pool(x)))))


class SNUNetCDR18(_R18Variant):
    """R18 encoder variant retaining SNUNet's dense nested graph and ECAM."""
    METHOD = "SNUNet-CD-R18"

    def __init__(self, in_channels=6, out_channels=1, pretrained_backbone=True,
                 pretrained_path="", expected_sha256="", normalize_input=True,
                 return_aux=False):
        super().__init__(in_channels, out_channels, pretrained_backbone, pretrained_path,
                         expected_sha256, normalize_input, return_aux)
        channels = FEATURE_CHANNELS
        self.blocks, self.ups = nn.ModuleDict(), nn.ModuleDict()
        for column in range(1, 5):
            for level in range(5 - column):
                key = f"{level}_{column}"
                self.blocks[key] = _NestedBlock((column + 1) * channels[level] + channels[level + 1],
                                                channels[level])
                self.ups[key] = nn.ConvTranspose2d(channels[level + 1], channels[level + 1], 2, stride=2)
        self.ca = _ChannelAttention(4 * channels[0], ratio=16)
        self.ca1 = _ChannelAttention(channels[0], ratio=4)
        self.predict = nn.Conv2d(4 * channels[0], 1, 1)
        # Match SNUNet's decoder Conv2d/BN initialization, but NEVER reinitialize
        # the pretrained encoder by walking self.modules().
        for block in (self.blocks, self.ca, self.ca1, self.predict):
            for module in block.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                elif isinstance(module, nn.BatchNorm2d):
                    nn.init.constant_(module.weight, 1)
                    nn.init.constant_(module.bias, 0)
        self.details.update(
            retained_design="five-level dense nested temporal concatenation; T2 deepest seed; original ECAM rule",
            modified_design="ResNet18 encoder; nested widths 64,64,128,256,512; half-resolution ECAM/head; "
                            "one-channel head and bilinear logit restoration",
            source_design="SNUNet-CD/SNUNet_ECAM (Fang et al.), adapted architecture",
            source_commit="aed3f1833f3d9d3eccba8c894fd097f358b5329e",
            source_license="MIT; THIRD_PARTY_NOTICES/SNUNet_LICENSE",
        )

    def forward(self, x: Tensor):
        a, b = self._encode(x)
        nodes = {}
        for column in range(1, 5):
            for level in range(5 - column):
                key = f"{level}_{column}"
                lower = b[level + 1] if column == 1 else nodes[(level + 1, column - 1)]
                up = self.ups[key](lower)
                if up.shape[-2:] != a[level].shape[-2:]:
                    raise ValueError("Inconsistent nested pyramid dimensions")
                prior = [nodes[(level, j)] for j in range(1, column)]
                nodes[(level, column)] = self.blocks[key](torch.cat([a[level], b[level], *prior, up], dim=1))
        highest = [nodes[(0, column)] for column in range(1, 5)]
        concatenated = torch.cat(highest, dim=1)
        intra = torch.stack(highest, dim=0).sum(dim=0)
        enhanced = self.ca(concatenated) * (concatenated + self.ca1(intra).repeat(1, 4, 1, 1))
        return self._restore(self.predict(enhanced), x)
