"""Original CD-Lamba network with a differentiable one-logit training interface.

No original criterion, optimizer, dataset, or inference min-max normalization is
constructed. The common trainer applies BCEWithLogits + per-image soft Dice.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.machinery
import importlib.util
import inspect
import json
import os
import sys
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
WEIGHTS = 'rscd/models/backbones/review_pretrain/SeaFormer_L_cls_79.9.pth.tar'
REQUIRED_SOURCES = (
    'configs/cdlamba.py', 'utils/config.py', 'utils/build.py', 'utils/util.py',
    'rscd/models/build_model.py', 'rscd/models/backbones/cdlamba.py',
    'rscd/models/backbones/seaformer_vmanba.py',
    'rscd/models/backbones/cdloma.py', 'rscd/models/decoderheads/detector.py',
)
EXPECTED_MODEL_CONFIG = {
    'backbone': {'type': 'cdlamba', 'channels': [64, 128, 192, 256]},
    'decoderhead': {'type': 'changedetector', 'in_channel': 640},
}
_OFFICIAL_ROOT = None
_INPUT_SIZE = None


def _sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def source_manifest(root):
    """Read-only provenance; hashing does not import or execute official code.

Missing pretrained weights are recorded as missing. Fresh construction refuses
this condition; a resume never loads or downloads initialization weights.
"""
    root = Path(root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    for name in REQUIRED_SOURCES:
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    # The upstream registry imports other model and loss modules eagerly. Record
    # that source dependency tree, even though no native loss is instantiated.
    paths = set(root / name for name in REQUIRED_SOURCES)
    for folder in ('configs', 'utils', 'rscd'):
        for path in (root / folder).rglob('*.py'):
            if '__pycache__' not in path.parts and path.is_file():
                paths.add(path)
    weights = root / WEIGHTS
    record = {
        'official_root': str(root),
        'source_sha256': {p.relative_to(root).as_posix(): _sha256(p)
                          for p in sorted(paths)},
        'source_scope': 'Python sources in configs, utils and rscd; observed hashes, not an upstream authenticity certificate',
        'expected_pretrained_path': str(weights),
        'pretrained_file_exists': weights.is_file(),
        'pretrained_sha256': _sha256(weights) if weights.is_file() else None,
        'expected_model_config': copy.deepcopy(EXPECTED_MODEL_CONFIG),
    }
    json.dumps(record, allow_nan=False)
    return record


def configure(official_root: Path, input_size: int) -> None:
    global _OFFICIAL_ROOT, _INPUT_SIZE
    if input_size not in (256, 512):
        raise ValueError('CD-Lamba adapter accepts native 256 or 512 inputs only.')
    root = Path(official_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    _OFFICIAL_ROOT, _INPUT_SIZE = root, int(input_size)


def _inside(path, root):
    try:
        Path(path).resolve().relative_to(root)
        return True
    except ValueError:
        return False


def _check_namespace(root):
    for name, module in list(sys.modules.items()):
        if module is None or not any(name == p or name.startswith(p + '.')
                                     for p in ('rscd', 'utils', 'loss_util')):
            continue
        paths = list(getattr(module, '__path__', []))
        if getattr(module, '__file__', None):
            paths.append(module.__file__)
        if not paths or any(not _inside(path, root) for path in paths):
            raise RuntimeError(f'Conflicting package {name}: {paths}. Start a fresh Python process.')


def _bind_official_package(name, root):
    """Resolve an official top-level package without namespace aggregation.

    The project and the official tree can both contain a namespace named
    ``utils``. A normal import merges those directories even when the official
    tree comes first on sys.path. Resolve only against the official root and
    pin namespace search locations as ordinary lists, so later sys.path or cwd
    changes cannot silently add the project's directory again. Normal packages
    still execute their actual __init__.py.
    """
    spec = importlib.machinery.PathFinder.find_spec(name, [str(root)])
    if spec is None or spec.submodule_search_locations is None:
        raise ImportError(f'Official package {name!r} not found below {root}')
    locations = [str(Path(path).resolve()) for path in spec.submodule_search_locations]
    if not locations or any(not _inside(path, root) for path in locations):
        raise RuntimeError(f'Official package {name!r} escapes its root: {locations}')
    if spec.origin is not None and not _inside(spec.origin, root):
        raise RuntimeError(f'Official package {name!r} has a foreign origin: {spec.origin}')

    is_namespace = spec.loader is None
    existing = sys.modules.get(name)
    if existing is not None:
        # The caller has already checked every loaded package and submodule.
        # Never remove or re-execute an existing concrete module to hide a
        # conflict; only make a genuine, already validated namespace static.
        existing_spec = getattr(existing, '__spec__', None)
        if (is_namespace and existing_spec is not None
                and existing_spec.origin is None
                and not getattr(existing, '__file__', None)):
            existing.__path__ = locations
            existing_spec.submodule_search_locations = locations
        return

    module = importlib.util.module_from_spec(spec)
    if is_namespace:
        module.__path__ = locations
        module.__spec__.submodule_search_locations = locations
    sys.modules[name] = module
    try:
        if not is_namespace:
            spec.loader.exec_module(module)
    except BaseException:
        if sys.modules.get(name) is module:
            del sys.modules[name]
        raise


@contextmanager
def _official_context(root):
    _check_namespace(root)
    previous = Path.cwd()
    previous_entries = set(sys.path)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)
    try:
        _bind_official_package('utils', root)
        _bind_official_package('rscd', root)
        yield
        _check_namespace(root)
    finally:
        # build_model appends relative "rscd" to sys.path. Keep its actual
        # meaning after restoring the caller's working directory.
        sys.path[:] = [str((root / p).resolve()) if p and p not in previous_entries and not Path(p).is_absolute()
                       else p for p in sys.path]
        os.chdir(previous)


def _plain(value):
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


@contextmanager
def _backbone_factory(module, pretrained, weights):
    original = module.SeaFormer_L
    parameters = inspect.signature(original).parameters
    if 'pretrained' not in parameters or 'weights' not in parameters:
        raise RuntimeError('SeaFormer_L API changed: expected pretrained and weights arguments.')

    def factory(*args, **kwargs):
        if args:
            raise RuntimeError('Unexpected positional SeaFormer_L arguments.')
        kwargs['pretrained'] = bool(pretrained)
        kwargs['weights'] = str(weights)
        return original(**kwargs)

    module.SeaFormer_L = factory
    try:
        yield
    finally:
        module.SeaFormer_L = original


def _build_official(root, pretrained):
    provenance = source_manifest(root)
    weights = root / WEIGHTS
    if pretrained and not weights.is_file():
        raise FileNotFoundError(
            f'Fresh CD-Lamba needs the existing SeaFormer pretrained checkpoint: {weights}. '
            'No random-initialization fallback or download is performed.')
    if not torch.cuda.is_available():
        raise RuntimeError('Original CD-Lamba creates CUDA state-space modules; CUDA is required.')
    with _official_context(root):
        Config = importlib.import_module('utils.config').Config
        build_model = importlib.import_module('rscd.models.build_model').build_model
        backbone = importlib.import_module('rscd.models.backbones.cdlamba')
        cfg = Config.fromfile(str(root / 'configs/cdlamba.py'))
        model_config = copy.deepcopy(cfg.model_config)
        if _plain(model_config) != EXPECTED_MODEL_CONFIG:
            raise RuntimeError('Official CD-Lamba model_config differs from the reviewed full network; no model constructed.')
        with _backbone_factory(backbone, pretrained, weights):
            model = build_model(model_config)
        # Intentionally no build_loss, original optimizer, or original dataset.
    if not isinstance(model, nn.Module):
        raise TypeError('Official build_model did not return torch.nn.Module.')
    details = {
        'method': 'CDLamba', 'architecture': 'original cdlamba + changedetector',
        'model_config': copy.deepcopy(EXPECTED_MODEL_CONFIG),
        'pretrained_backbone': bool(pretrained),
        'pretrained_backbone_path': str(weights) if pretrained else None,
        'pretrained_backbone_sha256': provenance['pretrained_sha256'] if pretrained else None,
        'initialization_note': 'Fresh uses pretrained=True; resume constructs with False then loads the complete training checkpoint strictly.',
        'official_sources': provenance,
        'original_loss_constructed': False,
        'official_optimizer_used': False,
        'official_dataset_used': False,
    }
    return model, details


class CDLambaBCEDice(nn.Module):
    def __init__(self, pretrained_backbone: bool = True):
        super().__init__()
        if _OFFICIAL_ROOT is None or _INPUT_SIZE is None:
            raise RuntimeError('Call configure(official_root, input_size) before constructing CD-Lamba.')
        if not isinstance(pretrained_backbone, bool):
            raise TypeError('pretrained_backbone must be a boolean.')
        self.input_size = _INPUT_SIZE
        self.model, self.details = _build_official(_OFFICIAL_ROOT, pretrained_backbone)
        self.register_buffer('_mean', torch.tensor(MEAN).reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer('_std', torch.tensor(STD).reshape(1, 3, 1, 1), persistent=False)
        self.details.update({
            'input_size': self.input_size, 'resize': False,
            'normalization': {'external': 'RGB/255', 'mean': MEAN, 'std': STD, 'applications': 1},
            'training_output': 'logits[:,1:2] - logits[:,0:1]; no sigmoid or detach',
            'probability_identity': 'sigmoid(logit1-logit0) = softmax(two_class_logits)[:,1:2]',
            'loss': 'common trainer: 0.5 BCEWithLogits + 0.5 per-image soft Dice, eps=1e-6',
            'official_native_loss_preserved': False,
        })

    def forward(self, x):
        expected = (6, self.input_size, self.input_size)
        if not isinstance(x, torch.Tensor) or x.ndim != 4 or tuple(x.shape[1:]) != expected:
            raise ValueError(f'Expected N,6,{self.input_size},{self.input_size} RGB/255 input.')
        if not x.is_floating_point() or x.dtype != torch.float32:
            raise TypeError('The common FP32 recipe requires float32 input.')
        if not torch.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError('Input must be finite RGB/255 in [0,1]; do not normalize externally.')
        t1, t2 = x[:, :3], x[:, 3:]
        logits = self.model((t1 - self._mean) / self._std,
                            (t2 - self._mean) / self._std)
        shape = (x.shape[0], 2, self.input_size, self.input_size)
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != shape:
            raise RuntimeError(f'Original CD-Lamba must return two-class full-size logits {shape}.')
        if logits.device != x.device or not torch.isfinite(logits).all():
            raise FloatingPointError('Invalid CD-Lamba output device or non-finite logits.')
        if logits.dtype != torch.float32:
            raise TypeError('CD-Lamba output is not FP32; disable AMP for this recipe.')
        return logits[:, 1:2] - logits[:, 0:1]
