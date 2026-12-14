"""Observe and verify timm's real pretrained loading; never replace its weights.

Only the selected model instance's load_state_dict is temporarily instrumented.
Every model parameter must occur in the state passed by timm and equal it after
loading. The upstream checkpoint filter and features-only conversion stay in
timm. Failed downloads, mismatches and an absent loading call are fatal.
"""
from __future__ import annotations
import hashlib
import json
import threading
import torch

MODEL_NAME = 'swin_tiny_patch4_window7_224'
PRETRAINED_TAG = 'ms_in1k'
_LOCK = threading.RLock()

def pretrained_config():
    from timm.models import get_pretrained_cfg
    cfg = get_pretrained_cfg(MODEL_NAME + '.' + PRETRAINED_TAG)
    if cfg is None:
        raise RuntimeError('timm has no pinned Swin-T ms_in1k pretrained configuration')
    cfg = cfg.to_dict()
    if cfg.get('num_classes') != 1000 or cfg.get('tag') != PRETRAINED_TAG:
        raise RuntimeError('Unexpected pinned Swin-T pretrained configuration')
    if not (cfg.get('url') or cfg.get('hf_hub_id')) or cfg.get('custom_load'):
        raise RuntimeError('Expected standard timm state-dict pretrained source')
    return json.loads(json.dumps(cfg))

def tensor_digest(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f'Non-tensor pretrained state: {key}')
        value = value.detach().cpu().contiguous()
        if value.is_floating_point() and not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f'Nonfinite pretrained tensor: {key}')
        digest.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

def _validated_load(model, state, load, *args, allowed_missing=(), **kwargs):
    parameters = {k:v for k,v in model.named_parameters() if k not in allowed_missing}
    missing = sorted(set(parameters) - set(state))
    if missing:
        raise RuntimeError(f'Pretrained state omits model parameters: {missing}')
    for key, parameter in parameters.items():
        value = state[key]
        if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
            raise RuntimeError(f'Pretrained parameter shape mismatch: {key}')
        if value.dtype != parameter.dtype:
            raise RuntimeError(f'Pretrained parameter dtype mismatch: {key}')
        if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f'Nonfinite pretrained parameter: {key}')
    result = load(state, *args, **kwargs)
    if set(result.missing_keys) != set(allowed_missing) or result.unexpected_keys:
        raise RuntimeError(f'Incomplete timm pretrained load: {result}')
    actual = model.state_dict()
    for key in parameters:
        if not torch.equal(actual[key].detach().cpu(), state[key].detach().cpu()):
            raise RuntimeError(f'Pretrained parameter not applied exactly: {key}')
    return result, {'loaded_tensors': len(state), 'total_tensors': len(actual),
                    'loaded_parameter_tensors': len(parameters),
                    'loaded_parameter_numel': sum(p.numel() for p in parameters.values()),
                    'loaded_numel_fraction': 1.0, 'parameter_tensor_equality': True,
                    'unused_classification_parameters': sorted(allowed_missing),
                    'loaded_state_sha256': tensor_digest(state)}

def create_verified_backbone(original_timm, model_name, kwargs):
    import timm.models._builder as builder
    if model_name != MODEL_NAME:
        raise ValueError('Unexpected backbone')
    cfg = pretrained_config()
    kwargs = dict(kwargs, pretrained_cfg=PRETRAINED_TAG)
    enabled = kwargs.get('pretrained') is True
    if not enabled:
        return original_timm.create_model(model_name, **kwargs), {
            'enabled': False, 'asset_io': False, 'pretrained_cfg': cfg,
            'reason': 'Strict complete task checkpoint restoration; no pretrained asset read'}
    records = []
    with _LOCK:
        original_loader = builder.load_pretrained
        def observed_loader(model, *args, **loader_kwargs):
            original_load = model.load_state_dict
            had_override = 'load_state_dict' in model.__dict__
            override = model.__dict__.get('load_state_dict')
            def observed_state(state, *state_args, **state_kwargs):
                # timm drops this unused ImageNet classifier for features_only;
                # every parameter used by the returned backbone must still load.
                omitted = {'head.fc.weight', 'head.fc.bias'} - set(state)
                omitted &= set(dict(model.named_parameters()))
                result, report = _validated_load(model, state, original_load,
                                                 *state_args, allowed_missing=omitted, **state_kwargs)
                records.append(report)
                return result
            model.load_state_dict = observed_state
            try:
                return original_loader(model, *args, **loader_kwargs)
            finally:
                if had_override: model.load_state_dict = override
                else: delattr(model, 'load_state_dict')
        builder.load_pretrained = observed_loader
        try:
            backbone = original_timm.create_model(model_name, **kwargs)
        finally:
            builder.load_pretrained = original_loader
    if len(records) != 1:
        raise RuntimeError(f'Expected one verified timm pretrained state load, got {len(records)}')
    return backbone, {'enabled': True, 'asset_io': True, 'pretrained_cfg': cfg,
                      'source': 'timm pinned ms_in1k; original checkpoint filter preserved',
                      'load_report': records[0],
                      'returned_backbone_state_sha256': tensor_digest(backbone.state_dict()),
                      'fingerprint_scope': 'actual transformed tensor state; not downloaded file bytes'}
