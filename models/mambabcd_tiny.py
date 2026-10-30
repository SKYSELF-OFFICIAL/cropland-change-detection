"""CLCD adapter for official-path ChangeMamba MambaBCD-Tiny."""
import torch
import torch.nn as nn

from changedetection.models.ChangeMambaBCD import ChangeMambaBCD


MAMBABCD_TINY_KWARGS = dict(
    patch_size=4,
    in_chans=3,
    num_classes=1000,
    depths=[2, 2, 4, 2],
    dims=96,
    ssm_d_state=1,
    ssm_ratio=2.0,
    ssm_rank_ratio=2.0,
    ssm_dt_rank='auto',
    ssm_act_layer='silu',
    ssm_conv=3,
    ssm_conv_bias=False,
    ssm_drop_rate=0.0,
    ssm_init='v0',
    forward_type='v3noz',
    mlp_ratio=4.0,
    mlp_act_layer='gelu',
    mlp_drop_rate=0.0,
    drop_path_rate=0.2,
    patch_norm=True,
    norm_layer='ln',
    downsample_version='v3',
    patchembed_version='v2',
    gmlp=False,
    use_checkpoint=False,
)


class MambaBCDTinyAdapter(nn.Module):
    """
    Input : [B, 6, H, W] = RGB(T1) || RGB(T2)
    Core  : ChangeMamba MambaBCD-Tiny, native 2-class logits
    Output: [B, 1, H, W] binary logit = z_change - z_unchanged

    sigmoid(z_change-z_unchanged) equals the 2-class softmax probability
    assigned to the change class, so this interface is mathematically
    equivalent for binary evaluation.
    """
    def __init__(self, in_channels=6, out_channels=1, pretrained=None):
        super().__init__()
        if in_channels != 6 or out_channels != 1:
            raise ValueError('MambaBCDTinyAdapter expects in_channels=6 and out_channels=1.')
        self.core = ChangeMambaBCD(pretrained=pretrained, **MAMBABCD_TINY_KWARGS)

    @staticmethod
    def two_class_to_binary(logits2):
        if logits2.ndim != 4 or logits2.shape[1] != 2:
            raise ValueError(f'Expected [B,2,H,W], got {tuple(logits2.shape)}')
        return logits2[:, 1:2] - logits2[:, 0:1]

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError(f'Expected [B,6,H,W], got {tuple(x.shape)}')
        pre = x[:, :3]
        post = x[:, 3:6]
        logits2 = self.core(pre, post)
        return self.two_class_to_binary(logits2)


def build_mambabcd_tiny(pretrained=None):
    return MambaBCDTinyAdapter(pretrained=pretrained)
