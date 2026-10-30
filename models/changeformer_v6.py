# -*- coding: utf-8 -*-
"""
ChangeFormerV6 adapter for the user's unified CLCD framework.

Based on the ChangeFormerV6 code supplied by the user.

Preserved core:
- Siamese/shared Transformer encoder
- 4 multi-scale feature levels
- hierarchical convolutional difference decoder
- multi-scale intermediate prediction heads
- final full-resolution change prediction head
- V6 configuration:
    embed_dims = [64, 128, 320, 512]
    depths = [3, 3, 4, 3]
    num_heads = [1, 2, 4, 8]
    mlp_ratios = [4, 4, 4, 4]
    sr_ratios = [8, 4, 2, 1]
    drop_rate = 0.1
    attn_drop = 0.1
    drop_path_rate = 0.1
    decoder embedding_dim = 256

Unified interface:
    Input  : [B, 6, H, W] = concat(T1_RGB, T2_RGB)
    Output : [B, 1, H, W] binary raw logits

The original final head produces 2 raw class logits. We convert them to a
single binary logit:
    z_binary = z_change - z_unchanged
so sigmoid(z_binary) exactly equals the 2-class softmax change probability.

Important:
The user's unified loss treats tuple/list elements 2 and 3 as edge outputs.
Therefore this adapter returns ONLY the final ChangeFormerV6 prediction
instead of the auxiliary multi-scale predictions. The multi-scale decoder
itself is preserved; only supervision is unified to the final output.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Small utility layers
# ============================================================

def to_2tuple(x):
    if isinstance(x, tuple):
        return x
    return (x, x)


def drop_path(x, drop_prob=0.0, training=False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(
        shape, dtype=x.dtype, device=x.device
    )
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        return drop_path(
            x,
            self.drop_prob,
            self.training,
        )


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    return nn.init.trunc_normal_(
        tensor,
        mean=mean,
        std=std,
        a=a,
        b=b,
    )


class ConvLayer(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
    ):
        super().__init__()
        self.conv2d = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
        )

    def forward(self, x):
        return self.conv2d(x)


class UpsampleConvLayer(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride,
    ):
        super().__init__()
        self.conv2d = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=1,
        )

    def forward(self, x):
        return self.conv2d(x)


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvLayer(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.conv2 = ConvLayer(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out) * 0.1
        return out + residual


# ============================================================
# Transformer encoder blocks
# ============================================================

class DWConv(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.dwconv = nn.Conv2d(
            dim,
            dim,
            3,
            1,
            1,
            bias=True,
            groups=dim,
        )

    def forward(self, x, H, W):
        B, N, C = x.shape
        x = (
            x.transpose(1, 2)
            .reshape(B, C, H, W)
        )
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(
            in_features,
            hidden_features,
        )
        self.dwconv = DWConv(hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(
            hidden_features,
            out_features,
        )
        self.drop = nn.Dropout(drop)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = (
                m.kernel_size[0]
                * m.kernel_size[1]
                * m.out_channels
            )
            fan_out //= m.groups
            m.weight.data.normal_(
                0,
                math.sqrt(2.0 / fan_out),
            )
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = self.fc1(x)
        x = self.dwconv(x, H, W)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        sr_ratio=1,
    ):
        super().__init__()
        assert dim % num_heads == 0

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = (
            qk_scale
            if qk_scale is not None
            else head_dim ** -0.5
        )

        self.q = nn.Linear(
            dim,
            dim,
            bias=qkv_bias,
        )
        self.kv = nn.Linear(
            dim,
            dim * 2,
            bias=qkv_bias,
        )
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(
                dim,
                dim,
                kernel_size=sr_ratio,
                stride=sr_ratio,
            )
            self.norm = nn.LayerNorm(dim)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = (
                m.kernel_size[0]
                * m.kernel_size[1]
                * m.out_channels
            )
            fan_out //= m.groups
            m.weight.data.normal_(
                0,
                math.sqrt(2.0 / fan_out),
            )
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        B, N, C = x.shape

        q = (
            self.q(x)
            .reshape(
                B,
                N,
                self.num_heads,
                C // self.num_heads,
            )
            .permute(0, 2, 1, 3)
        )

        if self.sr_ratio > 1:
            x_ = (
                x.permute(0, 2, 1)
                .reshape(B, C, H, W)
            )
            x_ = (
                self.sr(x_)
                .reshape(B, C, -1)
                .permute(0, 2, 1)
            )
            x_ = self.norm(x_)
            kv = (
                self.kv(x_)
                .reshape(
                    B,
                    -1,
                    2,
                    self.num_heads,
                    C // self.num_heads,
                )
                .permute(2, 0, 3, 1, 4)
            )
        else:
            kv = (
                self.kv(x)
                .reshape(
                    B,
                    -1,
                    2,
                    self.num_heads,
                    C // self.num_heads,
                )
                .permute(2, 0, 3, 1, 4)
            )

        k, v = kv[0], kv[1]

        attn = (
            q @ k.transpose(-2, -1)
        ) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (
            (attn @ v)
            .transpose(1, 2)
            .reshape(B, N, C)
        )
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        sr_ratio=1,
    ):
        super().__init__()

        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            sr_ratio=sr_ratio,
        )

        self.drop_path = (
            DropPath(drop_path)
            if drop_path > 0.0
            else nn.Identity()
        )

        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = (
                m.kernel_size[0]
                * m.kernel_size[1]
                * m.out_channels
            )
            fan_out //= m.groups
            m.weight.data.normal_(
                0,
                math.sqrt(2.0 / fan_out),
            )
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x, H, W):
        x = x + self.drop_path(
            self.attn(self.norm1(x), H, W)
        )
        x = x + self.drop_path(
            self.mlp(self.norm2(x), H, W)
        )
        return x


class OverlapPatchEmbed(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=7,
        stride=4,
        in_chans=3,
        embed_dim=768,
    ):
        super().__init__()

        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size

        self.proj = nn.Conv2d(
            in_chans,
            embed_dim,
            kernel_size=patch_size,
            stride=stride,
            padding=(
                patch_size[0] // 2,
                patch_size[1] // 2,
            ),
        )
        self.norm = nn.LayerNorm(embed_dim)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = (
                m.kernel_size[0]
                * m.kernel_size[1]
                * m.out_channels
            )
            fan_out //= m.groups
            m.weight.data.normal_(
                0,
                math.sqrt(2.0 / fan_out),
            )
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, H, W


# ============================================================
# ChangeFormer V6 encoder
# ============================================================

class EncoderTransformerV3(nn.Module):
    def __init__(
        self,
        img_size=256,
        patch_size=7,
        in_chans=3,
        num_classes=2,
        embed_dims=(64, 128, 320, 512),
        num_heads=(1, 2, 4, 8),
        mlp_ratios=(4, 4, 4, 4),
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.1,
        attn_drop_rate=0.1,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        depths=(3, 3, 4, 3),
        sr_ratios=(8, 4, 2, 1),
    ):
        super().__init__()

        self.num_classes = num_classes
        self.depths = list(depths)
        self.embed_dims = list(embed_dims)

        self.patch_embed1 = OverlapPatchEmbed(
            img_size=img_size,
            patch_size=7,
            stride=4,
            in_chans=in_chans,
            embed_dim=embed_dims[0],
        )
        self.patch_embed2 = OverlapPatchEmbed(
            img_size=img_size // 4,
            patch_size=patch_size,
            stride=2,
            in_chans=embed_dims[0],
            embed_dim=embed_dims[1],
        )
        self.patch_embed3 = OverlapPatchEmbed(
            img_size=img_size // 8,
            patch_size=patch_size,
            stride=2,
            in_chans=embed_dims[1],
            embed_dim=embed_dims[2],
        )
        self.patch_embed4 = OverlapPatchEmbed(
            img_size=img_size // 16,
            patch_size=patch_size,
            stride=2,
            in_chans=embed_dims[2],
            embed_dim=embed_dims[3],
        )

        dpr = [
            x.item()
            for x in torch.linspace(
                0,
                drop_path_rate,
                sum(depths),
            )
        ]

        cur = 0
        self.block1 = nn.ModuleList(
            [
                Block(
                    dim=embed_dims[0],
                    num_heads=num_heads[0],
                    mlp_ratio=mlp_ratios[0],
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[cur + i],
                    norm_layer=norm_layer,
                    sr_ratio=sr_ratios[0],
                )
                for i in range(depths[0])
            ]
        )
        self.norm1 = norm_layer(embed_dims[0])

        cur += depths[0]
        self.block2 = nn.ModuleList(
            [
                Block(
                    dim=embed_dims[1],
                    num_heads=num_heads[1],
                    mlp_ratio=mlp_ratios[1],
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[cur + i],
                    norm_layer=norm_layer,
                    sr_ratio=sr_ratios[1],
                )
                for i in range(depths[1])
            ]
        )
        self.norm2 = norm_layer(embed_dims[1])

        cur += depths[1]
        self.block3 = nn.ModuleList(
            [
                Block(
                    dim=embed_dims[2],
                    num_heads=num_heads[2],
                    mlp_ratio=mlp_ratios[2],
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[cur + i],
                    norm_layer=norm_layer,
                    sr_ratio=sr_ratios[2],
                )
                for i in range(depths[2])
            ]
        )
        self.norm3 = norm_layer(embed_dims[2])

        cur += depths[2]
        self.block4 = nn.ModuleList(
            [
                Block(
                    dim=embed_dims[3],
                    num_heads=num_heads[3],
                    mlp_ratio=mlp_ratios[3],
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[cur + i],
                    norm_layer=norm_layer,
                    sr_ratio=sr_ratios[3],
                )
                for i in range(depths[3])
            ]
        )
        self.norm4 = norm_layer(embed_dims[3])

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = (
                m.kernel_size[0]
                * m.kernel_size[1]
                * m.out_channels
            )
            fan_out //= m.groups
            m.weight.data.normal_(
                0,
                math.sqrt(2.0 / fan_out),
            )
            if m.bias is not None:
                m.bias.data.zero_()

    @staticmethod
    def _run_stage(
        x,
        patch_embed,
        blocks,
        norm,
        B,
    ):
        x, H, W = patch_embed(x)

        for blk in blocks:
            x = blk(x, H, W)

        x = norm(x)
        x = (
            x.reshape(B, H, W, -1)
            .permute(0, 3, 1, 2)
            .contiguous()
        )
        return x

    def forward_features(self, x):
        B = x.shape[0]
        outs = []

        x = self._run_stage(
            x,
            self.patch_embed1,
            self.block1,
            self.norm1,
            B,
        )
        outs.append(x)

        x = self._run_stage(
            x,
            self.patch_embed2,
            self.block2,
            self.norm2,
            B,
        )
        outs.append(x)

        x = self._run_stage(
            x,
            self.patch_embed3,
            self.block3,
            self.norm3,
            B,
        )
        outs.append(x)

        x = self._run_stage(
            x,
            self.patch_embed4,
            self.block4,
            self.norm4,
            B,
        )
        outs.append(x)

        return outs

    def forward(self, x):
        return self.forward_features(x)


# ============================================================
# ChangeFormer V6 decoder
# ============================================================

class LinearEmbedding(nn.Module):
    def __init__(
        self,
        input_dim,
        embed_dim,
    ):
        super().__init__()
        self.proj = nn.Linear(
            input_dim,
            embed_dim,
        )

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        return self.proj(x)


def conv_diff(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        ),
        nn.ReLU(),
        nn.BatchNorm2d(out_channels),
        nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        ),
        nn.ReLU(),
    )


def make_prediction(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        ),
        nn.ReLU(),
        nn.BatchNorm2d(out_channels),
        nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
        ),
    )


class DecoderTransformerV3(nn.Module):
    def __init__(
        self,
        in_channels=(64, 128, 320, 512),
        embedding_dim=256,
        output_nc=2,
    ):
        super().__init__()

        self.in_channels = list(in_channels)
        self.embedding_dim = embedding_dim
        self.output_nc = output_nc

        c1, c2, c3, c4 = self.in_channels

        self.linear_c4 = LinearEmbedding(
            c4,
            embedding_dim,
        )
        self.linear_c3 = LinearEmbedding(
            c3,
            embedding_dim,
        )
        self.linear_c2 = LinearEmbedding(
            c2,
            embedding_dim,
        )
        self.linear_c1 = LinearEmbedding(
            c1,
            embedding_dim,
        )

        self.diff_c4 = conv_diff(
            2 * embedding_dim,
            embedding_dim,
        )
        self.diff_c3 = conv_diff(
            2 * embedding_dim,
            embedding_dim,
        )
        self.diff_c2 = conv_diff(
            2 * embedding_dim,
            embedding_dim,
        )
        self.diff_c1 = conv_diff(
            2 * embedding_dim,
            embedding_dim,
        )

        # Preserve V6 auxiliary heads even though the unified adapter
        # supervises only the final output.
        self.make_pred_c4 = make_prediction(
            embedding_dim,
            output_nc,
        )
        self.make_pred_c3 = make_prediction(
            embedding_dim,
            output_nc,
        )
        self.make_pred_c2 = make_prediction(
            embedding_dim,
            output_nc,
        )
        self.make_pred_c1 = make_prediction(
            embedding_dim,
            output_nc,
        )

        self.linear_fuse = nn.Sequential(
            nn.Conv2d(
                embedding_dim * 4,
                embedding_dim,
                kernel_size=1,
            ),
            nn.BatchNorm2d(embedding_dim),
        )

        self.convd2x = UpsampleConvLayer(
            embedding_dim,
            embedding_dim,
            kernel_size=4,
            stride=2,
        )
        self.dense_2x = nn.Sequential(
            ResidualBlock(embedding_dim)
        )

        self.convd1x = UpsampleConvLayer(
            embedding_dim,
            embedding_dim,
            kernel_size=4,
            stride=2,
        )
        self.dense_1x = nn.Sequential(
            ResidualBlock(embedding_dim)
        )

        self.change_probability = ConvLayer(
            embedding_dim,
            output_nc,
            kernel_size=3,
            stride=1,
            padding=1,
        )

    @staticmethod
    def _embed(feat, linear):
        n = feat.shape[0]
        y = (
            linear(feat)
            .permute(0, 2, 1)
            .reshape(
                n,
                -1,
                feat.shape[2],
                feat.shape[3],
            )
        )
        return y

    def forward(self, inputs1, inputs2):
        c1_1, c2_1, c3_1, c4_1 = inputs1
        c1_2, c2_2, c3_2, c4_2 = inputs2

        outputs = []

        # 1/32
        c4a = self._embed(
            c4_1,
            self.linear_c4,
        )
        c4b = self._embed(
            c4_2,
            self.linear_c4,
        )
        d4 = self.diff_c4(
            torch.cat((c4a, c4b), dim=1)
        )
        outputs.append(
            self.make_pred_c4(d4)
        )

        # 1/16
        c3a = self._embed(
            c3_1,
            self.linear_c3,
        )
        c3b = self._embed(
            c3_2,
            self.linear_c3,
        )
        d3 = self.diff_c3(
            torch.cat((c3a, c3b), dim=1)
        )
        d3 = d3 + F.interpolate(
            d4,
            size=d3.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        outputs.append(
            self.make_pred_c3(d3)
        )

        # 1/8
        c2a = self._embed(
            c2_1,
            self.linear_c2,
        )
        c2b = self._embed(
            c2_2,
            self.linear_c2,
        )
        d2 = self.diff_c2(
            torch.cat((c2a, c2b), dim=1)
        )
        d2 = d2 + F.interpolate(
            d3,
            size=d2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        outputs.append(
            self.make_pred_c2(d2)
        )

        # 1/4
        c1a = self._embed(
            c1_1,
            self.linear_c1,
        )
        c1b = self._embed(
            c1_2,
            self.linear_c1,
        )
        d1 = self.diff_c1(
            torch.cat((c1a, c1b), dim=1)
        )
        d1 = d1 + F.interpolate(
            d2,
            size=d1.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        outputs.append(
            self.make_pred_c1(d1)
        )

        target = d1.shape[-2:]
        d4_up = F.interpolate(
            d4,
            size=target,
            mode="bilinear",
            align_corners=False,
        )
        d3_up = F.interpolate(
            d3,
            size=target,
            mode="bilinear",
            align_corners=False,
        )
        d2_up = F.interpolate(
            d2,
            size=target,
            mode="bilinear",
            align_corners=False,
        )

        fused = self.linear_fuse(
            torch.cat(
                (
                    d4_up,
                    d3_up,
                    d2_up,
                    d1,
                ),
                dim=1,
            )
        )

        x = self.convd2x(fused)
        x = self.dense_2x(x)
        x = self.convd1x(x)
        x = self.dense_1x(x)

        final = self.change_probability(x)
        outputs.append(final)
        return outputs


# ============================================================
# ChangeFormer V6
# ============================================================

class ChangeFormerV6(nn.Module):
    def __init__(
        self,
        input_nc=3,
        output_nc=2,
        embed_dim=256,
    ):
        super().__init__()

        self.embed_dims = [
            64,
            128,
            320,
            512,
        ]
        self.depths = [
            3,
            3,
            4,
            3,
        ]
        self.embedding_dim = embed_dim

        self.Tenc_x2 = EncoderTransformerV3(
            img_size=256,
            patch_size=7,
            in_chans=input_nc,
            num_classes=output_nc,
            embed_dims=self.embed_dims,
            num_heads=[1, 2, 4, 8],
            mlp_ratios=[4, 4, 4, 4],
            qkv_bias=True,
            qk_scale=None,
            drop_rate=0.1,
            attn_drop_rate=0.1,
            drop_path_rate=0.1,
            norm_layer=partial_layer_norm(),
            depths=self.depths,
            sr_ratios=[8, 4, 2, 1],
        )

        self.TDec_x2 = DecoderTransformerV3(
            in_channels=self.embed_dims,
            embedding_dim=self.embedding_dim,
            output_nc=output_nc,
        )

    def forward(self, x1, x2):
        fx1 = self.Tenc_x2(x1)
        fx2 = self.Tenc_x2(x2)
        return self.TDec_x2(fx1, fx2)


def partial_layer_norm():
    """
    Equivalent to partial(nn.LayerNorm, eps=1e-6), but defined here
    without importing functools.partial into serialized model configs.
    """
    def make_norm(dim):
        return nn.LayerNorm(dim, eps=1e-6)
    return make_norm


class ChangeFormerV6Adapter(nn.Module):
    """
    Adapter to the unified CLCD interface.
    """

    def __init__(
        self,
        in_channels=6,
        out_channels=1,
        embed_dim=256,
    ):
        super().__init__()

        if in_channels != 6:
            raise ValueError(
                "ChangeFormerV6Adapter expects "
                "[T1_RGB,T2_RGB] concatenated to 6 channels."
            )
        if out_channels != 1:
            raise ValueError(
                "ChangeFormerV6Adapter outputs one binary logit."
            )

        self.core = ChangeFormerV6(
            input_nc=3,
            output_nc=2,
            embed_dim=embed_dim,
        )

    @staticmethod
    def two_class_to_binary(logits2):
        return (
            logits2[:, 1:2]
            - logits2[:, 0:1]
        )

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError(
                f"Expected [B,6,H,W], got {tuple(x.shape)}"
            )

        out_h, out_w = x.shape[-2:]
        x1 = x[:, :3]
        x2 = x[:, 3:6]

        outputs = self.core(x1, x2)

        # Official V6 decoder returns auxiliary predictions plus final map.
        final_logits2 = outputs[-1]

        if final_logits2.shape[-2:] != (out_h, out_w):
            final_logits2 = F.interpolate(
                final_logits2,
                size=(out_h, out_w),
                mode="bilinear",
                align_corners=False,
            )

        return self.two_class_to_binary(final_logits2)


ChangeFormer_CD = ChangeFormerV6Adapter


if __name__ == "__main__":
    model = ChangeFormerV6Adapter()
    model.eval()

    with torch.no_grad():
        x = torch.rand(1, 6, 128, 128)
        y = model(x)

    print("Input :", tuple(x.shape))
    print("Output:", tuple(y.shape))
