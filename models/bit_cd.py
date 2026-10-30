# -*- coding: utf-8 -*-
"""
BIT-CD adapter for the user's unified CLCD framework.

Model:
    BIT = Bitemporal Image Transformer
    Standard official variant used here:
        base_transformer_pos_s4_dd8

Core configuration:
    - ResNet-18 backbone
    - resnet_stages_num = 4
    - semantic token length = 4 per temporal image
    - learned token positional embedding
    - Transformer encoder depth = 1
    - Transformer decoder depth = 8
    - heads = 8
    - dim = 32
    - encoder dim_head = 64
    - decoder dim_head = 64

Unified interface:
    Input : [B, 6, H, W] = concat(T1_RGB, T2_RGB)
    Output: [B, 1, H, W] binary raw logits

The original BIT head predicts two raw class logits.  The adapter converts
those two logits into one binary logit:
    z_binary = z_change - z_unchanged
so sigmoid(z_binary) exactly equals the two-class softmax probability of
the change class.

The Transformer / decoder helpers follow the official BIT_CD implementation.
The ResNet-18 backbone follows the custom BIT implementation rather than
modern torchvision's BasicBlock dilation rules, avoiding incompatibilities
with replace_stride_with_dilation=[False, True, True].
"""

import warnings
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.hub import load_state_dict_from_url


# =====================================================================
# Official-style helper blocks
# =====================================================================

class TwoLayerConv2d(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                stride=1,
                bias=False,
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
                stride=1,
            ),
        )


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x


class Residual2(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, x2, **kwargs):
        return self.fn(x, x2, **kwargs) + x


class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(self.norm(x), **kwargs)


class PreNorm2(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(self, x, x2, **kwargs):
        return self.fn(self.norm(x), self.norm(x2), **kwargs)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class CrossAttention(nn.Module):
    def __init__(
        self,
        dim,
        heads=8,
        dim_head=64,
        dropout=0.0,
        softmax=True,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim ** -0.5
        self.softmax = softmax

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, m, mask=None):
        h = self.heads
        q = self.to_q(x)
        k = self.to_k(m)
        v = self.to_v(m)

        b, nq, _ = q.shape
        _, nk, _ = k.shape

        q = q.view(b, nq, h, -1).transpose(1, 2)
        k = k.view(b, nk, h, -1).transpose(1, 2)
        v = v.view(b, nk, h, -1).transpose(1, 2)

        dots = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale

        if mask is not None:
            raise NotImplementedError(
                "BIT-CD adapter does not use attention masks."
            )

        if self.softmax:
            attn = dots.softmax(dim=-1)
        else:
            attn = dots

        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = out.transpose(1, 2).contiguous().view(b, nq, -1)
        return self.to_out(out)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim ** -0.5

        self.to_qkv = nn.Linear(
            dim,
            inner_dim * 3,
            bias=False,
        )
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, mask=None):
        if mask is not None:
            raise NotImplementedError(
                "BIT-CD adapter does not use attention masks."
            )

        h = self.heads
        b, n, _ = x.shape
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)

        q = q.view(b, n, h, -1).transpose(1, 2)
        k = k.view(b, n, h, -1).transpose(1, 2)
        v = v.view(b, n, h, -1).transpose(1, 2)

        dots = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale
        attn = dots.softmax(dim=-1)

        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = out.transpose(1, 2).contiguous().view(b, n, -1)
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        dropout,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])

        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Residual(
                            PreNorm(
                                dim,
                                Attention(
                                    dim,
                                    heads=heads,
                                    dim_head=dim_head,
                                    dropout=dropout,
                                ),
                            )
                        ),
                        Residual(
                            PreNorm(
                                dim,
                                FeedForward(
                                    dim,
                                    mlp_dim,
                                    dropout=dropout,
                                ),
                            )
                        ),
                    ]
                )
            )

    def forward(self, x, mask=None):
        for attn, ff in self.layers:
            x = attn(x, mask=mask)
            x = ff(x)
        return x


class TransformerDecoder(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        dropout,
        softmax=True,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])

        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Residual2(
                            PreNorm2(
                                dim,
                                CrossAttention(
                                    dim,
                                    heads=heads,
                                    dim_head=dim_head,
                                    dropout=dropout,
                                    softmax=softmax,
                                ),
                            )
                        ),
                        Residual(
                            PreNorm(
                                dim,
                                FeedForward(
                                    dim,
                                    mlp_dim,
                                    dropout=dropout,
                                ),
                            )
                        ),
                    ]
                )
            )

    def forward(self, x, m, mask=None):
        for attn, ff in self.layers:
            x = attn(x, m, mask=mask)
            x = ff(x)
        return x


# =====================================================================
# BIT custom ResNet-18 backbone
# =====================================================================

RESNET18_URL = (
    "https://download.pytorch.org/models/"
    "resnet18-5c106cde.pth"
)


def conv3x3(
    in_planes,
    out_planes,
    stride=1,
    groups=1,
    dilation=1,
):
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=dilation,
        groups=groups,
        bias=False,
        dilation=dilation,
    )


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=1,
        stride=stride,
        bias=False,
    )


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes,
        planes,
        stride=1,
        downsample=None,
        groups=1,
        base_width=64,
        dilation=1,
        norm_layer=None,
    ):
        super().__init__()

        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        if groups != 1 or base_width != 64:
            raise ValueError(
                "BasicBlock only supports groups=1 "
                "and base_width=64."
            )

        # Matches the BIT repository's custom ResNet behavior.
        if dilation > 1:
            dilation = 1

        self.conv1 = conv3x3(
            inplanes,
            planes,
            stride,
        )
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = conv3x3(
            planes,
            planes,
        )
        self.bn2 = norm_layer(planes)

        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return self.relu(out)


class BITResNet18(nn.Module):
    def __init__(
        self,
        pretrained=True,
        replace_stride_with_dilation=(False, True, True),
    ):
        super().__init__()

        self.inplanes = 64
        self.dilation = 1
        self.groups = 1
        self.base_width = 64
        norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer

        self.conv1 = nn.Conv2d(
            3,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        self.bn1 = norm_layer(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1,
        )

        self.layer1 = self._make_layer(
            BasicBlock,
            64,
            2,
        )
        self.layer2 = self._make_layer(
            BasicBlock,
            128,
            2,
            stride=2,
            dilate=replace_stride_with_dilation[0],
        )
        self.layer3 = self._make_layer(
            BasicBlock,
            256,
            2,
            stride=2,
            dilate=replace_stride_with_dilation[1],
        )
        self.layer4 = self._make_layer(
            BasicBlock,
            512,
            2,
            stride=2,
            dilate=replace_stride_with_dilation[2],
        )

        # Keep the classification layers so official ResNet-18
        # ImageNet state_dict can be loaded strictly.
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, 1000)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        if pretrained:
            try:
                state = load_state_dict_from_url(
                    RESNET18_URL,
                    progress=True,
                    map_location="cpu",
                )
                self.load_state_dict(state, strict=True)
            except Exception as exc:
                warnings.warn(
                    "Could not load ImageNet ResNet-18 weights. "
                    "BIT-CD will continue with random backbone "
                    f"initialization. Reason: {exc}"
                )

    def _make_layer(
        self,
        block,
        planes,
        blocks,
        stride=1,
        dilate=False,
    ):
        norm_layer = self._norm_layer
        downsample = None
        previous_dilation = self.dilation

        if dilate:
            self.dilation *= stride
            stride = 1

        if (
            stride != 1
            or self.inplanes != planes * block.expansion
        ):
            downsample = nn.Sequential(
                conv1x1(
                    self.inplanes,
                    planes * block.expansion,
                    stride,
                ),
                norm_layer(planes * block.expansion),
            )

        layers = [
            block(
                self.inplanes,
                planes,
                stride,
                downsample,
                self.groups,
                self.base_width,
                previous_dilation,
                norm_layer,
            )
        ]

        self.inplanes = planes * block.expansion

        for _ in range(1, blocks):
            layers.append(
                block(
                    self.inplanes,
                    planes,
                    groups=self.groups,
                    base_width=self.base_width,
                    dilation=self.dilation,
                    norm_layer=norm_layer,
                )
            )

        return nn.Sequential(*layers)


# =====================================================================
# BIT core
# =====================================================================

class BASE_Transformer(nn.Module):
    """
    Standard BIT:
    ResNet-18 + semantic tokenizer + transformer encoder/decoder
    + bitemporal feature differencing + small CNN classifier.
    """

    def __init__(
        self,
        input_nc=3,
        output_nc=2,
        with_pos="learned",
        resnet_stages_num=4,
        token_len=4,
        enc_depth=1,
        dec_depth=8,
        dim_head=64,
        decoder_dim_head=64,
        decoder_softmax=True,
        pretrained=True,
        normalize_input=True,
    ):
        super().__init__()

        if input_nc != 3:
            raise ValueError("BIT expects RGB input (3 channels).")

        self.normalize_input = normalize_input

        self.register_buffer(
            "imagenet_mean",
            torch.tensor(
                [0.485, 0.456, 0.406],
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor(
                [0.229, 0.224, 0.225],
                dtype=torch.float32,
            ).view(1, 3, 1, 1),
            persistent=False,
        )

        self.resnet = BITResNet18(
            pretrained=pretrained,
            replace_stride_with_dilation=(
                False,
                True,
                True,
            ),
        )

        self.resnet_stages_num = resnet_stages_num
        if self.resnet_stages_num != 4:
            raise ValueError(
                "This adapter is fixed to the standard "
                "base_transformer_pos_s4 configuration "
                "(resnet_stages_num=4)."
            )

        self.upsamplex2 = nn.Upsample(
            scale_factor=2,
            mode="nearest",
        )
        self.upsamplex4 = nn.Upsample(
            scale_factor=4,
            mode="bilinear",
            align_corners=False,
        )

        # layer3 output = 256 channels for stage_num=4
        self.conv_pred = nn.Conv2d(
            256,
            32,
            kernel_size=3,
            padding=1,
        )

        self.token_len = token_len
        self.conv_a = nn.Conv2d(
            32,
            token_len,
            kernel_size=1,
            padding=0,
            bias=False,
        )

        dim = 32
        mlp_dim = 2 * dim

        self.with_pos = with_pos
        if with_pos == "learned":
            self.pos_embedding = nn.Parameter(
                torch.randn(
                    1,
                    token_len * 2,
                    dim,
                )
            )
        elif with_pos is None:
            self.pos_embedding = None
        else:
            raise ValueError(
                f"Unsupported with_pos={with_pos!r}"
            )

        self.transformer = Transformer(
            dim=dim,
            depth=enc_depth,
            heads=8,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=0.0,
        )

        self.transformer_decoder = TransformerDecoder(
            dim=dim,
            depth=dec_depth,
            heads=8,
            dim_head=decoder_dim_head,
            mlp_dim=mlp_dim,
            dropout=0.0,
            softmax=decoder_softmax,
        )

        self.classifier = TwoLayerConv2d(
            in_channels=32,
            out_channels=output_nc,
        )

        self._init_non_backbone_weights()

    def _init_non_backbone_weights(self):
        """
        Initialize BIT-specific layers without overwriting a pretrained
        ResNet-18 backbone.
        """
        modules = [
            self.conv_pred,
            self.conv_a,
            self.transformer,
            self.transformer_decoder,
            self.classifier,
        ]

        for root in modules:
            for m in root.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.normal_(m.weight, 0.0, 0.02)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0.0)
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0.0, 0.02)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0.0)
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.normal_(m.weight, 1.0, 0.02)
                    nn.init.constant_(m.bias, 0.0)

    def _normalize(self, x):
        if not self.normalize_input:
            return x
        return (
            (x - self.imagenet_mean.to(dtype=x.dtype))
            / self.imagenet_std.to(dtype=x.dtype)
        )

    def forward_single(self, x):
        x = self._normalize(x)

        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)

        # Standard BIT stage-4 setup upsamples the 1/8 feature to 1/4.
        x = self.upsamplex2(x)
        return self.conv_pred(x)

    def _forward_semantic_tokens(self, x):
        b, c, h, w = x.shape

        spatial_attention = self.conv_a(x)
        spatial_attention = spatial_attention.view(
            b,
            self.token_len,
            -1,
        )
        spatial_attention = torch.softmax(
            spatial_attention,
            dim=-1,
        )

        feat = x.view(b, c, -1)
        return torch.einsum(
            "bln,bcn->blc",
            spatial_attention,
            feat,
        )

    def _forward_transformer(self, tokens):
        if self.pos_embedding is not None:
            tokens = tokens + self.pos_embedding
        return self.transformer(tokens)

    def _forward_transformer_decoder(self, x, memory):
        b, c, h, w = x.shape

        x_seq = x.flatten(2).transpose(1, 2)
        x_seq = self.transformer_decoder(
            x_seq,
            memory,
        )

        return (
            x_seq.transpose(1, 2)
            .contiguous()
            .view(b, c, h, w)
        )

    def forward(self, x1, x2):
        out_h, out_w = x1.shape[-2:]

        x1 = self.forward_single(x1)
        x2 = self.forward_single(x2)

        token1 = self._forward_semantic_tokens(x1)
        token2 = self._forward_semantic_tokens(x2)

        tokens = torch.cat(
            [token1, token2],
            dim=1,
        )
        tokens = self._forward_transformer(tokens)
        token1, token2 = tokens.chunk(2, dim=1)

        x1 = self._forward_transformer_decoder(
            x1,
            token1,
        )
        x2 = self._forward_transformer_decoder(
            x2,
            token2,
        )

        x = torch.abs(x1 - x2)
        x = self.upsamplex4(x)
        x = self.classifier(x)

        # Be robust to image sizes that are not exact multiples of 4.
        if x.shape[-2:] != (out_h, out_w):
            x = F.interpolate(
                x,
                size=(out_h, out_w),
                mode="bilinear",
                align_corners=False,
            )

        return x


class BIT_CD_Adapter(nn.Module):
    """
    Unified CLCD adapter.

    Input:
        [B,6,H,W] = T1 RGB + T2 RGB
    Output:
        [B,1,H,W] binary logits
    """

    def __init__(
        self,
        in_channels=6,
        out_channels=1,
        pretrained=True,
        normalize_input=True,
    ):
        super().__init__()

        if in_channels != 6:
            raise ValueError(
                "BIT_CD_Adapter expects concatenated "
                "T1/T2 RGB input with 6 channels."
            )
        if out_channels != 1:
            raise ValueError(
                "BIT_CD_Adapter outputs one binary "
                "logit channel."
            )

        self.core = BASE_Transformer(
            input_nc=3,
            output_nc=2,
            with_pos="learned",
            resnet_stages_num=4,
            token_len=4,
            enc_depth=1,
            dec_depth=8,
            dim_head=64,
            decoder_dim_head=64,
            decoder_softmax=True,
            pretrained=pretrained,
            normalize_input=normalize_input,
        )

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 6:
            raise ValueError(
                f"Expected [B,6,H,W], got {tuple(x.shape)}"
            )

        x1 = x[:, :3]
        x2 = x[:, 3:6]

        logits2 = self.core(x1, x2)

        # Exact two-class softmax -> binary sigmoid conversion.
        return logits2[:, 1:2] - logits2[:, 0:1]


BIT_CD = BIT_CD_Adapter


if __name__ == "__main__":
    model = BIT_CD_Adapter(
        pretrained=False,
        normalize_input=True,
    )
    model.eval()

    with torch.no_grad():
        inp = torch.rand(1, 6, 256, 256)
        out = model(inp)

    print("input :", tuple(inp.shape))
    print("output:", tuple(out.shape))
