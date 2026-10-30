import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# Patch Embedding
# ----------------------------
class PatchEmbed(nn.Module):
    def __init__(self, patch_size=16, in_chans=3, embed_dim=256):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim,
                              kernel_size=patch_size,
                              stride=patch_size)

    def forward(self, x):
        x = self.proj(x)  # [B, C, H/P, W/P]
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, N, C]
        return x, H, W


# ----------------------------
# Transformer Encoder Block
# ----------------------------
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads,
                                           dropout=drop,
                                           batch_first=True)
        self.norm2 = nn.LayerNorm(dim)

        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(drop)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x),
                          self.norm1(x),
                          self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


# ----------------------------
# Shared ViT Encoder
# ----------------------------
class ViTEncoder(nn.Module):
    def __init__(self, patch_size=16, in_chans=3,
                 embed_dim=256, depth=6, num_heads=8):
        super().__init__()
        self.patch_embed = PatchEmbed(patch_size, in_chans, embed_dim)
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x, H, W = self.patch_embed(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x, H, W


# ----------------------------
# Simple CNN Decoder
# ----------------------------
class SimpleDecoder(nn.Module):
    def __init__(self, in_dim, out_ch=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_dim, 128, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(128)
        self.conv2 = nn.Conv2d(128, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, out_ch, 1)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.conv3(x)
        return x


# ----------------------------
# BIT-CD (工程简化版)
# ----------------------------
class BIT_CD(nn.Module):
    """
    Bi-Temporal Image Transformer (simplified baseline)
    - 双分支共享 ViT encoder
    - token 级差分建模
    - CNN decoder 输出变化图

    接口：
        model = BIT_CD(in_channels=6, out_channels=1)
        logits = model(x)
    """

    def __init__(self,
                 in_channels=6,
                 out_channels=1,
                 patch_size=16,
                 embed_dim=256,
                 depth=6,
                 num_heads=8):
        super().__init__()

        assert in_channels % 2 == 0, "BIT expects concatenated bi-temporal inputs"

        self.in_channels = in_channels
        self.encoder = ViTEncoder(patch_size,
                                  in_chans=in_channels // 2,
                                  embed_dim=embed_dim,
                                  depth=depth,
                                  num_heads=num_heads)

        self.decoder = SimpleDecoder(embed_dim, out_channels)

    def forward(self, x):
        B, C, H, W = x.shape
        x1, x2 = torch.chunk(x, 2, dim=1)  # [B,3,H,W] each

        f1, h, w = self.encoder(x1)
        f2, _, _ = self.encoder(x2)

        # Token-level difference
        f = torch.abs(f1 - f2)

        f = f.transpose(1, 2).reshape(B, -1, h, w)
        out = self.decoder(f)
        out = F.interpolate(out, size=(H, W),
                            mode='bilinear',
                            align_corners=False)
        return out


# ----------------------------
# Test
# ----------------------------
if __name__ == "__main__":
    model = BIT_CD(in_channels=6, out_channels=1)
    x = torch.randn(2, 6, 256, 256)
    y = model(x)
    print("Output:", y.shape)
