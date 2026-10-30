import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# Patch Embedding
# ----------------------------
class PatchEmbed(nn.Module):
    def __init__(self, img_size=256, patch_size=16, in_chans=3, embed_dim=256):
        super().__init__()
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim,
                              kernel_size=patch_size,
                              stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


# ----------------------------
# Transformer Block
# ----------------------------
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)

        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


# ----------------------------
# ViT Encoder (returns multi-layer features)
# ----------------------------
class ViTEncoderMS(nn.Module):
    def __init__(self, img_size=256, patch_size=16, in_chans=3,
                 embed_dim=256, depth=8, num_heads=8,
                 out_indices=(1, 3, 5, 7)):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.n_patches = self.patch_embed.n_patches

        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, embed_dim))
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.out_indices = out_indices

    def forward(self, x):
        x = self.patch_embed(x) + self.pos_embed
        feats = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.out_indices:
                feats.append(self.norm(x))
        return feats  # list of [B, N, C]


# ----------------------------
# Multi-scale Decoder
# ----------------------------
class MultiScaleDecoder(nn.Module):
    def __init__(self, in_dim, out_ch=2):
        super().__init__()
        self.conv4 = nn.Conv2d(in_dim, 128, 3, padding=1)
        self.conv3 = nn.Conv2d(in_dim, 128, 3, padding=1)
        self.conv2 = nn.Conv2d(in_dim, 128, 3, padding=1)
        self.conv1 = nn.Conv2d(in_dim, 128, 3, padding=1)

        self.fuse = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, out_ch, 1)
        )

    def forward(self, f1, f2, f3, f4):
        x = torch.cat([f1, f2, f3, f4], dim=1)
        x = self.fuse(x)
        return x


# ----------------------------
# TransformerCD + Multi-scale Decoder
# ----------------------------
class TransformerCD_MS(nn.Module):
    def __init__(self,
                 img_size=256,
                 patch_size=16,
                 in_chans=3,
                 embed_dim=256,
                 depth=8,
                 num_heads=8,
                 n_class=2):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size

        self.encoder = ViTEncoderMS(img_size, patch_size, in_chans,
                                    embed_dim, depth, num_heads)

        self.decoder = MultiScaleDecoder(embed_dim, n_class)

    def tokens_to_map(self, x):
        B, N, C = x.shape
        h = w = int(N ** 0.5)
        return x.transpose(1, 2).reshape(B, C, h, w)

    def forward(self, x1, x2):
        B, C, H, W = x1.shape

        feats1 = self.encoder(x1)
        feats2 = self.encoder(x2)

        diffs = [torch.abs(a - b) for a, b in zip(feats1, feats2)]
        maps = [self.tokens_to_map(f) for f in diffs]

        out = self.decoder(maps[0], maps[1], maps[2], maps[3])
        out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=False)
        return out
