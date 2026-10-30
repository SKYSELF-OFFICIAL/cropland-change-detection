import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------
# Basic blocks
# ------------------------
class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=2, mlp_ratio=4.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


# ------------------------
# Patch embedding
# ------------------------
class PatchEmbed(nn.Module):
    def __init__(self, in_chans, embed_dim, patch_size):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)  # B,C,H',W'
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # B,N,C
        return x, H, W


# ------------------------
# Encoder
# ------------------------
class ChangeFormerEncoderLite(nn.Module):
    def __init__(self, in_chans=3, embed_dims=[32, 64, 128, 256], patch_sizes=[4, 2, 2, 2]):
        super().__init__()
        self.patch1 = PatchEmbed(in_chans, embed_dims[0], patch_sizes[0])
        self.patch2 = PatchEmbed(embed_dims[0], embed_dims[1], patch_sizes[1])
        self.patch3 = PatchEmbed(embed_dims[1], embed_dims[2], patch_sizes[2])
        self.patch4 = PatchEmbed(embed_dims[2], embed_dims[3], patch_sizes[3])

        self.stage1 = nn.Sequential(TransformerBlock(embed_dims[0], 2))
        self.stage2 = nn.Sequential(TransformerBlock(embed_dims[1], 2))
        self.stage3 = nn.Sequential(TransformerBlock(embed_dims[2], 4))
        self.stage4 = nn.Sequential(TransformerBlock(embed_dims[3], 4))

    def forward_single(self, x):
        f1, h1, w1 = self.patch1(x)
        f1 = self.stage1(f1)
        f1 = f1.transpose(1, 2).reshape(x.size(0), -1, h1, w1)

        f2, h2, w2 = self.patch2(f1)
        f2 = self.stage2(f2)
        f2 = f2.transpose(1, 2).reshape(x.size(0), -1, h2, w2)

        f3, h3, w3 = self.patch3(f2)
        f3 = self.stage3(f3)
        f3 = f3.transpose(1, 2).reshape(x.size(0), -1, h3, w3)

        f4, h4, w4 = self.patch4(f3)
        f4 = self.stage4(f4)
        f4 = f4.transpose(1, 2).reshape(x.size(0), -1, h4, w4)

        return f1, f2, f3, f4

    def forward(self, x1, x2):
        return self.forward_single(x1), self.forward_single(x2)


# ------------------------
# Decoder fusion block
# ------------------------
class ConvFuse(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


# ------------------------
# ChangeFormerLite (FINAL)
# ------------------------
class ChangeFormerLite(nn.Module):
    def __init__(self, in_channels=6, out_channels=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # encoder 永远吃 3 通道
        self.encoder = ChangeFormerEncoderLite(in_chans=3)

        self.fuse4 = ConvFuse(512, 128)
        self.fuse3 = ConvFuse(256, 64)
        self.fuse2 = ConvFuse(128, 32)
        self.fuse1 = ConvFuse(64, 32)

        self.out_conv = nn.Conv2d(32, out_channels, 1)

    def forward(self, x):
        """
        兼容两种输入：
        - x.shape == (B,6,H,W) → 正常双时相
        - x.shape == (B,3,H,W) → 自动复制成 (x,x)
        """
        if x.shape[1] == 6:
            x1, x2 = torch.chunk(x, 2, dim=1)
        elif x.shape[1] == 3:
            x1, x2 = x, x
        else:
            raise ValueError(f"Unsupported input channels: {x.shape[1]}")

        (f1_1, f2_1, f3_1, f4_1), (f1_2, f2_2, f3_2, f4_2) = self.encoder(x1, x2)

        d4 = self.fuse4(torch.cat([f4_1, f4_2], dim=1))
        d3 = self.fuse3(torch.cat([
            F.interpolate(d4, scale_factor=2, mode='bilinear', align_corners=False),
            f3_1, f3_2
        ], dim=1))
        d2 = self.fuse2(torch.cat([
            F.interpolate(d3, scale_factor=2, mode='bilinear', align_corners=False),
            f2_1, f2_2
        ], dim=1))
        d1 = self.fuse1(torch.cat([
            F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False),
            f1_1, f1_2
        ], dim=1))

        out = self.out_conv(F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False))
        return out


# ------------------------
# Test
# ------------------------
if __name__ == "__main__":
    model = ChangeFormerLite(in_channels=6, out_channels=1)
    x1 = torch.randn(2, 6, 256, 256)
    x2 = torch.randn(2, 3, 256, 256)
    y1 = model(x1)
    y2 = model(x2)
    print("6ch:", y1.shape, "3ch:", y2.shape)
