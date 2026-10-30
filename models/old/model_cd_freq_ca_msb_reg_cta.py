import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Basic UNet Blocks (unchanged)
# ============================================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.block(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, 2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)

        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.conv(x)


# ============================================================
# ⭐ Cross-Temporal Attention Block (NEW)
# ============================================================

class CrossTemporalAttention(nn.Module):
    """
    Lightweight cross-attention between t1 and t2 features.
    Only used at bottleneck.
    """

    def __init__(self, channels, num_heads=4):
        super().__init__()

        self.channels = channels
        self.num_heads = num_heads

        self.q_proj = nn.Conv2d(channels, channels, 1)
        self.k_proj = nn.Conv2d(channels, channels, 1)
        self.v_proj = nn.Conv2d(channels, channels, 1)

        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True
        )

        self.out_proj = nn.Conv2d(channels, channels, 1)
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        """
        x: (B, C, H, W)
        Split into t1 and t2 along channel dim
        """

        B, C, H, W = x.shape
        c_half = C // 2

        t1 = x[:, :c_half]
        t2 = x[:, c_half:]

        # linear projections
        q = self.q_proj(t1)
        k = self.k_proj(t2)
        v = self.v_proj(t2)

        # flatten spatial
        q = q.flatten(2).transpose(1, 2)  # B, HW, C
        k = k.flatten(2).transpose(1, 2)
        v = v.flatten(2).transpose(1, 2)

        attn_out, _ = self.attn(q, k, v)

        # residual + norm
        attn_out = self.norm(attn_out + q)

        # reshape back
        attn_out = attn_out.transpose(1, 2).view(B, c_half, H, W)

        # fuse back with original
        fused = torch.cat([attn_out, t2], dim=1)

        return fused


# ============================================================
# Frequency Block (unchanged from your stable version)
# ============================================================

class MultiBandFrequencyBlock(nn.Module):

    def __init__(self, in_channels):
        super().__init__()
        c = in_channels // 2

        self.low_proj = nn.Conv2d(c, c, 1)
        self.mid_proj = nn.Conv2d(c, c, 1)
        self.high_proj = nn.Conv2d(c, c, 1)

        self.fuse = nn.Conv2d(in_channels + c * 3, in_channels, 1)
        self.band_weight = nn.Parameter(torch.ones(3))

    def forward(self, x):

        c = x.shape[1] // 2
        t1, t2 = x[:, :c], x[:, c:]

        with torch.cuda.amp.autocast(enabled=False):
            t1 = t1.float()
            t2 = t2.float()

            f1 = torch.fft.fft2(t1, norm="ortho")
            f2 = torch.fft.fft2(t2, norm="ortho")

            mag1 = torch.log1p(torch.abs(f1) + 1e-6)
            mag2 = torch.log1p(torch.abs(f2) + 1e-6)

            freq_diff = torch.abs(mag1 - mag2)

        B, C, H, W = freq_diff.shape

        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing="ij"
        )
        radius = torch.sqrt(xx**2 + yy**2)

        low_mask = (radius <= 0.33).float()
        mid_mask = ((radius > 0.33) & (radius <= 0.66)).float()
        high_mask = (radius > 0.66).float()

        low = self.low_proj(freq_diff * low_mask)
        mid = self.mid_proj(freq_diff * mid_mask)
        high = self.high_proj(freq_diff * high_mask)

        x = self.fuse(torch.cat([x, low, mid, high], dim=1))
        return x


# ============================================================
# ⭐ Full Hybrid Model
# ============================================================

class model_cd_freq_ca_msb_reg_cta(nn.Module):

    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        super().__init__()

        self.freq_block = MultiBandFrequencyBlock(in_channels)

        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        factor = 2 if bilinear else 1
        bottleneck_channels = 1024 // factor

        self.down4 = Down(512, bottleneck_channels)

        # ⭐ 新增 Cross-Temporal Attention
        self.cta = CrossTemporalAttention(bottleneck_channels)

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        self.edge_low = nn.Conv2d(128, 1, 1)
        self.edge_high = nn.Conv2d(64, 1, 1)

        self.outc = OutConv(64, out_channels)

    def forward(self, x):

        x = self.freq_block(x)

        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # ⭐ Cross-temporal attention at bottleneck
        x5 = self.cta(x5)

        # Decoder
        x = self.up1(x5, x4)
        x = self.up2(x, x3)

        edge_low = self.edge_low(x)

        x = self.up3(x, x2)
        x = self.up4(x, x1)

        edge_high = self.edge_high(x)

        logits = self.outc(x)

        return logits, edge_high, edge_low