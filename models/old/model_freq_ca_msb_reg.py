import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Basic UNet Blocks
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
# ⭐ Multi-Band Frequency Block (Stable Version)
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

        # ---- FFT in full precision ----
        with torch.cuda.amp.autocast(enabled=False):
            t1 = t1.float()
            t2 = t2.float()

            f1 = torch.fft.fft2(t1, norm="ortho")
            f2 = torch.fft.fft2(t2, norm="ortho")

            mag1 = torch.log1p(torch.abs(f1) + 1e-6)
            mag2 = torch.log1p(torch.abs(f2) + 1e-6)

            freq_diff = torch.abs(mag1 - mag2)

        B, C, H, W = freq_diff.shape

        # ---- Frequency band masks ----
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, device=x.device),
            torch.linspace(-1, 1, W, device=x.device),
            indexing="ij"
        )
        radius = torch.sqrt(xx**2 + yy**2)

        low_mask = (radius <= 0.33).float()
        mid_mask = ((radius > 0.33) & (radius <= 0.66)).float()
        high_mask = (radius > 0.66).float()

        low = freq_diff * low_mask
        mid = freq_diff * mid_mask
        high = freq_diff * high_mask

        low = self.low_proj(low)
        mid = self.mid_proj(mid)
        high = self.high_proj(high)

        weights = torch.softmax(self.band_weight, dim=0)

        fused_freq = (
            weights[0] * low +
            weights[1] * mid +
            weights[2] * high
        )

        fused_freq = torch.clamp(fused_freq, -10, 10)

        x = self.fuse(torch.cat([x, low, mid, high], dim=1))

        return x


# ============================================================
# Change-Aware Attention
# ============================================================

class ChangeAwareAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(1, channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, feat, diff_map):
        if diff_map.shape[2:] != feat.shape[2:]:
            diff_map = F.interpolate(diff_map, feat.shape[2:], mode="bilinear", align_corners=False)
        attn = self.sigmoid(self.conv(diff_map))
        return feat * attn


# ============================================================
# Boundary Modules
# ============================================================

class BoundaryHead(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, 1)

    def forward(self, x):
        return self.conv(x)


class BoundaryGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(1, channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, feat, edge_map):
        if edge_map.shape[2:] != feat.shape[2:]:
            edge_map = F.interpolate(edge_map, feat.shape[2:], mode="bilinear", align_corners=False)
        gate = self.sigmoid(self.conv(edge_map))
        return feat * gate


# ============================================================
# ⭐ Upgraded Full Model
# ============================================================

class UNet_CD_Freq_CA_MSB_Reg(nn.Module):

    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        super().__init__()

        self.freq_block = MultiBandFrequencyBlock(in_channels)

        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        self.change_att = ChangeAwareAttention(1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        self.edge_low = BoundaryHead(128)
        self.edge_high = BoundaryHead(64)

        self.bg = BoundaryGate(64)

        self.outc = OutConv(64, out_channels)

    def forward(self, x):

        # ---- Multi-band frequency ----
        x = self.freq_block(x)

        # ---- Spatial diff map ----
        c = x.shape[1] // 2
        t1, t2 = x[:, :c], x[:, c:]
        diff_map = torch.mean(torch.abs(t1 - t2), dim=1, keepdim=True)

        # ---- Encoder ----
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # ---- Change-aware attention ----
        x5 = self.change_att(x5, diff_map)

        # ---- Decoder ----
        x = self.up1(x5, x4)
        x = self.up2(x, x3)

        edge_low = self.edge_low(x)

        x = self.up3(x, x2)
        x = self.up4(x, x1)

        edge_high = self.edge_high(x)
        edge_prob = torch.sigmoid(edge_high)

        x = self.bg(x, edge_prob)

        logits = self.outc(x)

        return logits, edge_high, edge_low


# ============================================================
# Region Consistency Loss
# ============================================================

def region_consistency_loss(pred):
    kernel = torch.ones(1, 1, 5, 5, device=pred.device) / 25
    local_mean = F.conv2d(pred, kernel, padding=2)
    return F.l1_loss(pred, local_mean)