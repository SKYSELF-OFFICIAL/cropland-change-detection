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

        x1 = F.pad(
            x1,
            [diffX // 2, diffX - diffX // 2,
             diffY // 2, diffY - diffY // 2]
        )

        x = torch.cat([x2, x1], dim=1)

        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.conv(x)


# ============================================================
# Frequency Change Block
# ============================================================

class FrequencyChangeBlock(nn.Module):

    def __init__(self, in_channels, res_scale=0.3):
        super().__init__()

        assert in_channels % 2 == 0

        self.res_scale = res_scale
        c = in_channels // 2

        self.mag_attn = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 1),
            nn.Sigmoid()
        )

        self.phase_attn = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 1),
            nn.Sigmoid()
        )

        self.spatial_enhance = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )

        self.fuse_conv = nn.Conv2d(c, in_channels, 1)

        self.freq_gain = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):

        B, C, H, W = x.shape
        c = C // 2

        t1, t2 = x[:, :c], x[:, c:]

        f1 = torch.fft.fft2(t1, norm="ortho")
        f2 = torch.fft.fft2(t2, norm="ortho")

        freq_diff = f1 - f2

        mag = torch.log1p(torch.abs(freq_diff))
        mag_attn = self.mag_attn(mag)

        phase = torch.angle(freq_diff)
        phase = torch.sin(phase)
        phase_attn = self.phase_attn(phase)

        attn = 1 + 0.5 * (mag_attn + phase_attn)

        freq_diff = freq_diff * attn

        spatial = torch.fft.ifft2(freq_diff, norm="ortho").real

        spatial = self.spatial_enhance(spatial)

        out = x + self.res_scale * self.freq_gain * self.fuse_conv(spatial)

        return out


# ============================================================
# Frequency-Aware Attention
# ============================================================

class FrequencyAwareAttention(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv = nn.Conv2d(1, channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, feat, t1, t2):

        diff_map = torch.mean(torch.abs(t1 - t2), dim=1, keepdim=True)

        attn = self.sigmoid(self.conv(diff_map))

        if attn.shape[2:] != feat.shape[2:]:
            attn = F.interpolate(attn, feat.shape[2:], mode="bilinear", align_corners=False)

        return feat * attn


# ============================================================
# Wavelet Module (用于消融)
# ============================================================

class WaveletModule(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(channels * 4, channels, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def dwt(self, x):

        ll = (x[:, :, 0::2, 0::2] +
              x[:, :, 1::2, 0::2] +
              x[:, :, 0::2, 1::2] +
              x[:, :, 1::2, 1::2]) / 4

        lh = (x[:, :, 0::2, 0::2] -
              x[:, :, 1::2, 0::2] +
              x[:, :, 0::2, 1::2] -
              x[:, :, 1::2, 1::2]) / 4

        hl = (x[:, :, 0::2, 0::2] +
              x[:, :, 1::2, 0::2] -
              x[:, :, 0::2, 1::2] -
              x[:, :, 1::2, 1::2]) / 4

        hh = (x[:, :, 0::2, 0::2] -
              x[:, :, 1::2, 0::2] -
              x[:, :, 0::2, 1::2] +
              x[:, :, 1::2, 1::2]) / 4

        return ll, lh, hl, hh

    def forward(self, x):

        ll, lh, hl, hh = self.dwt(x)

        feat = torch.cat([ll, lh, hl, hh], dim=1)

        feat = self.conv(feat)

        feat = F.interpolate(feat, scale_factor=2, mode="bilinear", align_corners=False)

        return x + 0.2 * feat


# ============================================================
# UNet + Frequency + Attention + Wavelet
# ============================================================

class UNet_Freq_Attn_dwt(nn.Module):

    def __init__(self, in_channels=6, out_channels=1, bilinear=True, use_wavelet=False):
        super().__init__()

        self.use_wavelet = use_wavelet

        self.freq_block = FrequencyChangeBlock(in_channels)

        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        factor = 2 if bilinear else 1

        self.down4 = Down(512, 1024 // factor)

        self.freq_attn = FrequencyAwareAttention(1024 // factor)

        if self.use_wavelet:
            self.wavelet = WaveletModule(1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        self.outc = OutConv(64, out_channels)

    def forward(self, x):

        x = self.freq_block(x)

        c = x.shape[1] // 2
        t1, t2 = x[:, :c], x[:, c:]

        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x5 = self.freq_attn(x5, t1, t2)

        if self.use_wavelet:
            x5 = self.wavelet(x5)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        logits = self.outc(x)

        return logits


# ============================================================
# Test
# ============================================================

if __name__ == "__main__":

    model = UNet_Freq_Attn_dwt(use_wavelet=True)

    x = torch.randn(2, 6, 256, 256)

    y = model(x)

    print("Output shape:", y.shape)