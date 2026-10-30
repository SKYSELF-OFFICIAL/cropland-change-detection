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
# Frequency Difference Block
# ============================================================

class FrequencyDifferenceBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        c = in_channels // 2
        self.proj = nn.Conv2d(c, c, 1)
        self.fuse = nn.Conv2d(in_channels + c, in_channels, 1)

    def forward(self, x):
        c = x.shape[1] // 2
        t1, t2 = x[:, :c], x[:, c:]

        f1 = torch.fft.fft2(t1)
        f2 = torch.fft.fft2(t2)

        mag1 = torch.abs(f1)
        mag2 = torch.abs(f2)

        freq_diff = torch.abs(mag1 - mag2)
        freq_diff = self.proj(freq_diff)

        x = self.fuse(torch.cat([x, freq_diff], dim=1))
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
# UNet + Frequency + Change Attention
# ============================================================

class UNet_Freq_CA(nn.Module):

    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        super().__init__()

        self.freq_block = FrequencyDifferenceBlock(in_channels)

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

        self.outc = OutConv(64, out_channels)

    def forward(self, x):

        # Frequency Enhancement
        x = self.freq_block(x)

        # Difference Map
        c = x.shape[1] // 2
        t1, t2 = x[:, :c], x[:, c:]
        diff_map = torch.mean(torch.abs(t1 - t2), dim=1, keepdim=True)

        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Change-Aware Attention
        x5 = self.change_att(x5, diff_map)

        # Decoder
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
    model = UNet_Freq_CA()
    x = torch.randn(2, 6, 256, 256)
    y = model(x)
    print("Output:", y.shape)