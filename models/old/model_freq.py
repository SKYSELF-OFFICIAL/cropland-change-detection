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
# Frequency Change Block（核心改进部分）
# ============================================================

class FrequencyChangeBlock(nn.Module):
    """
    Frequency Change-Aware Block
    - complex FFT difference
    - learned frequency attention
    - IFFT back to spatial
    - residual fusion
    """

    def __init__(self, in_channels, res_scale=0.3):
        super().__init__()
        assert in_channels % 2 == 0

        self.res_scale = res_scale
        c = in_channels // 2

        # 频域注意力（对幅值生成权重）
        self.freq_attn = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 1),
            nn.Sigmoid()
        )

        # 空间增强
        self.spatial_enhance = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )

        # 融合回原通道
        self.fuse_conv = nn.Conv2d(c, in_channels, 1)

    def forward(self, x):

        B, C, H, W = x.shape
        c = C // 2
        eps = 1e-6

        t1, t2 = x[:, :c], x[:, c:]

        # 1️⃣ complex FFT
        f1 = torch.fft.fft2(t1, norm="ortho")
        f2 = torch.fft.fft2(t2, norm="ortho")

        # 2️⃣ complex difference（保留相位）
        freq_diff = f1 - f2

        # 3️⃣ 幅值用于生成注意力
        mag = torch.abs(freq_diff)
        mag = mag / (mag.amax(dim=(2, 3), keepdim=True) + eps)

        attn = self.freq_attn(mag)

        # 4️⃣ 频域加权
        freq_diff = freq_diff * attn

        # 5️⃣ IFFT 回空间
        spatial = torch.fft.ifft2(freq_diff, norm="ortho").real

        # 6️⃣ 空间增强
        spatial = self.spatial_enhance(spatial)

        # 7️⃣ 残差融合
        out = x + self.res_scale * self.fuse_conv(spatial)

        return out


# ============================================================
# UNet + Frequency Change Block
# ============================================================

class UNet_Freq(nn.Module):
    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        super().__init__()

        # 频域交互模块
        self.freq_block = FrequencyChangeBlock(in_channels)

        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        self.outc = OutConv(64, out_channels)

    def forward(self, x):

        # 频域交互
        x = self.freq_block(x)

        # UNet 主干
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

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
    model = UNet_Freq()
    x = torch.randn(2, 6, 256, 256)  # 两时相拼接
    y = model(x)
    print("Output shape:", y.shape)