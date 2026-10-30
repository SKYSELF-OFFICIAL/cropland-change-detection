import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------
# 基础模块
# ---------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, p=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p),
        )

    def forward(self, x):
        return self.block(x)


class TripleConv(nn.Module):
    def __init__(self, in_ch, out_ch, p=0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch, depth=2):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        if depth == 2:
            self.conv = DoubleConv(in_ch, out_ch)
        else:
            self.conv = TripleConv(in_ch, out_ch)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # 尺寸保证与 skip 一致（与你 UNet 风格一致）
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# ---------------------------
# SiamUNet_conc (适配你框架版本)
# ---------------------------
class UNet_SiamUNet_Conc(nn.Module):
    """
    Adapted SiamUNet_conc:
    - input:  (B, 6, H, W)
    - output: logits (B, 1, H, W)
    - forward(x)
    - no padding hacks
    """

    def __init__(self, in_channels=6, out_channels=1):
        super().__init__()

        # Encoder (共享权重，等价于 Siamese)
        self.inc = DoubleConv(in_channels, 16)
        self.down1 = Down(16, 32, depth=2)
        self.down2 = Down(32, 64, depth=3)
        self.down3 = Down(64, 128, depth=3)

        # Decoder
        self.up3 = Up(128, 64)
        self.up2 = Up(64, 32)
        self.up1 = Up(32, 16)

        self.outc = nn.Conv2d(16, out_channels, kernel_size=1)

    def forward(self, x):
        # x: (B,6,H,W) == concat(t1,t2)
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up3(x4, x3)
        x = self.up2(x, x2)
        x = self.up1(x, x1)

        logits = self.outc(x)
        return logits


# ---------------------------
# 测试
# ---------------------------
if __name__ == "__main__":
    model = UNet_SiamUNet_Conc(in_channels=6, out_channels=1)
    x = torch.randn(2, 6, 256, 256)
    y = model(x)
    print("Output shape:", y.shape)
