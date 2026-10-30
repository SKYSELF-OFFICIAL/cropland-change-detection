import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------
# 基础卷积
# ---------------------------
def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3,
                     stride=stride, padding=1, bias=False)


# ---------------------------
# 下采样残差块
# ---------------------------
class BasicBlockSS(nn.Module):
    """
    Residual block with optional spatial downsampling.
    subsamp = 1 -> same resolution
    subsamp = 2 -> downsample by factor 2
    """
    def __init__(self, inplanes, planes=None, subsamp=1):
        super().__init__()
        if planes is None:
            planes = inplanes * subsamp

        self.conv1 = conv3x3(inplanes, planes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.subsamp = subsamp
        if subsamp > 1:
            self.pool = nn.MaxPool2d(kernel_size=subsamp, stride=subsamp)

        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)

        self.need_proj = planes != inplanes
        if self.need_proj:
            self.proj = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
            self.bn_proj = nn.BatchNorm2d(planes)

    def forward(self, x):
        residual = x
        if self.need_proj:
            residual = self.bn_proj(self.proj(residual))
        if self.subsamp > 1:
            residual = self.pool(residual)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        if self.subsamp > 1:
            out = self.pool(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + residual
        out = self.relu(out)
        return out


# ---------------------------
# 上采样残差块
# ---------------------------
class BasicBlockUS(nn.Module):
    """
    Residual block with transposed-conv upsampling.
    upsamp = 2 -> upsample by factor 2
    """
    def __init__(self, inplanes, upsamp=1):
        super().__init__()
        planes = int(inplanes / upsamp)

        self.conv1 = nn.ConvTranspose2d(
            inplanes, planes,
            kernel_size=3, stride=upsamp,
            padding=1, output_padding=upsamp - 1,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)

        self.proj = nn.ConvTranspose2d(
            inplanes, planes,
            kernel_size=3, stride=upsamp,
            padding=1, output_padding=upsamp - 1,
            bias=False
        )
        self.bn_proj = nn.BatchNorm2d(planes)

    def forward(self, x):
        residual = self.bn_proj(self.proj(x))

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + residual
        out = self.relu(out)
        return out


# ---------------------------
# FresUNet (适配你框架版本)
# ---------------------------
class UNet_FresUNet(nn.Module):
    """
    FresUNet adapted to:
    - input:  (B, 6, H, W)
    - output: logits (B, 1, H, W)
    - forward(x)
    - no padding hacks
    """

    def __init__(self, in_channels=6, out_channels=1, base_channels=8):
        super().__init__()

        c = base_channels

        # -------- Encoder --------
        self.enc1_1 = BasicBlockSS(in_channels, planes=c)
        self.enc1_2 = BasicBlockSS(c, subsamp=2)        # -> 2c
        c1 = c

        self.enc2_1 = BasicBlockSS(2 * c)
        self.enc2_2 = BasicBlockSS(2 * c, subsamp=2)    # -> 4c
        c2 = 2 * c

        self.enc3_1 = BasicBlockSS(4 * c)
        self.enc3_2 = BasicBlockSS(4 * c, subsamp=2)    # -> 8c
        c3 = 4 * c

        self.enc4_1 = BasicBlockSS(8 * c)
        self.enc4_2 = BasicBlockSS(8 * c, subsamp=2)    # -> 16c
        c4 = 8 * c

        # -------- Bottleneck --------
        self.dec4_1 = BasicBlockSS(16 * c)
        self.dec4_2 = BasicBlockUS(16 * c, upsamp=2)    # -> 8c

        # -------- Decoder --------
        self.dec3_1 = BasicBlockSS(8 * c + c4, planes=8 * c)
        self.dec3_2 = BasicBlockUS(8 * c, upsamp=2)     # -> 4c

        self.dec2_1 = BasicBlockSS(4 * c + c3, planes=4 * c)
        self.dec2_2 = BasicBlockUS(4 * c, upsamp=2)     # -> 2c

        self.dec1_1 = BasicBlockSS(2 * c + c2, planes=2 * c)
        self.dec1_2 = BasicBlockUS(2 * c, upsamp=2)     # -> c

        # -------- Output --------
        self.out_conv = nn.Conv2d(c + c1, out_channels, kernel_size=1)

    def forward(self, x):
        # -------- Encoder --------
        x1 = self.enc1_1(x)
        x = self.enc1_2(x1)

        x2 = self.enc2_1(x)
        x = self.enc2_2(x2)

        x3 = self.enc3_1(x)
        x = self.enc3_2(x3)

        x4 = self.enc4_1(x)
        x = self.enc4_2(x4)

        # -------- Bottleneck --------
        x = self.dec4_1(x)
        x = self.dec4_2(x)

        # -------- Decoder --------
        x = self.dec3_1(torch.cat([x, x4], dim=1))
        x = self.dec3_2(x)

        x = self.dec2_1(torch.cat([x, x3], dim=1))
        x = self.dec2_2(x)

        x = self.dec1_1(torch.cat([x, x2], dim=1))
        x = self.dec1_2(x)

        logits = self.out_conv(torch.cat([x, x1], dim=1))
        return logits


# ---------------------------
# 测试
# ---------------------------
if __name__ == "__main__":
    model = UNet_FresUNet(in_channels=6, out_channels=1)
    x = torch.randn(2, 6, 256, 256)
    y = model(x)
    print("Output shape:", y.shape)
