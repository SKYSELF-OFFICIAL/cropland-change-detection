import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_unet import DoubleConv, Down, Up


# ---------------------------
# Nested conv block (残差式)
# ---------------------------
class ConvBlockNested(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 3, padding=1, bias=True)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, out_ch, 3, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x1 = self.relu(self.bn1(self.conv1(x)))
        x2 = self.bn2(self.conv2(x1))
        return self.relu(x2 + x1)


class UpLite(nn.Module):
    def __init__(self, in_ch, bilinear=False):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch, 2, stride=2)

    def forward(self, x):
        return self.up(x)


class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, x):
        return self.conv(x)


# ---------------------------
# Siam Nested UNet (Concat fusion) - Refactored
# ---------------------------
class Siam_NestedUNet_Conc_Refactor(nn.Module):
    """
    Input:  (B, 6, H, W)  -> t1+t2 concatenated
    Output: logits (B, 1, H, W)
    """
    def __init__(self, in_channels=6, out_channels=1, bilinear=False):
        super().__init__()
        assert in_channels % 2 == 0
        c = in_channels // 2

        n1 = 32
        filters = [n1, n1 * 2, n1 * 4, n1 * 8, n1 * 16]

        self.pool = nn.MaxPool2d(2, 2)

        self.conv0_0 = ConvBlockNested(c, filters[0], filters[0])
        self.conv1_0 = ConvBlockNested(filters[0], filters[1], filters[1])
        self.Up1_0 = UpLite(filters[1], bilinear)
        self.conv2_0 = ConvBlockNested(filters[1], filters[2], filters[2])
        self.Up2_0 = UpLite(filters[2], bilinear)
        self.conv3_0 = ConvBlockNested(filters[2], filters[3], filters[3])
        self.Up3_0 = UpLite(filters[3], bilinear)
        self.conv4_0 = ConvBlockNested(filters[3], filters[4], filters[4])
        self.Up4_0 = UpLite(filters[4], bilinear)

        self.conv0_1 = ConvBlockNested(filters[0] * 2 + filters[1], filters[0], filters[0])
        self.conv1_1 = ConvBlockNested(filters[1] * 2 + filters[2], filters[1], filters[1])
        self.Up1_1 = UpLite(filters[1], bilinear)
        self.conv2_1 = ConvBlockNested(filters[2] * 2 + filters[3], filters[2], filters[2])
        self.Up2_1 = UpLite(filters[2], bilinear)
        self.conv3_1 = ConvBlockNested(filters[3] * 2 + filters[4], filters[3], filters[3])
        self.Up3_1 = UpLite(filters[3], bilinear)

        self.conv0_2 = ConvBlockNested(filters[0] * 3 + filters[1], filters[0], filters[0])
        self.conv1_2 = ConvBlockNested(filters[1] * 3 + filters[2], filters[1], filters[1])
        self.Up1_2 = UpLite(filters[1], bilinear)
        self.conv2_2 = ConvBlockNested(filters[2] * 3 + filters[3], filters[2], filters[2])
        self.Up2_2 = UpLite(filters[2], bilinear)

        self.conv0_3 = ConvBlockNested(filters[0] * 4 + filters[1], filters[0], filters[0])
        self.conv1_3 = ConvBlockNested(filters[1] * 4 + filters[2], filters[1], filters[1])
        self.Up1_3 = UpLite(filters[1], bilinear)

        self.conv0_4 = ConvBlockNested(filters[0] * 5 + filters[1], filters[0], filters[0])

        self.outc = OutConv(filters[0], out_channels)

    def encode(self, x):
        x0 = self.conv0_0(x)
        x1 = self.conv1_0(self.pool(x0))
        x2 = self.conv2_0(self.pool(x1))
        x3 = self.conv3_0(self.pool(x2))
        x4 = self.conv4_0(self.pool(x3))
        return x0, x1, x2, x3, x4

    def forward(self, x):
        c = x.shape[1] // 2
        xA, xB = x[:, :c], x[:, c:]

        x0_0A, x1_0A, x2_0A, x3_0A, _ = self.encode(xA)
        x0_0B, x1_0B, x2_0B, x3_0B, x4_0B = self.encode(xB)

        x0_1 = self.conv0_1(torch.cat([x0_0A, x0_0B, self.Up1_0(x1_0B)], 1))
        x1_1 = self.conv1_1(torch.cat([x1_0A, x1_0B, self.Up2_0(x2_0B)], 1))
        x0_2 = self.conv0_2(torch.cat([x0_0A, x0_0B, x0_1, self.Up1_1(x1_1)], 1))

        x2_1 = self.conv2_1(torch.cat([x2_0A, x2_0B, self.Up3_0(x3_0B)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0A, x1_0B, x1_1, self.Up2_1(x2_1)], 1))
        x0_3 = self.conv0_3(torch.cat([x0_0A, x0_0B, x0_1, x0_2, self.Up1_2(x1_2)], 1))

        x3_1 = self.conv3_1(torch.cat([x3_0A, x3_0B, self.Up4_0(x4_0B)], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0A, x2_0B, x2_1, self.Up3_1(x3_1)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0A, x1_0B, x1_1, x1_2, self.Up2_2(x2_2)], 1))
        x0_4 = self.conv0_4(torch.cat([x0_0A, x0_0B, x0_1, x0_2, x0_3, self.Up1_3(x1_3)], 1))

        logits = self.outc(x0_4)
        return logits


# ---------------------------
# 测试
# ---------------------------
if __name__ == "__main__":
    model = Siam_NestedUNet_Conc_Refactor(in_channels=6, out_channels=1)
    x = torch.randn(2, 6, 256, 256)
    y = model(x)
    print("logits:", y.shape)
