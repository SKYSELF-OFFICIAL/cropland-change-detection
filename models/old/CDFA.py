import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_unet import DoubleConv, Down, Up


class FDA(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid()
        )

    def forward(self, a, b):
        diff = torch.abs(a - b)
        w = self.conv(diff)
        return a * w, b * w


class CDFA(nn.Module):
    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        super().__init__()
        self.bilinear = bilinear
        factor = 2 if bilinear else 1

        # encoder
        self.inc = DoubleConv(3, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024 // factor)

        # FDA
        self.fda1 = FDA(128)
        self.fda2 = FDA(256)
        self.fda3 = FDA(512)
        self.fda4 = FDA(1024 // factor)

        # 1x1 merge
        self.merge5 = nn.Conv2d((1024 // factor)*2, 1024 // factor, 1)
        self.merge4 = nn.Conv2d(512*2, 512, 1)
        self.merge3 = nn.Conv2d(256*2, 256, 1)
        self.merge2 = nn.Conv2d(128*2, 128, 1)
        self.merge1 = nn.Conv2d(64*2, 64, 1)

        # decoder
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        self.outc = nn.Conv2d(64, out_channels, 1)

    def forward_single(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        return x1, x2, x3, x4, x5

    def forward(self, x):
        xa, xb = torch.chunk(x, 2, dim=1)
        a1, a2, a3, a4, a5 = self.forward_single(xa)
        b1, b2, b3, b4, b5 = self.forward_single(xb)

        a2, b2 = self.fda1(a2, b2)
        a3, b3 = self.fda2(a3, b3)
        a4, b4 = self.fda3(a4, b4)
        a5, b5 = self.fda4(a5, b5)

        # concat + merge
        x5 = self.merge5(torch.cat([a5, b5], dim=1))
        x4 = self.merge4(torch.cat([a4, b4], dim=1))
        x3 = self.merge3(torch.cat([a3, b3], dim=1))
        x2 = self.merge2(torch.cat([a2, b2], dim=1))
        x1 = self.merge1(torch.cat([a1, b1], dim=1))

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        return self.outc(x)


if __name__ == "__main__":
    model = CDFA()
    x = torch.randn(2, 6, 256, 256)
    y = model(x)
    print("Output shape:", y.shape)  # [2,1,256,256]
