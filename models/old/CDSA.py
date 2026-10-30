import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_unet import DoubleConv, Down, Up


# ---------------------------
# Spatial Attention
# ---------------------------
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, f1, f2):
        diff = torch.abs(f1 - f2)
        avg = torch.mean(diff, dim=1, keepdim=True)
        maxv, _ = torch.max(diff, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg, maxv], dim=1)))
        return f1 * attn, f2 * attn


# ---------------------------
# Output Layer
# ---------------------------
class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.conv(x)


# ---------------------------
# CDSA Network (修正通道对齐)
# ---------------------------
class CDSA(nn.Module):
    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        super().__init__()
        self.bilinear = bilinear
        factor = 2 if bilinear else 1

        # -------- Encoder --------
        self.inc = DoubleConv(3, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 1024 // factor)

        # -------- Spatial Attention --------
        self.sa1 = SpatialAttention()
        self.sa2 = SpatialAttention()
        self.sa3 = SpatialAttention()
        self.sa4 = SpatialAttention()

        # -------- 1x1 Conv 压缩 concat 后通道 --------
        self.merge5 = nn.Conv2d((1024//factor)*2, 1024//factor, 1)
        self.merge4 = nn.Conv2d(512*2, 512, 1)
        self.merge3 = nn.Conv2d(256*2, 256, 1)
        self.merge2 = nn.Conv2d(128*2, 128, 1)
        self.merge1 = nn.Conv2d(64*2, 64, 1)

        # -------- Decoder --------
        self.up1 = Up(1024, 512//factor, bilinear)
        self.up2 = Up(512, 256//factor, bilinear)
        self.up3 = Up(256, 128//factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        # -------- Output --------
        self.outc = OutConv(64, out_channels)
        self.edge_out = OutConv(64, 1)

    def encode(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        return x1, x2, x3, x4, x5

    def forward(self, x):
        # 分离前后时相图像
        xa, xb = x[:, :3], x[:, 3:]

        # Encoder
        a1, a2, a3, a4, a5 = self.encode(xa)
        b1, b2, b3, b4, b5 = self.encode(xb)

        # Spatial Attention
        a2, b2 = self.sa1(a2, b2)
        a3, b3 = self.sa2(a3, b3)
        a4, b4 = self.sa3(a4, b4)
        a5, b5 = self.sa4(a5, b5)

        # concat + 1x1 conv 压缩
        x5 = self.merge5(torch.cat([a5, b5], dim=1))
        x4 = self.merge4(torch.cat([a4, b4], dim=1))
        x3 = self.merge3(torch.cat([a3, b3], dim=1))
        x2 = self.merge2(torch.cat([a2, b2], dim=1))
        x1 = self.merge1(torch.cat([a1, b1], dim=1))

        # Decoder
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Outputs
        edge_logits = self.edge_out(x)
        logits = self.outc(x)

        return logits, edge_logits


# ---------------------------
# Test
# ---------------------------
if __name__ == "__main__":
    model = CDSA()
    x = torch.randn(2, 6, 256, 256)
    y, e = model(x)
    print("Logits:", y.shape, "Edge:", e.shape)  # [2,1,256,256] [2,1,256,256]
