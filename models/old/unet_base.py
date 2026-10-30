import torch
import torch.nn as nn
from .simple_unet import DoubleConv, Down, Up

# ---------------------------
# 输出层
# ---------------------------
class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


# ---------------------------
# UNet + Edge Head (No Attention)
# ---------------------------
class UNet_Edge_NoAtt(nn.Module):
    """
    Ablation:
    - Remove all attention modules
    - Keep edge head
    Output:
    - logits, edge_logits
    """

    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear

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
        self.edge_out = OutConv(64, 1)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        edge_logits = self.edge_out(x)
        logits = self.outc(x)
        return logits, edge_logits


# ---------------------------
# Test
# ---------------------------
if __name__ == "__main__":
    model = UNet_Edge_NoAtt(in_channels=6, out_channels=1)
    x = torch.randn(2, 6, 256, 256)
    y, edge = model(x)
    print("logits:", y.shape, "edge:", edge.shape)
