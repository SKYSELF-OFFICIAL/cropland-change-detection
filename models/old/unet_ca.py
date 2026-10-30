import torch
import torch.nn as nn
from .simple_unet import DoubleConv, Down, Up


# ---------------------------
# Channel Attention Lite
# ---------------------------
class ChannelAttentionLite(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        hidden = max(in_channels // reduction, 1)
        self.fc1 = nn.Conv2d(in_channels, hidden, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, in_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=(2, 3), keepdim=True)
        max_out = torch.max(torch.max(x, dim=2, keepdim=True)[0], dim=3, keepdim=True)[0]
        out = self.fc2(self.relu(self.fc1(avg_out))) + \
              self.fc2(self.relu(self.fc1(max_out)))
        return x * self.sigmoid(out)


# ---------------------------
# Output
# ---------------------------
class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet_CA(nn.Module):
    """
    UNet + Channel Attention only
    forward(x) -> logits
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

        # Channel Attention blocks
        self.ca1 = ChannelAttentionLite(128)
        self.ca2 = ChannelAttentionLite(256)
        self.ca3 = ChannelAttentionLite(512)
        self.ca4 = ChannelAttentionLite(1024 // factor)
        self.ca_out = ChannelAttentionLite(64)

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        self.outc = OutConv(64, out_channels)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1); x2 = self.ca1(x2)
        x3 = self.down2(x2); x3 = self.ca2(x3)
        x4 = self.down3(x3); x4 = self.ca3(x4)
        x5 = self.down4(x4); x5 = self.ca4(x5)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        x = self.ca_out(x)
        logits = self.outc(x)
        return logits


if __name__ == "__main__":
    model = UNet_CA()
    x = torch.randn(2, 6, 256, 256)
    y = model(x)
    print(y.shape)
