import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_unet import DoubleConv, Down, Up

# ---------------------------
# Channel Attention Lite
# ---------------------------
class ChannelAttentionLite(nn.Module):
    def __init__(self, in_channels: int, reduction: int = 16):
        """Lightweight channel attention module.
        
        Args:
            in_channels: Number of input channels
            reduction: Reduction ratio for the bottleneck (default 16)
        """
        super().__init__()
        hidden = max(in_channels // reduction, 1)
        self.fc1 = nn.Conv2d(in_channels, hidden, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, in_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=(2, 3), keepdim=True)
        max_out = torch.max(torch.max(x, dim=2, keepdim=True)[0], dim=3, keepdim=True)[0]
        avg_out = self.fc2(self.relu(self.fc1(avg_out)))
        max_out = self.fc2(self.relu(self.fc1(max_out)))
        return x * self.sigmoid(avg_out + max_out)


# ---------------------------
# 输出层
# ---------------------------
class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# ---------------------------
# UNet + Channel Attention (No Edge)
# ---------------------------
class UNet_CA_NoEdge(nn.Module):
    """
    Ablation:
    - Keep Channel Attention
    - Remove edge head
    - Remove edge-guided spatial attention
    Output:
    - logits only
    """

    def __init__(self, in_channels: int = 6, out_channels: int = 1, bilinear: bool = True):
        """UNet with Channel Attention (no edge supervision).
        
        Args:
            in_channels: Input channels (default 6 for bitemporal RGB)
            out_channels: Output channels (default 1 for binary change detection)
            bilinear: Use bilinear upsampling if True
        """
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

        # Channel Attention only
        self.ca1 = ChannelAttentionLite(128)
        self.ca2 = ChannelAttentionLite(256)
        self.ca3 = ChannelAttentionLite(512)
        self.ca4 = ChannelAttentionLite(1024 // factor)

        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        self.outc = OutConv(64, out_channels)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1); x2 = self.ca1(x2)
        x3 = self.down2(x2); x3 = self.ca2(x3)
        x4 = self.down3(x3); x4 = self.ca3(x4)
        x5 = self.down4(x4); x5 = self.ca4(x5)

        # Decoder
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        logits = self.outc(x)
        return logits


# ---------------------------
# Test
# ---------------------------
if __name__ == "__main__":
    model = UNet_CA_NoEdge(in_channels=6, out_channels=1)
    x = torch.randn(2, 6, 256, 256)
    y = model(x)
    print("logits:", y.shape)
