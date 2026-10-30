import torch
import torch.nn as nn
from .simple_unet import UNet

def compute_exg(x):
    """
    计算 ΔExG = (2G - R - B) 的差分
    输入: x [B, 6, H, W]  (RGB_t1 + RGB_t2)
    输出: [B, 1, H, W]
    """
    R1, G1, B1 = x[:,0], x[:,1], x[:,2]
    R2, G2, B2 = x[:,3], x[:,4], x[:,5]
    exg1 = 2*G1 - R1 - B1
    exg2 = 2*G2 - R2 - B2
    delta_exg = (exg2 - exg1).unsqueeze(1)  # [B,1,H,W]
    return delta_exg

class UNet_PR(UNet):
    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        # 输入多 1 通道 (ΔExG)
        super(UNet_PR, self).__init__(in_channels+1, out_channels, bilinear)

    def forward(self, x):
        delta_exg = compute_exg(x)
        x_new = torch.cat([x, delta_exg], dim=1)  # [B,7,H,W]
        return super().forward(x_new)
