import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_unet import DoubleConv, Down, Up

# ---------------------------
# 分组轴向注意力 + 边界融合
# ---------------------------
class AxialEdgeAttentionLite(nn.Module):
    """分组轴向注意力 + 边界算子融合，计算量优化版"""
    def __init__(self, in_channels, groups=4):
        super(AxialEdgeAttentionLite, self).__init__()
        self.in_channels = in_channels
        self.groups = groups
        assert in_channels % groups == 0, "in_channels must be divisible by groups"
        self.group_channels = in_channels // groups

        # QKV 投影
        self.qkv_conv = nn.Conv2d(in_channels, in_channels*3, 1, bias=False)
        self.proj_out = nn.Conv2d(in_channels, in_channels, 1, bias=False)
        self.softmax = nn.Softmax(dim=-1)

        # 边界算子
        sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32).view(1,1,3,3)
        sobel_y = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32).view(1,1,3,3)
        laplacian = torch.tensor([[0,1,0],[1,-4,1],[0,1,0]], dtype=torch.float32).view(1,1,3,3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
        self.register_buffer('laplacian', laplacian)

    def forward(self, x):
        B, C, H, W = x.size()
        qkv = self.qkv_conv(x)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        # 分组处理
        out = torch.zeros_like(x)
        for g in range(self.groups):
            qg = q[:, g*self.group_channels:(g+1)*self.group_channels]
            kg = k[:, g*self.group_channels:(g+1)*self.group_channels]
            vg = v[:, g*self.group_channels:(g+1)*self.group_channels]

            # Height attention
            q_h = qg.permute(0,3,1,2).contiguous().view(B*W, self.group_channels, H)
            k_h = kg.permute(0,3,1,2).contiguous().view(B*W, self.group_channels, H)
            v_h = vg.permute(0,3,1,2).contiguous().view(B*W, self.group_channels, H)
            attn_h = torch.bmm(q_h.transpose(1,2), k_h) / (self.group_channels ** 0.5)
            attn_h = self.softmax(attn_h)
            out_h = torch.bmm(v_h, attn_h.transpose(1,2)).view(B, self.group_channels, H, W)

            # Width attention
            q_w = qg.permute(0,2,1,3).contiguous().view(B*H, self.group_channels, W)
            k_w = kg.permute(0,2,1,3).contiguous().view(B*H, self.group_channels, W)
            v_w = vg.permute(0,2,1,3).contiguous().view(B*H, self.group_channels, W)
            attn_w = torch.bmm(q_w.transpose(1,2), k_w) / (self.group_channels ** 0.5)
            attn_w = self.softmax(attn_w)
            out_w = torch.bmm(v_w, attn_w.transpose(1,2)).view(B, self.group_channels, H, W)

            out[:, g*self.group_channels:(g+1)*self.group_channels] = out_h + out_w

        # 边界算子并行计算
        edge_feat_list = []
        for c in range(C):
            feat = x[:,c:c+1]
            edge_x = F.conv2d(feat, self.sobel_x, padding=1)
            edge_y = F.conv2d(feat, self.sobel_y, padding=1)
            edge_l = F.conv2d(feat, self.laplacian, padding=1)
            edge_map = torch.sqrt(edge_x**2 + edge_y**2 + edge_l**2)
            edge_feat_list.append(edge_map)
        edge_feat = torch.cat(edge_feat_list, dim=1)

        out = out + edge_feat
        out = self.proj_out(out)
        return x + out  # residual

# ---------------------------
# 输出层
# ---------------------------
class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1)
    def forward(self, x):
        return self.conv(x)

# ---------------------------
# UNet + CSA + BA + 分组轴向注意力
# ---------------------------
class UNet_CSA_BA_AxialLite(nn.Module):
    def __init__(self, in_channels=6, out_channels=1, bilinear=True):
        super(UNet_CSA_BA_AxialLite, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear

        self.inc = DoubleConv(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)

        # 编码阶段 BA + AxialEdgeAttentionLite
        self.ba1 = AxialEdgeAttentionLite(128, groups=4)
        self.ba2 = AxialEdgeAttentionLite(256, groups=4)
        self.ba3 = AxialEdgeAttentionLite(512, groups=4)
        self.ba4 = AxialEdgeAttentionLite(1024 // factor, groups=4)

        # 解码器
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)

        # 输出层
        self.outc = OutConv(64, out_channels)
        self.edge_out = OutConv(64,1)

        # 最后一层 AxialEdgeAttentionLite
        self.ba_out = AxialEdgeAttentionLite(64, groups=4)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1); x2 = self.ba1(x2)
        x3 = self.down2(x2); x3 = self.ba2(x3)
        x4 = self.down3(x3); x4 = self.ba3(x4)
        x5 = self.down4(x4); x5 = self.ba4(x5)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        edge_logits = self.edge_out(x)
        x = self.ba_out(x)

        logits = self.outc(x)
        return logits, edge_logits

# ---------------------------
# 测试
# ---------------------------
if __name__ == "__main__":
    model = UNet_CSA_BA_AxialLite(in_channels=6, out_channels=1)
    x = torch.randn(2,6,256,256)
    y, edge = model(x)
    print("logits:", y.shape, "edge:", edge.shape)
