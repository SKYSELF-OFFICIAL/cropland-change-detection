# HTICR-Net 模型目录

[返回仓库首页](../README.md) · [查看模型注册表](../hticr/registry.py) · [外部依赖和权重](BASELINES.md)

本目录按论文的主对比、分层配置和门控对照整理模型源码。主模型 **HTICR-Net 就是 V5**，与 7 个对比方法组成主表的 8 种方法。另有 V0–V4 和 V5-no-Q，共 14 个独立配置。仓库仅发布模型定义、适配器、检查程序和使用说明。训练脚本、权重、数据集和实验日志均未打包。

## 查找实验版本

| 论文编号 | 原实验名 | 主要设置 |
| --- | --- | --- |
| V0 | A0 | 绝对差分，加性 FPN |
| V1 | A1 | 差分与正向时序响应融合，逐级拼接解码 |
| V2 | A2 | 两个方向共用时序算子，取响应均值 |
| V3 | A3 | 方向性基础路径与深层条件残差 |
| V4 | A5-R18-A3Init-Cap005 | 保留 V3 的共同路径，加入零初始化的有界中层残差 |
| V5 | A5-PVT-A3Init-Cap005 | 使用 PVTv2-B2，保留中层残差和深层分歧输入 |
| V5-no-Q | PVT Cap005 no-Q | 仅将第三、第四尺度门控输入中的 Q 置零 |

V4 和 V5 的中层有效系数为 `0.05 * tanh(beta_raw / 0.05)`，初值为 0。V5 与 V5-no-Q 的权重键名和尺寸相同，加载前请按各次训练记录核对配置，分别使用独立训练的权重。

## 检查模型

在仓库根目录运行以下命令。默认使用随机权重和模拟输入，只检查模型构建及前向输出。输出不代表检测精度。

```bash
python -m pip install -r requirements.txt
python -m hticr --list
python -m hticr V4 --size 512
python -m hticr V5 --size 256
python -m hticr V5-no-Q --size 256
python -m unittest discover -s tests -v
```

有完整训练权重时，可用以下命令检查兼容性。请自行替换权重路径。

```bash
python -m hticr V5 --size 512 --device cuda --checkpoint /path/to/best_f1.pth
```

输入按 T1、T2 顺序拼接 RGB，除以 255，形状为 `[N,6,H,W]`。模型内部完成一次标准化。输出为原尺寸单通道 logits，经过 sigmoid 后再按各自验证集阈值二值化。

两个 R18 对比变体、ChangeFormerV6 和 ChangeViT-S 的模型源码随仓库提供。SwinEADFormer、CDMask-BCEVariant 和 CD-Lamba 需连接已有的作者源码目录。可先运行 [外部依赖说明](BASELINES.md) 中的 `--check-source` 命令，核对文件版本。旧版训练及可视化代码保存在 [归档分支](https://github.com/SKYSELF-OFFICIAL/cropland-change-detection/tree/archive/pre-hticr)。
