# HTICR-Net

**Hierarchical Temporal Interaction and Conditional Residual Fusion for Cropland Change Detection**

[中文说明](docs/README_zh.md) · [Baseline setup](docs/BASELINES.md) · [Model registry](hticr/registry.py) · [Previous code](https://github.com/SKYSELF-OFFICIAL/cropland-change-detection/tree/archive/pre-hticr)

This repository contains the PyTorch model definitions for HTICR-Net, the comparison methods and the ablations. The full model uses a shared PVTv2-B2 encoder. It takes absolute differences at the finest scale, refines paired features at the second scale and adds a gated bidirectional temporal residual at the two deepest scales.

The release covers **14 configurations**. HTICR-Net and V5 refer to the same model. Eleven configurations run with the packages below. Three require upstream source trees. Training scripts, datasets, pretrained files and experimental checkpoints are outside this release.

## Quick start

Use Python 3.11 or 3.12 and a matching PyTorch and torchvision installation for your device. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m hticr --list
python -m hticr HTICR-Net --size 256
python -m unittest discover -s tests -v
```

The command runs one synthetic image pair through a model in evaluation mode. It prints the parameter count and input/output dimensions. A default run uses random weights. Use `--pretrained` to initialize the backbone or `--checkpoint path/to/best_f1.pth` to load a compatible, trusted full model state. These options are mutually exclusive. The checkpoint loader accepts a raw state dictionary or a `model_state_dict` field and uses strict loading.

```python
import torch
from hticr import build_model

model = build_model("V5", size=256).eval()
t1 = torch.rand(1, 3, 256, 256)
t2 = torch.rand_like(t1)
with torch.inference_mode():
    logits = model(torch.cat((t1, t2), dim=1))
    probability = logits.sigmoid()
assert probability.shape == (1, 1, 256, 256)
```

For real inputs, use aligned RGB pairs in temporal order, converted to float32 and divided by 255. Normalization is applied once inside the model or adapter. Use the native size of each pair. The returned single-channel logits have the same spatial dimensions as the input.

## Paper configurations

| Key | Experiment name | Encoder | Change representation |
| --- | --- | --- | --- |
| [V0](hticr/variants/siam_resnet18_fpn.py) | A0 | ResNet-18 | Absolute differences with an additive FPN |
| [V1](hticr/variants/a1_2d3d_fusion.py) | A1 | ResNet-18 | Differences and forward temporal interaction |
| [V2](hticr/variants/a2_bidirectional_temporal.py) | A2 | ResNet-18 | Differences and the mean of two shared-operator responses |
| [V3](hticr/variants/a3_disagreement_reliability.py) | A3 | ResNet-18 | Directional base and deep conditional residual |
| [V4](hticr/variants/a5_r18_a3init_cap.py) | A5-R18-A3Init-Cap005 | ResNet-18 | V3 with intermediate paired-feature refinement |
| [V5](hticr/variants/a5_pvt_a3init_cap.py) | A5-PVT-A3Init-Cap005 / HTICR-Net | PVTv2-B2 | Full hierarchical fusion with adjusted channel widths |
| [V5-no-Q](hticr/variants/a5_pvt_cap_no_q.py) | PVT Cap005 no-Q | PVTv2-B2 | Zero input in the Q channels of both deep gates |

V1–V5 use progressive concatenation decoding. V0 also differs in its decoder, so V0 versus V1 is a configuration comparison. The intermediate residual in V4 and V5 starts at zero with `beta = 0.05 * tanh(beta_raw / 0.05)`. The two deep gates in V3–V5 take the directional base, bidirectional mean and absolute directional disagreement Q. The no-Q control preserves the two temporal directions, parameter shapes and residual paths. V5 and V5-no-Q have identical state keys. Keep the configuration identifier with each independently trained checkpoint.

## Comparison models

| Key | Implementation | Initialization for the experiments |
| --- | --- | --- |
| [FC-Siam-Diff-R18](hticr/baselines/r18_adapters.py) | Shared ResNet-18 and difference skips | ImageNet |
| [SNUNet-CD-R18](hticr/baselines/r18_adapters.py) | Shared ResNet-18 and dense nested decoding | ImageNet |
| [ChangeFormerV6](hticr/baselines/changeformer_adapter.py) | Bundled author model with a binary logit adapter | Partial ADE20K encoder initialization |
| [ChangeViT-S](hticr/baselines/changevit_adapter.py) | Bundled native-resolution adaptation | DINOv2 ViT-S and ImageNet ResNet-18 |
| [SwinEADFormer](hticr/baselines/swin/adapter.py) | External EAD-Former source, main logits | ImageNet Swin-Tiny |
| [CDMask-BCEVariant](hticr/baselines/cdmask/adapter.py) | External rschange source, pixel supervision | SeaFormer-L |
| [CD-Lamba](hticr/baselines/cdlamba_adapter.py) | External rschange source, binary logit adapter | SeaFormer-L |

See [baseline setup and attribution](docs/BASELINES.md) for exact source revisions, changes, license notices, weight filenames and checks. Each model should be constructed in its own process when using upstream code with global imports.

## Experimental settings

- CLCD uses 512 × 512 image pairs. PX-CLCD uses 256 × 256. The main comparison covers the seven baselines and V5 with seeds 42, 2026 and 3407. The ResNet-18 configurations and the no-Q control use seed 42. LuojiaSET-CLCD uses 512 × 512 pairs for V0–V5 with seed 42.
- The downstream protocol uses 300 epochs, AdamW with learning rate 0.0003 and weight decay 0.0001, 10 epochs of linear warm-up and cosine decay. The micro-batch is four pairs with eight accumulation steps. All trainable layers are fine-tuned in FP32 with AMP and TF32 disabled.
- The training objective weights binary cross-entropy on main logits and per-image soft Dice equally. Paired flips and right-angle rotations are synchronized across both images and the label.
- Checkpoint selection uses global validation F1 at probability ≥ 0.50. With that checkpoint fixed, the validation search uses 0.10 to 0.90 in steps of 0.05. Apply the selected threshold to the test probabilities and accumulate pixel counts over the whole split.

The [previous branch](https://github.com/SKYSELF-OFFICIAL/cropland-change-detection/tree/archive/pre-hticr) preserves earlier experiments and their scripts. Use the registry above for the current model definitions.
