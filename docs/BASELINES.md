# Baseline setup and third-party notices

[Model overview](../README.md) · [Implementation registry](../hticr/registry.py)

Run commands from the repository root. The default command performs a synthetic forward check without loading trained weights. For initialization from pretrained weights use `--pretrained`. For a full task checkpoint use `--checkpoint` instead. Each upstream implementation has its own dependencies and initialization files. Keep each external method in a separate Python process.

## Model definitions included here

- **FC-Siam-Diff-R18** adapts the difference skip connections of [FC-Siam-Diff](https://doi.org/10.1109/ICIP.2018.8451652) to a shared ResNet-18. The bottleneck uses T2.
- **SNUNet-CD-R18** adapts the dense decoder and channel attention of [SNUNet-CD](https://github.com/likyoo/Siam-NestedUNet) to ResNet-18 feature widths. The [MIT notice](../hticr/baselines/THIRD_PARTY_NOTICES/SNUNet_LICENSE) is retained. Both R18 configurations change the original encoder.
- **ChangeFormerV6** uses [ChangeFormer](https://github.com/wgcban/ChangeFormer/tree/afd1b7ed640aa265a2c730de958416ae7356a2f9) by Bandara and Patel. The [source manifest](../hticr/baselines/vendor/changeformer/SOURCE.json) identifies the bundled files under the [MIT license](../hticr/baselines/vendor/changeformer/LICENSE). The adapter subtracts the unchanged logit from the change logit of the main prediction. Only compatible encoder tensors from SegFormer-B2 are used for initialization.
- **ChangeViT-S** uses [ChangeViT](https://github.com/zhuduowang/ChangeViT/tree/165422b341a52b3d30c18696667900d4c9c01482). The [adaptation record](../hticr/baselines/vendor/changevit/PROVENANCE.json) lists original and modified file hashes. Changes include explicit weight loading, native token maps, positional interpolation, PyTorch scaled dot-product attention and returning logits before sigmoid. The ChangeViT adaptation retains the upstream [CC BY-NC-SA 4.0 license](../hticr/baselines/vendor/changevit/implementation/LICENSE), including its noncommercial and share-alike conditions. The Meta-origin files keep their own copyright notices and [Apache 2.0 license](../hticr/baselines/vendor/changevit/LICENSE-APACHE).

These upstream terms apply to the corresponding components. The remaining source files have no blanket license grant in this release.

### Backbone initialization files

For the comparison adapters below, put the following files in `pretrained/` or supply another directory with `--weights-dir`. The loaders check the expected file hashes.

| Filename | Source | Models |
| --- | --- | --- |
| `resnet18-5c106cde.pth` | [torchvision ResNet-18](https://download.pytorch.org/models/resnet18-5c106cde.pth) | Both R18 baselines and the detail branch of ChangeViT-S |
| `dinov2_vits14_pretrain.pth` | [DINOv2 ViT-S](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) | ChangeViT-S |
| `segformer_b2_ade20k_nvidia.bin` | [NVIDIA SegFormer-B2](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512/resolve/de01bae28967510f9ddd496c60a969357195400c/pytorch_model.bin), save under the indicated filename | ChangeFormerV6 |

```bash
python -m hticr FC-Siam-Diff-R18 --size 256 --pretrained
python -m hticr ChangeFormerV6 --size 512 --pretrained
python -m hticr ChangeViT-S --size 256 --pretrained
```

For V0–V4, the backbone loader uses torchvision's ImageNet weights. V5 and V5-no-Q use the timm PVTv2-B2 loader. When asked to initialize a backbone, torchvision and timm may need network access if the weights are absent from the local cache.

## External author code

For these three entries the release provides the adapter and a source manifest. The upstream source, weights and CUDA extensions must be supplied separately. Use a trusted checkout. A source check compares selected file bytes against the recorded Git blob IDs. It does not import the external model, check compiled extensions or run inference.

### CDMask-BCEVariant and CD-Lamba

Use [rschange](https://github.com/xwmaxwma/rschange/tree/a3bc6ffc99d74c7a6a92a69f9471af2293dbff2a). The 29 files in [the shared manifest](../hticr/baselines/rschange_sources.json) match this revision. Preserve line endings. An existing matching checkout can be supplied directly using `--official-root`.

```bash
git -c core.autocrlf=false clone https://github.com/xwmaxwma/rschange.git external/rschange
git -C external/rschange -c core.autocrlf=false checkout --detach a3bc6ffc99d74c7a6a92a69f9471af2293dbff2a
python -m hticr CDMask-BCEVariant --check-source
python -m hticr CD-Lamba --check-source
```

Follow the upstream environment and build instructions for the target GPU. This includes compatible MMCV and the required CUDA operators for deformable attention and state-space processing. For pretrained initialization, supply the SeaFormer-L classification weights at `rscd/models/backbones/review_pretrain/SeaFormer_L_cls_79.9.pth.tar` relative to that checkout.

```bash
python -m hticr CDMask-BCEVariant --size 256 --device cuda --official-root external/rschange
python -m hticr CD-Lamba --size 512 --device cuda --official-root external/rschange
```

CDMask-BCEVariant aggregates five query foreground events with a parameter-free noisy-OR readout. Its pixel-level BCE and Dice supervision replaces the author's query matching losses. CD-Lamba supplies the difference between the two class logits to the common binary loss.

### SwinEADFormer

The [paper](https://doi.org/10.3390/rs18152474) points to [EAD-Former](https://github.com/cujoh777/EAD-Former). The original link could not be resolved when this release was assembled. Use an existing author snapshot matching commit `dbd75fd3afe6a27191ae7e082ba0a033c9bc4ae8` or obtain a matching copy from the authors. The root should contain `models/swin_eadformer.py` and `models/modules/`. The [source manifest](../hticr/baselines/swin/UPSTREAM_LOCK.json) identifies the six model files checked by the adapter.

```bash
python -m hticr SwinEADFormer --check-source --official-root external/EAD-Former
python -m hticr SwinEADFormer --size 512 --device cuda --official-root external/EAD-Former
```

The adapter sets the Swin-Tiny input size at construction and returns the main prediction. The downstream loss excludes the author's auxiliary, boundary and routing terms. Backbone initialization uses timm's `swin_tiny_patch4_window7_224.ms_in1k`.
