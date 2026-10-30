# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF


# ============================================================
# Dataset
# ============================================================

IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class ChangeDataset(Dataset):
    """
    Expected structure:

    data_root/
    ├── train/
    │   ├── A/
    │   ├── B/
    │   └── label/
    ├── val/
    │   ├── A/
    │   ├── B/
    │   └── label/
    └── test/
        ├── A/
        ├── B/
        └── label/

    Compatible with:
        ./processed/CLCD
        ./processed/PX_CLCD

    A/B are always converted to RGB.
    Therefore PX_CLCD RGBA PNGs are automatically converted to RGB.
    """

    def __init__(
        self,
        root,
        split="train",
        augment=False,
    ):
        self.root = Path(root)
        self.split = split
        self.augment = bool(augment)

        self.a_dir = self.root / split / "A"
        self.b_dir = self.root / split / "B"
        self.l_dir = self.root / split / "label"

        for d in [
            self.a_dir,
            self.b_dir,
            self.l_dir,
        ]:
            if not d.exists():
                raise FileNotFoundError(
                    f"Missing directory: {d}"
                )

        a_map = {
            p.stem: p
            for p in self.a_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMG_EXTS
        }

        b_map = {
            p.stem: p
            for p in self.b_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMG_EXTS
        }

        l_map = {
            p.stem: p
            for p in self.l_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMG_EXTS
        }

        stems = sorted(
            set(a_map)
            & set(b_map)
            & set(l_map)
        )

        if not stems:
            raise RuntimeError(
                f"No matched A/B/label samples in "
                f"{self.root / split}"
            )

        if not (
            len(stems)
            == len(a_map)
            == len(b_map)
            == len(l_map)
        ):
            print(
                "[WARNING] A/B/label files are not perfectly matched: "
                f"A={len(a_map)}, "
                f"B={len(b_map)}, "
                f"label={len(l_map)}, "
                f"matched={len(stems)}"
            )

        self.samples = [
            (
                a_map[s],
                b_map[s],
                l_map[s],
                s,
            )
            for s in stems
        ]

        print("=" * 70)
        print(f"Dataset split : {split}")
        print(f"A             : {self.a_dir}")
        print(f"B             : {self.b_dir}")
        print(f"label         : {self.l_dir}")
        print(f"samples       : {len(self.samples)}")
        print(f"augmentation  : {self.augment}")
        print("=" * 70)

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _load_rgb(path):
        img = Image.open(path).convert("RGB")
        return TF.to_tensor(img)

    @staticmethod
    def _load_mask(path):
        arr = np.asarray(
            Image.open(path).convert("L"),
            dtype=np.uint8,
        )

        if arr.max() <= 1:
            mask = (
                arr > 0
            ).astype(np.float32)
        else:
            mask = (
                arr >= 128
            ).astype(np.float32)

        return (
            torch.from_numpy(mask)
            .unsqueeze(0)
        )

    def __getitem__(self, idx):
        (
            a_path,
            b_path,
            l_path,
            stem,
        ) = self.samples[idx]

        a = self._load_rgb(a_path)
        b = self._load_rgb(b_path)
        mask = self._load_mask(l_path)

        if (
            a.shape[-2:] != b.shape[-2:]
            or
            a.shape[-2:] != mask.shape[-2:]
        ):
            raise RuntimeError(
                f"Shape mismatch for {stem}: "
                f"A={tuple(a.shape)}, "
                f"B={tuple(b.shape)}, "
                f"mask={tuple(mask.shape)}"
            )

        # ----------------------------------------------------
        # synchronized augmentation
        # ----------------------------------------------------

        if self.augment:

            if random.random() < 0.5:
                a = TF.hflip(a)
                b = TF.hflip(b)
                mask = TF.hflip(mask)

            if random.random() < 0.5:
                a = TF.vflip(a)
                b = TF.vflip(b)
                mask = TF.vflip(mask)

            k = random.randint(0, 3)

            if k:
                a = torch.rot90(
                    a,
                    k,
                    dims=(-2, -1),
                )

                b = torch.rot90(
                    b,
                    k,
                    dims=(-2, -1),
                )

                mask = torch.rot90(
                    mask,
                    k,
                    dims=(-2, -1),
                )

        # [T1 RGB, T2 RGB] -> [6,H,W]
        x = torch.cat(
            [a, b],
            dim=0,
        )

        return x, mask, stem


# ============================================================
# Loss
# ============================================================

def dice_loss_from_logits(
    logits,
    target,
    eps=1e-6,
):
    prob = torch.sigmoid(logits)

    prob = prob.flatten(1)
    target = target.flatten(1)

    inter = (
        prob * target
    ).sum(dim=1)

    dice = (
        2.0 * inter + eps
    ) / (
        prob.sum(dim=1)
        + target.sum(dim=1)
        + eps
    )

    return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):

    def __init__(
        self,
        bce_weight=0.5,
        dice_weight=0.5,
    ):
        super().__init__()

        self.bce = (
            nn.BCEWithLogitsLoss()
        )

        self.bce_weight = float(
            bce_weight
        )

        self.dice_weight = float(
            dice_weight
        )

    def forward(
        self,
        logits,
        target,
    ):
        return (
            self.bce_weight
            * self.bce(
                logits,
                target,
            )
            +
            self.dice_weight
            * dice_loss_from_logits(
                logits,
                target,
            )
        )


# ============================================================
# Metrics
# ============================================================

@torch.no_grad()
def confusion_from_logits(
    logits,
    target,
    threshold=0.5,
):
    prob = torch.sigmoid(logits)

    pred = prob >= threshold
    gt = target >= 0.5

    tp = torch.logical_and(
        pred,
        gt,
    ).sum().item()

    fp = torch.logical_and(
        pred,
        ~gt,
    ).sum().item()

    fn = torch.logical_and(
        ~pred,
        gt,
    ).sum().item()

    tn = torch.logical_and(
        ~pred,
        ~gt,
    ).sum().item()

    return (
        int(tp),
        int(fp),
        int(fn),
        int(tn),
    )


def metrics_from_counts(
    tp,
    fp,
    fn,
    tn,
):
    eps = 1e-12

    p = tp / (
        tp + fp + eps
    )

    r = tp / (
        tp + fn + eps
    )

    f1 = (
        2 * p * r
        / (p + r + eps)
    )

    iou = tp / (
        tp
        + fp
        + fn
        + eps
    )

    oa = (
        tp + tn
    ) / (
        tp
        + fp
        + fn
        + tn
        + eps
    )

    return {
        "precision": p,
        "recall": r,
        "f1": f1,
        "iou": iou,
        "dice": f1,
        "oa": oa,
    }


# ============================================================
# Scheduler
# ============================================================

def build_scheduler(
    optimizer,
    epochs,
    warmup_epochs,
):

    def lr_lambda(epoch):

        if epoch < warmup_epochs:

            return float(
                epoch + 1
            ) / max(
                1,
                warmup_epochs,
            )

        progress = (
            epoch - warmup_epochs
        ) / max(
            1,
            epochs - warmup_epochs,
        )

        progress = min(
            max(
                progress,
                0.0,
            ),
            1.0,
        )

        return (
            0.5
            * (
                1.0
                + math.cos(
                    math.pi
                    * progress
                )
            )
        )

    return (
        torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lr_lambda,
        )
    )


# ============================================================
# AMP
# ============================================================

def get_amp_objects(enabled):

    if (
        hasattr(torch, "amp")
        and
        hasattr(
            torch.amp,
            "GradScaler",
        )
    ):

        try:
            scaler = (
                torch.amp.GradScaler(
                    "cuda",
                    enabled=enabled,
                )
            )

        except TypeError:
            scaler = (
                torch.amp.GradScaler(
                    enabled=enabled
                )
            )

    else:

        scaler = (
            torch.cuda.amp.GradScaler(
                enabled=enabled
            )
        )

    return scaler


def autocast_context(enabled):

    if (
        hasattr(torch, "amp")
        and
        hasattr(
            torch.amp,
            "autocast",
        )
    ):
        return (
            torch.amp.autocast(
                "cuda",
                enabled=enabled,
            )
        )

    return (
        torch.cuda.amp.autocast(
            enabled=enabled
        )
    )


# ============================================================
# Model registry
# ============================================================

MODEL_SPECS = {

    # --------------------------------------------------------
    # Ours / Ablations
    # --------------------------------------------------------

    "a0_siam_resnet18_fpn": {
        "module":
            "models.siam_resnet18_fpn",

        "classes": [
            "SiameseResNet18FPN",
        ],
    },

    "a1_2d3d_fusion": {
        "module":
            "models.a1_2d3d_fusion",

        "classes": [
            "A1_Siam_2D3D_Fusion",
        ],
    },

    "a2_bidirectional_temporal": {
        "module":
            "models.a2_bidirectional_temporal",

        "classes": [
            "A2_BidirectionalTemporalFusion",
        ],
    },

    "a3_disagreement_reliability": {
        "module":
            "models.a3_disagreement_reliability",

        "classes": [
            "A3_DisagreementReliabilityFusion",
        ],
    },

    "a5_v2_stable_residual": {
        "module":
            "models.a5_v2_stable_residual",

        "classes": [
            "A5_StableResidual",
        ],
    },

    "a5_pvtv2_b2": {
        "module":
            "models.a5_pvtv2_b2",

        "classes": [
            "A5_PVTv2B2",
        ],
    },

    "a5_hddf": {
        "module":
            "models.a5_hddf",

        "classes": [
            "A5_HDDF",
        ],
    },

    # --------------------------------------------------------
    # Comparison methods
    # --------------------------------------------------------

    "fc_siam_diff": {
        "module":
            "models.fc_siam_diff",

        "classes": [
            "FC_Siam_Diff_Adapter",
        ],
    },

    "snunet_cd": {
        "module":
            "models.snunet_cd",

        "classes": [
            "SNUNet_CD_Adapter",
        ],
    },

    "bit_cd": {
        "module":
            "models.bit_cd",

        "classes": [
            "BIT_CD_Adapter",
        ],
    },

    "changeformer_v6": {
        "module":
            "models.changeformer_v6",

        "classes": [
            "ChangeFormerV6Adapter",
        ],
    },

    "mambabcd_tiny": {
        "module":
            "models.mambabcd_tiny",

        "classes": [
            "MambaBCDTinyAdapter",
        ],
    },
}


# ============================================================
# Model loading
# ============================================================

def locate_model_class(model_name):

    if model_name not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model: {model_name}"
        )

    spec = MODEL_SPECS[
        model_name
    ]

    try:
        module = importlib.import_module(
            spec["module"]
        )

    except Exception as e:

        raise RuntimeError(
            "\nFailed to import model module.\n"
            f"model  : {model_name}\n"
            f"module : {spec['module']}\n"
            f"error  : {repr(e)}"
        ) from e

    for class_name in spec["classes"]:

        if hasattr(
            module,
            class_name,
        ):

            cls = getattr(
                module,
                class_name,
            )

            if (
                inspect.isclass(cls)
                and
                issubclass(
                    cls,
                    nn.Module,
                )
            ):

                print(
                    f"[MODEL] {model_name} -> "
                    f"{spec['module']}."
                    f"{class_name}"
                )

                return cls

    found = []

    for (
        name,
        obj,
    ) in inspect.getmembers(
        module,
        inspect.isclass,
    ):

        if (
            issubclass(
                obj,
                nn.Module,
            )
            and
            obj is not nn.Module
            and
            obj.__module__
            == module.__name__
        ):
            found.append(name)

    raise RuntimeError(
        "\nCould not determine model class.\n"
        f"Model  : {model_name}\n"
        f"Module : {spec['module']}\n"
        f"Tried  : {spec['classes']}\n"
        f"Found  : {found}"
    )


# ============================================================
# Pretrained handling
# ============================================================

def resolve_pretrained(
    model_name,
    args,
):
    """
    Different model families use different pretrained conventions.

    Most models:
        pretrained = True / False

    MambaBCD:
        pretrained = checkpoint path / None

    Therefore MambaBCD MUST NOT receive True or False.
    """

    # --------------------------------------------------------
    # MambaBCD special handling
    # --------------------------------------------------------

    if model_name == "mambabcd_tiny":

        if (
            args.no_pretrained
            and
            args.pretrained_path
        ):
            raise ValueError(
                "For mambabcd_tiny, "
                "--no_pretrained and "
                "--pretrained_path cannot "
                "be used together."
            )

        if args.pretrained_path:

            path = Path(
                args.pretrained_path
            )

            if not path.exists():
                raise FileNotFoundError(
                    "MambaBCD pretrained "
                    f"checkpoint not found: "
                    f"{path}"
                )

            print(
                "[PRETRAIN] MambaBCD "
                f"checkpoint: {path}"
            )

            return str(path)

        print(
            "[PRETRAIN] MambaBCD: "
            "None (training without "
            "external backbone checkpoint)"
        )

        return None

    # --------------------------------------------------------
    # Other models
    # --------------------------------------------------------

    if args.pretrained_path:

        raise ValueError(
            "--pretrained_path is currently "
            "reserved for mambabcd_tiny. "
            f"Current model: {model_name}"
        )

    value = not args.no_pretrained

    print(
        "[PRETRAIN] standard bool: "
        f"{value}"
    )

    return value


def construct_model(
    model_name,
    args,
):
    cls = locate_model_class(
        model_name
    )

    pretrained_value = (
        resolve_pretrained(
            model_name,
            args,
        )
    )

    available_kwargs = {

        # channel aliases
        "in_channels": 6,
        "input_channels": 6,

        # output aliases
        "out_channels": 1,
        "num_classes": 1,

        # pretrained
        "pretrained":
            pretrained_value,

        # common
        "fpn_channels":
            args.fpn_channels,

        "dropout":
            args.dropout,

        "normalize_input":
            True,

        "return_aux":
            False,

        # A5-HDDF
        "dpdr_beta":
            args.dpdr_beta,

        "dpdr_gate_bias":
            args.dpdr_gate_bias,

        # A3 / A5
        "a3_gamma":
            args.a3_gamma,

        "a3_gate_bias":
            args.a3_gate_bias,

        # alternative argument names
        "gamma":
            args.a3_gamma,

        "gate_bias":
            args.a3_gate_bias,
    }

    sig = inspect.signature(
        cls.__init__
    )

    accepted = set(
        sig.parameters.keys()
    )

    accepted.discard("self")

    kwargs = {
        k: v
        for k, v
        in available_kwargs.items()
        if k in accepted
    }

    print(
        "[MODEL] constructor kwargs:"
    )

    print(kwargs)

    try:

        model = cls(
            **kwargs
        )

    except Exception as e:

        raise RuntimeError(
            "\nModel construction failed.\n"
            f"model     = {model_name}\n"
            f"class     = {cls.__name__}\n"
            f"signature = {sig}\n"
            f"kwargs    = {kwargs}\n"
            f"error     = {repr(e)}"
        ) from e

    return model


# ============================================================
# Output adapter
# ============================================================

def extract_logits(output):
    """
    Normalize common model outputs into one BCHW tensor.
    """

    if torch.is_tensor(output):
        return output

    if isinstance(
        output,
        dict,
    ):

        for key in [
            "logits",
            "pred",
            "out",
            "change",
            "main",
        ]:

            if (
                key in output
                and
                torch.is_tensor(
                    output[key]
                )
            ):
                return output[key]

        tensors = [
            v
            for v
            in output.values()
            if torch.is_tensor(v)
        ]

        if len(tensors) == 1:
            return tensors[0]

    if isinstance(
        output,
        (list, tuple),
    ):

        tensors = [
            x
            for x in output
            if torch.is_tensor(x)
        ]

        if tensors:
            return tensors[0]

    raise TypeError(
        "Unsupported model output type: "
        f"{type(output)}"
    )


# ============================================================
# Forward adapter
# ============================================================

def forward_model(
    model,
    x,
    input_mode,
):

    t1 = x[:, :3]
    t2 = x[:, 3:6]

    if input_mode == "concat":

        output = model(x)

    elif input_mode == "list":

        output = model(
            [t1, t2]
        )

    elif input_mode == "two":

        output = model(
            t1,
            t2,
        )

    else:

        raise ValueError(
            "Invalid input mode: "
            f"{input_mode}"
        )

    return extract_logits(
        output
    )


@torch.no_grad()
def detect_input_mode(
    model,
    sample,
    requested_mode,
):

    if requested_mode != "auto":

        print(
            "[MODEL] input mode forced: "
            f"{requested_mode}"
        )

        # smoke test even when forced
        y = forward_model(
            model,
            sample,
            requested_mode,
        )

        print(
            "[MODEL] smoke output shape: "
            f"{tuple(y.shape)}"
        )

        return requested_mode

    model.eval()

    errors = {}

    for mode in [
        "concat",
        "list",
        "two",
    ]:

        try:

            y = forward_model(
                model,
                sample,
                mode,
            )

            if not torch.is_tensor(y):

                raise TypeError(
                    "Output is not Tensor."
                )

            if y.ndim != 4:

                raise RuntimeError(
                    "Expected BCHW logits, "
                    f"got {tuple(y.shape)}"
                )

            print(
                "[MODEL] auto detected "
                f"input mode: {mode}"
            )

            print(
                "[MODEL] smoke output shape: "
                f"{tuple(y.shape)}"
            )

            model.train()

            return mode

        except Exception as e:

            errors[mode] = repr(e)

    raise RuntimeError(
        "\nUnable to determine "
        "forward input mode.\n"
        f"concat error: "
        f"{errors.get('concat')}\n"
        f"list error: "
        f"{errors.get('list')}\n"
        f"two error: "
        f"{errors.get('two')}"
    )


# ============================================================
# Checkpoint
# ============================================================

def save_full_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch,
    best_f1,
    best_iou,
    args,
    input_mode,
):

    tmp_path = Path(
        str(path) + ".tmp"
    )

    payload = {

        "epoch":
            epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "scaler_state_dict":
            scaler.state_dict(),

        "best_f1":
            best_f1,

        "best_iou":
            best_iou,

        "model_name":
            args.model,

        "input_mode":
            input_mode,

        "args":
            vars(args),
    }

    torch.save(
        payload,
        tmp_path,
    )

    tmp_path.replace(path)


# ============================================================
# Arguments
# ============================================================

def parse_args():

    p = argparse.ArgumentParser(
        "Unified Change Detection Training"
    )

    p.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(
            MODEL_SPECS.keys()
        ),
    )

    p.add_argument(
        "--data_root",
        type=str,
        default="./processed/CLCD",
    )

    p.add_argument(
        "--save_dir",
        type=str,
        required=True,
    )

    p.add_argument(
        "--epochs",
        type=int,
        default=300,
    )

    p.add_argument(
        "--batch_size",
        type=int,
        default=16,
    )

    p.add_argument(
        "--accumulation_steps",
        type=int,
        default=2,
    )

    p.add_argument(
        "--lr",
        type=float,
        default=3e-4,
    )

    p.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
    )

    p.add_argument(
        "--warmup_epochs",
        type=int,
        default=10,
    )

    p.add_argument(
        "--num_workers",
        type=int,
        default=8,
    )

    p.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    p.add_argument(
        "--fpn_channels",
        type=int,
        default=128,
    )

    p.add_argument(
        "--dropout",
        type=float,
        default=0.0,
    )

    # --------------------------------------------------------
    # Pretrained
    # --------------------------------------------------------

    p.add_argument(
        "--no_pretrained",
        action="store_true",
        help=(
            "Disable standard bool-style "
            "pretraining for models that "
            "support pretrained=True/False."
        ),
    )

    p.add_argument(
        "--pretrained_path",
        type=str,
        default="",
        help=(
            "External pretrained checkpoint "
            "path. Currently used for "
            "mambabcd_tiny only."
        ),
    )

    # --------------------------------------------------------
    # AMP
    # --------------------------------------------------------

    p.add_argument(
        "--amp",
        action="store_true",
    )

    # --------------------------------------------------------
    # A5-HDDF
    # --------------------------------------------------------

    p.add_argument(
        "--dpdr_beta",
        type=float,
        default=0.10,
    )

    p.add_argument(
        "--dpdr_gate_bias",
        type=float,
        default=-1.0,
    )

    # --------------------------------------------------------
    # A3 / A5
    # --------------------------------------------------------

    p.add_argument(
        "--a3_gamma",
        type=float,
        default=0.10,
    )

    p.add_argument(
        "--a3_gate_bias",
        type=float,
        default=-2.0,
    )

    # --------------------------------------------------------
    # Model input
    # --------------------------------------------------------

    p.add_argument(
        "--input_mode",
        choices=[
            "auto",
            "concat",
            "list",
            "two",
        ],
        default="auto",
    )

    # --------------------------------------------------------
    # Resume
    # --------------------------------------------------------

    p.add_argument(
        "--auto_resume",
        action="store_true",
    )

    return p.parse_args()


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()

    set_seed(
        args.seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    save_dir = Path(
        args.save_dir
    )

    save_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # Dataset
    # ========================================================

    train_set = ChangeDataset(
        args.data_root,
        "train",
        augment=True,
    )

    val_set = ChangeDataset(
        args.data_root,
        "val",
        augment=False,
    )

    train_loader = DataLoader(
        train_set,

        batch_size=
            args.batch_size,

        shuffle=True,

        num_workers=
            args.num_workers,

        pin_memory=
            device.type == "cuda",

        drop_last=False,

        persistent_workers=
            args.num_workers > 0,
    )

    val_loader = DataLoader(
        val_set,

        batch_size=
            args.batch_size,

        shuffle=False,

        num_workers=
            args.num_workers,

        pin_memory=
            device.type == "cuda",

        drop_last=False,

        persistent_workers=
            args.num_workers > 0,
    )

    # ========================================================
    # Model
    # ========================================================

    model = construct_model(
        args.model,
        args,
    ).to(device)

    params = sum(
        p.numel()
        for p
        in model.parameters()
    )

    trainable = sum(
        p.numel()
        for p
        in model.parameters()
        if p.requires_grad
    )

    # ========================================================
    # Smoke test / input mode
    # ========================================================

    x_smoke, _, _ = next(
        iter(train_loader)
    )

    x_smoke = x_smoke[
        : min(
            2,
            x_smoke.shape[0],
        )
    ].to(device)

    input_mode = (
        detect_input_mode(
            model,
            x_smoke,
            args.input_mode,
        )
    )

    del x_smoke

    if device.type == "cuda":
        torch.cuda.empty_cache()

    # ========================================================
    # Loss / optimizer / scheduler
    # ========================================================

    criterion = BCEDiceLoss(
        bce_weight=0.5,
        dice_weight=0.5,
    )

    optimizer = (
        torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=
                args.weight_decay,
        )
    )

    scheduler = (
        build_scheduler(
            optimizer,
            args.epochs,
            args.warmup_epochs,
        )
    )

    amp_enabled = bool(
        args.amp
        and
        device.type == "cuda"
    )

    scaler = get_amp_objects(
        amp_enabled
    )

    # ========================================================
    # Resume
    # ========================================================

    start_epoch = 0
    best_f1 = -1.0
    best_iou = -1.0

    last_path = (
        save_dir
        / "last.pth"
    )

    if (
        args.auto_resume
        and
        last_path.exists()
    ):

        ckpt = torch.load(
            last_path,
            map_location="cpu",
            weights_only=False,
        )

        if (
            "model_name" in ckpt
            and
            ckpt["model_name"]
            != args.model
        ):
            raise RuntimeError(
                "Checkpoint model mismatch: "
                f"{ckpt['model_name']} "
                "vs "
                f"{args.model}"
            )

        model.load_state_dict(
            ckpt[
                "model_state_dict"
            ],
            strict=True,
        )

        optimizer.load_state_dict(
            ckpt[
                "optimizer_state_dict"
            ]
        )

        scheduler.load_state_dict(
            ckpt[
                "scheduler_state_dict"
            ]
        )

        if (
            "scaler_state_dict"
            in ckpt
        ):
            scaler.load_state_dict(
                ckpt[
                    "scaler_state_dict"
                ]
            )

        start_epoch = (
            int(
                ckpt["epoch"]
            )
            + 1
        )

        best_f1 = float(
            ckpt.get(
                "best_f1",
                -1.0,
            )
        )

        best_iou = float(
            ckpt.get(
                "best_iou",
                -1.0,
            )
        )

        if (
            "input_mode"
            in ckpt
        ):
            input_mode = (
                ckpt[
                    "input_mode"
                ]
            )

        print(
            f"[RESUME] {last_path} "
            f"-> next epoch "
            f"{start_epoch + 1}"
        )

    elif args.auto_resume:

        print(
            "[RESUME] --auto_resume "
            "was specified, but "
            f"{last_path} does not exist. "
            "Starting from scratch."
        )

    # ========================================================
    # Save run arguments
    # ========================================================

    run_args = dict(
        vars(args)
    )

    run_args[
        "resolved_input_mode"
    ] = input_mode

    run_args[
        "parameters"
    ] = params

    run_args[
        "trainable_parameters"
    ] = trainable

    with (
        save_dir
        / "train_args.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            run_args,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # ========================================================
    # Header
    # ========================================================

    print("=" * 80)

    print(
        "Unified Change Detection Training"
    )

    print(
        "Model            :",
        args.model,
    )

    print(
        "Data             :",
        args.data_root,
    )

    print(
        "Device           :",
        device,
    )

    print(
        "Parameters       :",
        f"{params / 1e6:.3f} M",
    )

    print(
        "Trainable        :",
        f"{trainable / 1e6:.3f} M",
    )

    print(
        "Input mode       :",
        input_mode,
    )

    print(
        "AMP              :",
        amp_enabled,
    )

    print(
        "Micro batch      :",
        args.batch_size,
    )

    print(
        "Accumulation     :",
        args.accumulation_steps,
    )

    print(
        "Effective batch  :",
        args.batch_size
        * args.accumulation_steps,
    )

    if (
        args.model
        == "mambabcd_tiny"
    ):

        print(
            "Mamba pretrained :",
            args.pretrained_path
            if args.pretrained_path
            else "None"
        )

    print("=" * 80)

    history_path = (
        save_dir
        / "history.jsonl"
    )

    # ========================================================
    # Training
    # ========================================================

    for epoch in range(
        start_epoch,
        args.epochs,
    ):

        model.train()

        optimizer.zero_grad(
            set_to_none=True
        )

        train_loss_sum = 0.0
        train_batches = 0

        tp = 0
        fp = 0
        fn = 0
        tn = 0

        # ----------------------------------------------------
        # Train
        # ----------------------------------------------------

        for (
            step,
            (
                x,
                mask,
                _,
            ),
        ) in enumerate(
            train_loader
        ):

            x = x.to(
                device,
                non_blocking=True,
            )

            mask = mask.to(
                device,
                non_blocking=True,
            )

            with autocast_context(
                amp_enabled
            ):

                logits = (
                    forward_model(
                        model,
                        x,
                        input_mode,
                    )
                )

                if (
                    logits.shape[-2:]
                    !=
                    mask.shape[-2:]
                ):
                    logits = F.interpolate(
                        logits,
                        size=
                            mask.shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )

                loss = criterion(
                    logits,
                    mask,
                )

                loss_for_backward = (
                    loss
                    /
                    max(
                        args.accumulation_steps,
                        1,
                    )
                )

            scaler.scale(
                loss_for_backward
            ).backward()

            is_update = (
                (
                    step + 1
                )
                %
                args.accumulation_steps
                == 0
                or
                (
                    step + 1
                )
                ==
                len(train_loader)
            )

            if is_update:

                scaler.step(
                    optimizer
                )

                scaler.update()

                optimizer.zero_grad(
                    set_to_none=True
                )

            train_loss_sum += float(
                loss.item()
            )

            train_batches += 1

            c = (
                confusion_from_logits(
                    logits.detach(),
                    mask,
                    threshold=0.5,
                )
            )

            tp += c[0]
            fp += c[1]
            fn += c[2]
            tn += c[3]

        train_metrics = (
            metrics_from_counts(
                tp,
                fp,
                fn,
                tn,
            )
        )

        train_loss = (
            train_loss_sum
            /
            max(
                train_batches,
                1,
            )
        )

        # ====================================================
        # Validation
        # ====================================================

        model.eval()

        val_loss_sum = 0.0
        val_batches = 0

        vtp = 0
        vfp = 0
        vfn = 0
        vtn = 0

        with torch.no_grad():

            for (
                x,
                mask,
                _,
            ) in val_loader:

                x = x.to(
                    device,
                    non_blocking=True,
                )

                mask = mask.to(
                    device,
                    non_blocking=True,
                )

                with autocast_context(
                    amp_enabled
                ):

                    logits = (
                        forward_model(
                            model,
                            x,
                            input_mode,
                        )
                    )

                    if (
                        logits.shape[-2:]
                        !=
                        mask.shape[-2:]
                    ):

                        logits = F.interpolate(
                            logits,
                            size=
                                mask.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        )

                    loss = criterion(
                        logits,
                        mask,
                    )

                val_loss_sum += float(
                    loss.item()
                )

                val_batches += 1

                c = (
                    confusion_from_logits(
                        logits,
                        mask,
                        threshold=0.5,
                    )
                )

                vtp += c[0]
                vfp += c[1]
                vfn += c[2]
                vtn += c[3]

        val_loss = (
            val_loss_sum
            /
            max(
                val_batches,
                1,
            )
        )

        val_metrics = (
            metrics_from_counts(
                vtp,
                vfp,
                vfn,
                vtn,
            )
        )

        # ====================================================
        # Scheduler
        # ====================================================

        scheduler.step()

        lr_now = (
            optimizer
            .param_groups[0]["lr"]
        )

        # ====================================================
        # History
        # ====================================================

        record = {

            "epoch":
                epoch,

            "lr":
                lr_now,

            "train_loss":
                train_loss,

            "train":
                train_metrics,

            "val_loss":
                val_loss,

            "val":
                val_metrics,

            "model":
                args.model,

            "input_mode":
                input_mode,
        }

        with history_path.open(
            "a",
            encoding="utf-8",
        ) as f:

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )

        print(
            f"[{epoch+1:03d}/"
            f"{args.epochs}] "
            f"lr={lr_now:.3e} "
            f"train_loss="
            f"{train_loss:.4f} "
            f"train_f1="
            f"{train_metrics['f1']:.4f} "
            f"val_loss="
            f"{val_loss:.4f} "
            f"val_f1="
            f"{val_metrics['f1']:.4f} "
            f"val_iou="
            f"{val_metrics['iou']:.4f}"
        )

        # ====================================================
        # Save best F1
        # ====================================================

        if (
            val_metrics["f1"]
            > best_f1
        ):

            best_f1 = (
                val_metrics["f1"]
            )

            torch.save(
                {

                    "model_state_dict":
                        model.state_dict(),

                    "epoch":
                        epoch,

                    "best_f1":
                        best_f1,

                    "best_iou":
                        best_iou,

                    "model_name":
                        args.model,

                    "input_mode":
                        input_mode,

                    "args":
                        vars(args),

                    "params":
                        params,

                },

                save_dir
                / "best_f1.pth",
            )

            print(
                "  [SAVE] "
                "best_f1.pth "
                f"F1="
                f"{best_f1:.6f}"
            )

        # ====================================================
        # Save best IoU
        # ====================================================

        if (
            val_metrics["iou"]
            > best_iou
        ):

            best_iou = (
                val_metrics["iou"]
            )

            torch.save(
                {

                    "model_state_dict":
                        model.state_dict(),

                    "epoch":
                        epoch,

                    "best_f1":
                        best_f1,

                    "best_iou":
                        best_iou,

                    "model_name":
                        args.model,

                    "input_mode":
                        input_mode,

                    "args":
                        vars(args),

                    "params":
                        params,

                },

                save_dir
                / "best_iou.pth",
            )

            print(
                "  [SAVE] "
                "best_iou.pth "
                f"IoU="
                f"{best_iou:.6f}"
            )

        # ====================================================
        # Last checkpoint
        # ====================================================

        save_full_checkpoint(
            last_path,
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best_f1,
            best_iou,
            args,
            input_mode,
        )

    # ========================================================
    # Finished
    # ========================================================

    print("=" * 80)

    print(
        "Training finished."
    )

    print(
        "Best val F1 @0.5:",
        best_f1,
    )

    print(
        "Best val IoU @0.5:",
        best_iou,
    )

    print("=" * 80)


if __name__ == "__main__":
    main()