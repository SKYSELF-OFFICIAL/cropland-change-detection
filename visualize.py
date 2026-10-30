# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF


# ============================================================
# Configuration
# ============================================================

IMG_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
}


# ============================================================
# Model registry
# ============================================================

MODEL_SPECS = {

    # --------------------------------------------------------
    # Ours / Ablation models
    # --------------------------------------------------------

    "a0_siam_resnet18_fpn": {
        "module": "models.siam_resnet18_fpn",
        "classes": ["SiameseResNet18FPN"],
    },

    "a1_2d3d_fusion": {
        "module": "models.a1_2d3d_fusion",
        "classes": ["A1_Siam_2D3D_Fusion"],
    },

    "a2_bidirectional_temporal": {
        "module": "models.a2_bidirectional_temporal",
        "classes": ["A2_BidirectionalTemporalFusion"],
    },

    "a3_disagreement_reliability": {
        "module": "models.a3_disagreement_reliability",
        "classes": ["A3_DisagreementReliabilityFusion"],
    },

    "a5_v2_stable_residual": {
        "module": "models.a5_v2_stable_residual",
        "classes": ["A5_StableResidual"],
    },

    "a5_pvtv2_b2": {
        "module": "models.a5_pvtv2_b2",
        "classes": ["A5_PVTv2B2"],
    },

    "a5_hddf": {
        "module": "models.a5_hddf",
        "classes": ["A5_HDDF"],
    },

    "a5_pvtv2_b2_apcc": {
        "module": "models.a5_pvtv2_b2_apcc",
        "classes": ["A5_PVTv2B2"],
    },

    # --------------------------------------------------------
    # Comparison methods
    # --------------------------------------------------------

    "fc_siam_diff": {
        "module": "models.fc_siam_diff",
        "classes": ["FC_Siam_Diff_Adapter"],
    },

    "snunet_cd": {
        "module": "models.snunet_cd",
        "classes": ["SNUNet_CD_Adapter"],
    },

    "bit_cd": {
        "module": "models.bit_cd",
        "classes": ["BIT_CD_Adapter"],
    },

    "changeformer_v6": {
        "module": "models.changeformer_v6",
        "classes": ["ChangeFormerV6Adapter"],
    },

    "mambabcd_tiny": {
        "module": "models.mambabcd_tiny",
        "classes": ["MambaBCDTinyAdapter"],
    },
}


# ============================================================
# Dataset
# ============================================================

class EvalChangeDataset(Dataset):

    def __init__(self, root, split):

        self.root = Path(root)
        self.split = split

        self.a_dir = self.root / split / "A"
        self.b_dir = self.root / split / "B"
        self.l_dir = self.root / split / "label"

        for directory in [
            self.a_dir,
            self.b_dir,
            self.l_dir,
        ]:
            if not directory.exists():
                raise FileNotFoundError(
                    f"Missing directory: {directory}"
                )

        a_map = {
            p.stem: p
            for p in self.a_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        }

        b_map = {
            p.stem: p
            for p in self.b_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        }

        l_map = {
            p.stem: p
            for p in self.l_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        }

        stems = sorted(
            set(a_map) & set(b_map) & set(l_map)
        )

        if not stems:
            raise RuntimeError(
                f"No matched A/B/label samples in "
                f"{self.root / split}"
            )

        if (
            len(stems) != len(a_map)
            or len(stems) != len(b_map)
            or len(stems) != len(l_map)
        ):
            print(
                "[WARNING] Dataset file counts differ: "
                f"A={len(a_map)}, "
                f"B={len(b_map)}, "
                f"label={len(l_map)}, "
                f"matched={len(stems)}"
            )

        self.samples = [
            (a_map[s], b_map[s], l_map[s], s)
            for s in stems
        ]

        print("=" * 72)
        print(f"Dataset split : {split}")
        print(f"A             : {self.a_dir}")
        print(f"B             : {self.b_dir}")
        print(f"label         : {self.l_dir}")
        print(f"samples       : {len(self.samples)}")
        print("=" * 72)

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def load_rgb(path):

        # RGBA -> RGB.
        # Important for PX_CLCD.
        with Image.open(path) as img:
            image = img.convert("RGB")
            return TF.to_tensor(image)

    @staticmethod
    def load_mask(path):

        with Image.open(path) as img:
            arr = np.asarray(
                img.convert("L"),
                dtype=np.uint8,
            )

        if arr.max() <= 1:
            mask = (arr > 0).astype(np.float32)
        else:
            mask = (arr >= 128).astype(np.float32)

        return mask

    def __getitem__(self, idx):

        a_path, b_path, l_path, stem = self.samples[idx]

        a = self.load_rgb(a_path)
        b = self.load_rgb(b_path)
        gt = self.load_mask(l_path)

        if (
            a.shape[-2:] != b.shape[-2:]
            or a.shape[-2:] != gt.shape[-2:]
        ):
            raise RuntimeError(
                f"Shape mismatch for {stem}: "
                f"A={tuple(a.shape)}, "
                f"B={tuple(b.shape)}, "
                f"GT={tuple(gt.shape)}"
            )

        # [T1_RGB, T2_RGB] -> 6 channels.
        x = torch.cat([a, b], dim=0)

        return (
            x,
            torch.from_numpy(gt),
            stem,
        )


def collate_one(batch):

    if len(batch) != 1:
        raise ValueError("Evaluation batch size must be 1")

    x, gt, stem = batch[0]

    return x.unsqueeze(0), gt, stem


# ============================================================
# Metrics
# ============================================================

def counts(prob, gt, threshold):

    pred = prob >= threshold
    gt_bool = gt >= 0.5

    tp = int(np.logical_and(pred, gt_bool).sum())
    fp = int(np.logical_and(pred, ~gt_bool).sum())
    fn = int(np.logical_and(~pred, gt_bool).sum())
    tn = int(np.logical_and(~pred, ~gt_bool).sum())

    return tp, fp, fn, tn


def metrics(tp, fp, fn, tn):

    eps = 1e-12

    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)

    f1 = (
        2.0 * precision * recall
        / (precision + recall + eps)
    )

    iou = tp / (tp + fp + fn + eps)

    oa = (
        (tp + tn)
        / (tp + fp + fn + tn + eps)
    )

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "iou": float(iou),
        "dice": float(f1),
        "oa": float(oa),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def aggregate_metrics(prob_list, gt_list, threshold):

    tp = fp = fn = tn = 0
    per_image = []

    for prob, gt in zip(prob_list, gt_list):

        c = counts(prob, gt, threshold)

        tp += c[0]
        fp += c[1]
        fn += c[2]
        tn += c[3]

        per_image.append(metrics(*c))

    overall = metrics(tp, fp, fn, tn)

    mean_metrics = {
        key: float(
            np.mean([m[key] for m in per_image])
        )
        for key in [
            "precision",
            "recall",
            "f1",
            "iou",
            "dice",
            "oa",
        ]
    }

    return overall, mean_metrics, per_image


# ============================================================
# Visualization
# ============================================================

def save_pred(prob, threshold, path):

    pred = (
        (prob >= threshold).astype(np.uint8) * 255
    )

    Image.fromarray(pred).save(path)


def save_error_map(prob, gt, threshold, path):

    pred = prob >= threshold
    gt_bool = gt >= 0.5

    h, w = gt.shape

    rgb = np.zeros(
        (h, w, 3),
        dtype=np.uint8,
    )

    # TP: white.
    rgb[np.logical_and(pred, gt_bool)] = [255, 255, 255]

    # FP: red.
    rgb[np.logical_and(pred, ~gt_bool)] = [255, 0, 0]

    # FN: blue.
    rgb[np.logical_and(~pred, gt_bool)] = [0, 0, 255]

    # TN: black.

    Image.fromarray(rgb).save(path)


# ============================================================
# Model registry utilities
# ============================================================

def locate_model_class(model_name):

    if model_name not in MODEL_SPECS:
        raise ValueError(f"Unknown model: {model_name}")

    spec = MODEL_SPECS[model_name]

    try:
        module = importlib.import_module(spec["module"])
    except Exception as exc:
        raise RuntimeError(
            f"Failed to import model module: {spec['module']}\n"
            f"Original error: {repr(exc)}"
        ) from exc

    for class_name in spec["classes"]:

        if hasattr(module, class_name):

            cls = getattr(module, class_name)

            if (
                inspect.isclass(cls)
                and issubclass(cls, nn.Module)
            ):
                print(
                    f"[MODEL] {model_name} -> "
                    f"{spec['module']}.{class_name}"
                )
                return cls

    raise RuntimeError(
        f"Model class not found for {model_name}.\n"
        f"Expected: {spec['classes']}"
    )


def build_model(model_name, ckpt_args):

    cls = locate_model_class(model_name)

    # Most models expect pretrained=True/False.
    # MambaBCD expects a checkpoint path or None.
    # Evaluation reconstructs the architecture without
    # external pretrained weights, then loads the
    # complete trained model state_dict.
    pretrained_value = (
        None if model_name == "mambabcd_tiny" else False
    )

    available_kwargs = {
        "in_channels": 6,
        "input_channels": 6,
        "out_channels": 1,
        "num_classes": 1,

        "pretrained": pretrained_value,

        "fpn_channels": int(
            ckpt_args.get("fpn_channels", 128)
        ),

        "dropout": float(
            ckpt_args.get("dropout", 0.0)
        ),

        "normalize_input": True,
        "return_aux": False,

        "dpdr_beta": float(
            ckpt_args.get("dpdr_beta", 0.10)
        ),

        "dpdr_gate_bias": float(
            ckpt_args.get("dpdr_gate_bias", -1.0)
        ),

        "a3_gamma": float(
            ckpt_args.get("a3_gamma", 0.10)
        ),

        "a3_gate_bias": float(
            ckpt_args.get("a3_gate_bias", -2.0)
        ),

        "gamma": float(
            ckpt_args.get("a3_gamma", 0.10)
        ),

        "gate_bias": float(
            ckpt_args.get("a3_gate_bias", -2.0)
        ),
    }

    signature = inspect.signature(cls.__init__)

    accepted = set(signature.parameters.keys())
    accepted.discard("self")

    kwargs = {
        key: value
        for key, value in available_kwargs.items()
        if key in accepted
    }

    print("[MODEL] constructor kwargs:")
    print(kwargs)

    try:
        model = cls(**kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"Failed constructing {model_name}\n"
            f"Signature: {signature}\n"
            f"Arguments: {kwargs}\n"
            f"Error: {repr(exc)}"
        ) from exc

    return model


# ============================================================
# Checkpoint
# ============================================================

def torch_load_compat(path):

    try:
        return torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location="cpu",
        )


def load_model(checkpoint_path, requested_model, device):

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    # Only load checkpoints from trusted sources.
    ckpt = torch_load_compat(checkpoint_path)

    ckpt_args = {}
    checkpoint_model = None
    checkpoint_input_mode = None
    checkpoint_epoch = None

    if isinstance(ckpt, dict):

        raw_args = ckpt.get("args", {})

        if isinstance(raw_args, dict):
            ckpt_args = raw_args

        checkpoint_model = (
            ckpt.get("model_name")
            or ckpt_args.get("model")
        )

        checkpoint_input_mode = ckpt.get("input_mode")
        checkpoint_epoch = ckpt.get("epoch")

    model_name = requested_model or checkpoint_model

    if not model_name:
        raise RuntimeError(
            "Cannot identify checkpoint model. Pass --model."
        )

    if (
        checkpoint_model is not None
        and checkpoint_model != model_name
    ):
        raise RuntimeError(
            "Checkpoint/model mismatch:\n"
            f"checkpoint: {checkpoint_model}\n"
            f"requested : {model_name}"
        )

    model = build_model(model_name, ckpt_args)

    if (
        isinstance(ckpt, dict)
        and "model_state_dict" in ckpt
    ):
        state = ckpt["model_state_dict"]

    elif (
        isinstance(ckpt, dict)
        and "state_dict" in ckpt
    ):
        state = ckpt["state_dict"]

    else:
        state = ckpt

    if not isinstance(state, dict):
        raise TypeError(
            "Checkpoint does not contain a valid state_dict."
        )

    # DataParallel compatibility.
    if state and all(
        key.startswith("module.")
        for key in state.keys()
    ):
        state = {
            key[len("module."):]: value
            for key, value in state.items()
        }

    # Strict loading is intentional.
    # We must not silently ignore trained parameters.
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Checkpoint weights do not match model {model_name}.\n"
            "Check that the model class and architecture "
            "are the same as those used during training.\n"
            f"Original error:\n{exc}"
        ) from exc

    model.to(device)
    model.eval()

    print("[CHECKPOINT] loaded:", checkpoint_path)
    print("[CHECKPOINT] epoch:", checkpoint_epoch)

    if "seed" in ckpt_args:
        print("[CHECKPOINT] seed:", ckpt_args["seed"])

    return (
        model,
        ckpt,
        model_name,
        checkpoint_input_mode,
        checkpoint_epoch,
        ckpt_args,
    )


# ============================================================
# Output / forward adapter
# ============================================================

def extract_logits(output):

    if torch.is_tensor(output):
        return output

    if isinstance(output, dict):

        for key in [
            "logits",
            "pred",
            "out",
            "change",
            "main",
        ]:
            if (
                key in output
                and torch.is_tensor(output[key])
            ):
                return output[key]

        tensors = [
            value
            for value in output.values()
            if torch.is_tensor(value)
        ]

        if len(tensors) == 1:
            return tensors[0]

    if isinstance(output, (tuple, list)):

        tensors = [
            value
            for value in output
            if torch.is_tensor(value)
        ]

        if tensors:
            return tensors[0]

    raise TypeError(
        f"Unable to extract logits from output: {type(output)}"
    )


def forward_model(model, x, input_mode):

    t1 = x[:, :3]
    t2 = x[:, 3:6]

    if input_mode == "concat":
        output = model(x)

    elif input_mode == "list":
        output = model([t1, t2])

    elif input_mode == "two":
        output = model(t1, t2)

    else:
        raise ValueError(
            f"Unknown input mode: {input_mode}"
        )

    return extract_logits(output)


@torch.no_grad()
def detect_input_mode(model, sample):

    model.eval()

    errors = {}

    for mode in ["concat", "list", "two"]:

        try:
            logits = forward_model(
                model,
                sample,
                mode,
            )

            if not torch.is_tensor(logits):
                raise TypeError("Logits are not a Tensor")

            if logits.ndim != 4:
                raise RuntimeError(
                    f"Expected BCHW logits, got {tuple(logits.shape)}"
                )

            if logits.shape[1] not in (1, 2):
                raise RuntimeError(
                    f"Expected 1/2 channels, got {logits.shape[1]}"
                )

            print(
                f"[MODEL] auto detected input mode: {mode}"
            )
            print(
                f"[MODEL] smoke output: {tuple(logits.shape)}"
            )

            return mode

        except Exception as exc:
            errors[mode] = repr(exc)

    raise RuntimeError(
        "Unable to determine model input mode.\n"
        f"concat: {errors.get('concat')}\n"
        f"list  : {errors.get('list')}\n"
        f"two   : {errors.get('two')}"
    )


# ============================================================
# Threshold
# ============================================================

def select_val_threshold(prob_list, gt_list):

    sweep = []

    for threshold_index in range(10, 91, 5):

        threshold = threshold_index / 100.0

        overall, _, _ = aggregate_metrics(
            prob_list,
            gt_list,
            threshold,
        )

        sweep.append({
            "threshold": threshold,
            **overall,
        })

    best = max(
        sweep,
        key=lambda row: row["f1"],
    )

    return float(best["threshold"]), sweep


def load_threshold_file(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Threshold file not found: {path}"
        )

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if "threshold" not in data:
        raise KeyError(
            "Threshold JSON must contain 'threshold'."
        )

    if (
        "selection_split" in data
        and data["selection_split"] != "val"
    ):
        raise ValueError(
            "Test threshold must be selected on val."
        )

    threshold = float(data["threshold"])

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"Invalid threshold: {threshold}"
        )

    return threshold, data


# ============================================================
# Arguments
# ============================================================

def parse_args():

    p = argparse.ArgumentParser(
        "Unified change detection evaluator"
    )

    p.add_argument(
        "--model",
        type=str,
        default="",
        choices=["", *MODEL_SPECS.keys()],
    )

    p.add_argument(
        "--data_root",
        type=str,
        default="./processed/CLCD",
    )

    p.add_argument(
        "--checkpoint",
        type=str,
        required=True,
    )

    p.add_argument(
        "--split",
        type=str,
        choices=["val", "test"],
        required=True,
    )

    p.add_argument(
        "--save_dir",
        type=str,
        required=True,
    )

    p.add_argument(
        "--threshold_file",
        type=str,
        default="",
    )

    p.add_argument(
        "--num_workers",
        type=int,
        default=4,
    )

    p.add_argument(
        "--save_num",
        type=int,
        default=20,
        help="Number of prediction images, -1 saves all.",
    )

    p.add_argument(
        "--input_size",
        type=int,
        default=0,
        help="Inference image size; 0 keeps original resolution.",
    )

    p.add_argument(
        "--input_mode",
        type=str,
        default="auto",
        choices=["auto", "concat", "list", "two"],
    )

    return p.parse_args()


# ============================================================
# Main
# ============================================================

def main():

    args = parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if args.split == "test" and not args.threshold_file:
        raise ValueError(
            "Test evaluation requires --threshold_file "
            "selected from the source validation set."
        )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    pred_dir = save_dir / "pred_masks"
    err_dir = save_dir / "error_maps"

    pred_dir.mkdir(parents=True, exist_ok=True)
    err_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    dataset = EvalChangeDataset(
        args.data_root,
        args.split,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_one,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    (
        model,
        checkpoint,
        model_name,
        checkpoint_input_mode,
        checkpoint_epoch,
        ckpt_args,
    ) = load_model(
        args.checkpoint,
        args.model,
        device,
    )

    smoke_x, _, _ = next(iter(loader))
    smoke_x = smoke_x.to(device)

    if args.input_size > 0:
        smoke_x = F.interpolate(
            smoke_x,
            size=(args.input_size, args.input_size),
            mode="bilinear",
            align_corners=False,
        )

    if args.input_mode != "auto":
        input_mode = args.input_mode

    elif checkpoint_input_mode in [
        "concat",
        "list",
        "two",
    ]:
        input_mode = checkpoint_input_mode

    else:
        input_mode = detect_input_mode(
            model,
            smoke_x,
        )

    # Always perform smoke test, including stored/forced modes.
    with torch.no_grad():
        smoke_logits = forward_model(
            model,
            smoke_x,
            input_mode,
        )

    if smoke_logits.ndim != 4:
        raise RuntimeError(
            f"Invalid logits shape: {tuple(smoke_logits.shape)}"
        )

    if smoke_logits.shape[1] not in (1, 2):
        raise RuntimeError(
            "Model must produce 1 or 2 output channels."
        )

    print("[MODEL] input mode:", input_mode)
    print("[MODEL] smoke output:", tuple(smoke_logits.shape))

    del smoke_x, smoke_logits

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    prob_list = []
    gt_list = []
    names = []

    total_forward_seconds = 0.0

    print("=" * 72)
    print("Starting inference...")
    print("Model:", model_name)
    print("Split:", args.split)
    print("Samples:", len(dataset))
    print("=" * 72)

    with torch.inference_mode():

        for index, (x, gt, stem) in enumerate(loader):

            x = x.to(device, non_blocking=True)

            if args.input_size > 0:
                x = F.interpolate(
                    x,
                    size=(args.input_size, args.input_size),
                    mode="bilinear",
                    align_corners=False,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()

            t0 = time.perf_counter()

            logits = forward_model(
                model,
                x,
                input_mode,
            )

            if device.type == "cuda":
                torch.cuda.synchronize()

            total_forward_seconds += (
                time.perf_counter() - t0
            )

            # Restore prediction to original label resolution.
            if logits.shape[-2:] != tuple(gt.shape[-2:]):
                logits = F.interpolate(
                    logits.float(),
                    size=gt.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            # Binary segmentation.
            if logits.shape[1] == 1:

                prob = torch.sigmoid(
                    logits.float()
                )[0, 0].cpu().numpy()

            # Two-class segmentation.
            elif logits.shape[1] == 2:

                prob = torch.softmax(
                    logits.float(),
                    dim=1,
                )[0, 1].cpu().numpy()

            else:
                raise RuntimeError(
                    f"Invalid output channels: {logits.shape[1]}"
                )

            gt_np = gt.numpy().astype(np.float32)

            prob_list.append(
                np.asarray(prob, dtype=np.float32)
            )

            gt_list.append(gt_np)
            names.append(stem)

            if (
                (index + 1) % 100 == 0
                or index + 1 == len(dataset)
            ):
                print(
                    f"[EVAL] {index + 1}/{len(dataset)} "
                    "samples processed"
                )

    # --------------------------------------------------------
    # Threshold selection
    # --------------------------------------------------------

    if args.split == "val":

        threshold, sweep = select_val_threshold(
            prob_list,
            gt_list,
        )

        threshold_metadata = {
            "threshold": threshold,
            "selection_split": "val",
            "selection_metric": "global_f1",
            "range": [0.10, 0.90],
            "step": 0.05,
            "model": model_name,
            "dataset_root": str(
                Path(args.data_root).resolve()
            ),
            "checkpoint": str(
                Path(args.checkpoint).resolve()
            ),
        }

        with (
            save_dir / "threshold_sweep.json"
        ).open("w", encoding="utf-8") as f:

            json.dump(
                sweep,
                f,
                indent=2,
                ensure_ascii=False,
            )

        with (
            save_dir / "selected_threshold.json"
        ).open("w", encoding="utf-8") as f:

            json.dump(
                threshold_metadata,
                f,
                indent=2,
                ensure_ascii=False,
            )

        print(
            f"[VAL] selected threshold = {threshold:.2f}"
        )

    else:

        threshold, threshold_metadata = load_threshold_file(
            args.threshold_file
        )

        # Validate model and checkpoint identity when metadata
        # exists. Older threshold JSON files remain supported.
        selected_model = threshold_metadata.get("model")

        if (
            selected_model is not None
            and selected_model != model_name
        ):
            raise RuntimeError(
                "Threshold/model mismatch:\n"
                f"threshold model: {selected_model}\n"
                f"current model: {model_name}"
            )

        selected_ckpt = threshold_metadata.get("checkpoint")

        if selected_ckpt is not None:

            current_ckpt = str(
                Path(args.checkpoint).resolve()
            )

            if str(Path(selected_ckpt).resolve()) != current_ckpt:
                raise RuntimeError(
                    "Threshold was selected using another "
                    "checkpoint. Use the matching Val threshold."
                )

        print(
            f"[TEST] loaded validation threshold = {threshold:.2f}"
        )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    (
        overall,
        mean_metrics,
        per_image,
    ) = aggregate_metrics(
        prob_list,
        gt_list,
        threshold,
    )

    total_pixels = int(
        sum(gt.size for gt in gt_list)
    )

    gt_change_pixels = int(
        sum(
            (gt >= 0.5).sum()
            for gt in gt_list
        )
    )

    pred_change_pixels = int(
        sum(
            (prob >= threshold).sum()
            for prob in prob_list
        )
    )

    timing = {
        "samples": len(dataset),
        "model_forward_seconds": float(
            total_forward_seconds
        ),
        "milliseconds_per_image": float(
            total_forward_seconds
            * 1000.0
            / max(len(dataset), 1)
        ),
        "fps": float(
            len(dataset)
            / max(total_forward_seconds, 1e-12)
        ),
        "timing_scope": "model_forward_only",
    }

    params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    # --------------------------------------------------------
    # Main JSON report
    # --------------------------------------------------------

    report = {
        "model": model_name,
        "inference_input_size": args.input_size,
        "evaluation_resolution": "original_label_resolution",
        "split": args.split,
        "data_root": str(
            Path(args.data_root).resolve()
        ),
        "checkpoint": str(
            Path(args.checkpoint).resolve()
        ),
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_seed": ckpt_args.get("seed"),
        "input_mode": input_mode,
        "threshold": threshold,
        "threshold_metadata": threshold_metadata,
        "samples": len(dataset),
        "parameters": int(params),
        "trainable_parameters": int(trainable_params),

        "overall_global_metrics": overall,
        "mean_per_image_metrics": mean_metrics,

        "pixel_statistics": {
            "total_pixels": total_pixels,
            "gt_change_pixels": gt_change_pixels,
            "gt_unchanged_pixels":
                total_pixels - gt_change_pixels,
            "pred_change_pixels": pred_change_pixels,
            "pred_unchanged_pixels":
                total_pixels - pred_change_pixels,
        },

        "timing": timing,
    }

    with (
        save_dir / "metrics_report.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Per-image metrics
    # --------------------------------------------------------

    with (
        save_dir / "per_image_metrics.json"
    ).open("w", encoding="utf-8") as f:

        json.dump(
            [
                {"name": name, **metric}
                for name, metric in zip(
                    names,
                    per_image,
                )
            ],
            f,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Pred masks and error maps
    # --------------------------------------------------------

    save_n = (
        len(dataset)
        if args.save_num < 0
        else min(
            args.save_num,
            len(dataset),
        )
    )

    for i in range(save_n):

        save_pred(
            prob_list[i],
            threshold,
            pred_dir / f"{names[i]}_pred.png",
        )

        save_error_map(
            prob_list[i],
            gt_list[i],
            threshold,
            err_dir / f"{names[i]}_error.png",
        )

    # --------------------------------------------------------
    # TXT report
    # --------------------------------------------------------

    lines = [
        "Unified Change Detection Evaluation Report",
        "=" * 72,
        f"model: {model_name}",
        f"split: {args.split}",
        f"data_root: {Path(args.data_root).resolve()}",
        f"checkpoint: {Path(args.checkpoint).resolve()}",
        f"checkpoint_epoch: {checkpoint_epoch}",
        f"seed: {ckpt_args.get('seed')}",
        f"samples: {len(dataset)}",
        f"input_mode: {input_mode}",
        f"threshold: {threshold:.4f}",
        f"parameters: {params}",
        f"trainable_parameters: {trainable_params}",
        "",
        "[Overall / global pixels]",
    ]

    for key in [
        "precision",
        "recall",
        "f1",
        "iou",
        "dice",
        "oa",
    ]:
        lines.append(
            f"{key}: {overall[key]:.10f}"
        )

    lines.extend([
        (
            f"TP={overall['tp']} "
            f"FP={overall['fp']} "
            f"FN={overall['fn']} "
            f"TN={overall['tn']}"
        ),
        "",
        "[Mean per-image]",
    ])

    for key, value in mean_metrics.items():
        lines.append(
            f"{key}: {value:.10f}"
        )

    lines.extend([
        "",
        "[Pixel statistics]",
        f"total_pixels: {total_pixels}",
        f"gt_change_pixels: {gt_change_pixels}",
        (
            "gt_unchanged_pixels: "
            f"{total_pixels - gt_change_pixels}"
        ),
        f"pred_change_pixels: {pred_change_pixels}",
        (
            "pred_unchanged_pixels: "
            f"{total_pixels - pred_change_pixels}"
        ),
        "",
        "[Timing]",
        (
            "model_forward_seconds: "
            f"{timing['model_forward_seconds']:.6f}"
        ),
        (
            "milliseconds_per_image: "
            f"{timing['milliseconds_per_image']:.6f}"
        ),
        f"fps: {timing['fps']:.6f}",
        "timing_scope: model_forward_only",
    ])

    (
        save_dir / "metrics_report.txt"
    ).write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Terminal results
    # --------------------------------------------------------

    print("=" * 72)
    print("Evaluation completed")
    print("=" * 72)

    print("Model:", model_name)
    print("Split:", args.split)
    print("Samples:", len(dataset))
    print("Threshold:", f"{threshold:.2f}")

    for key in [
        "precision",
        "recall",
        "f1",
        "iou",
        "oa",
    ]:
        print(
            f"{key:<12}: {overall[key]:.10f}"
        )

    print(
        "TP={tp} FP={fp} FN={fn} TN={tn}".format(
            tp=overall["tp"],
            fp=overall["fp"],
            fn=overall["fn"],
            tn=overall["tn"],
        )
    )

    print(
        f"FPS (model-only): {timing['fps']:.3f}"
    )

    print("=" * 72)
    print("Saved to:", save_dir)


if __name__ == "__main__":
    main()