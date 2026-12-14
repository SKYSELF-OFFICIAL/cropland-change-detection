"""Check an external snapshot or run a single forward pass on a synthetic pair."""
import argparse
import json
from pathlib import Path

from .registry import VARIANTS, BASELINES, EXTERNAL, build_model, verify_external


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", nargs="?", choices=[*VARIANTS, *BASELINES, "HTICR-Net"])
    p.add_argument("--list", action="store_true")
    p.add_argument("--size", type=int, default=256, choices=[256, 512])
    p.add_argument("--device", default="cpu")
    p.add_argument("--official-root", type=Path)
    p.add_argument("--weights-dir", type=Path, default=Path("pretrained"))
    options = p.add_mutually_exclusive_group()
    options.add_argument("--check-source", action="store_true")
    options.add_argument("--pretrained", action="store_true")
    options.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    if args.list:
        for name, (module, cls) in {**VARIANTS, **BASELINES}.items():
            extra = f" (requires {EXTERNAL[name]})" if name in EXTERNAL else ""
            print(f"{name:20s} {module}.{cls}{extra}")
        print("HTICR-Net = V5")
        return
    if not args.name:
        p.error("Select a model or use --list")
    if args.check_source:
        print(json.dumps(verify_external(args.name, args.official_root), indent=2))
        return

    import torch
    torch.manual_seed(42)
    model = build_model(args.name, size=args.size, pretrained=args.pretrained,
                        weights_dir=args.weights_dir, official_root=args.official_root)
    init = "backbone pretrained" if args.pretrained else "random"
    if args.checkpoint:
        data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(data.get("model_state_dict", data), strict=True)
        init = str(args.checkpoint)
        del data
    model.to(args.device).eval()
    with torch.inference_mode():
        x = torch.rand(1, 6, args.size, args.size, device=args.device)
        y = model(x)
        if y.shape != (1, 1, args.size, args.size) or not torch.isfinite(y).all():
            raise RuntimeError("Expected finite, full-resolution, single-channel logits")
    print(json.dumps({"model": args.name, "initialization": init, "synthetic_input": list(x.shape),
                      "parameters": sum(p.numel() for p in model.parameters()),
                      "logits": list(y.shape), "dtype": str(y.dtype), "device": str(y.device)}))


if __name__ == "__main__":
    main()
