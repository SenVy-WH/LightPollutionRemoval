#!/usr/bin/env python3
"""Optional utility to merge our LoRA weights into a local FLUX.1-Kontext-dev copy."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from lpr import DEFAULT_BASE_MODEL, DEFAULT_WEIGHTS_REPO, merge_lora_into_backbone

DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge Light Pollution Removal LoRA weights into a local "
            "FLUX.1-Kontext-dev backbone and export an image-only pipeline."
        )
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=DEFAULT_BASE_MODEL,
        help="Hugging Face repo ID or local path to FLUX.1-Kontext-dev.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=DEFAULT_WEIGHTS_REPO,
        help="Hugging Face repo ID or local directory containing pytorch_lora_weights.safetensors.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where the locally fused image-only backbone will be saved.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=tuple(DTYPE_MAP.keys()),
        default="fp16",
        help="Precision of the saved fused backbone (default: fp16).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = merge_lora_into_backbone(
        base_model=args.base_model,
        weights=args.weights,
        output_dir=args.output_dir,
        dtype=DTYPE_MAP[args.dtype],
    )
    print(f"Saved fused image-only backbone to: {out}")
    print(
        "Run inference with:\n"
        f"  python infer.py --input <image> --output <out.png> "
        f"--fused-backbone {out} --weights {args.weights} --quantize-4bit"
    )


if __name__ == "__main__":
    main()
