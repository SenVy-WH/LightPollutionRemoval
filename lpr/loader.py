"""Loading utilities for LPR inference and optional local LoRA merging."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch
from diffusers import AutoencoderKL, BitsAndBytesConfig, FlowMatchEulerDiscreteScheduler
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from .field_predictor import PollutionNet
from .pipeline import LPRPipeline
from .transformer import FluxImageTransformer
from .updater import PollutionProcessorBank, install_pollution_processors

DEFAULT_BASE_MODEL = "black-forest-labs/FLUX.1-Kontext-dev"
DEFAULT_WEIGHTS_REPO = "SenVy-WH/LightPollutionRemoval"


def resolve_weights_dir(weights: str | Path) -> Path:
    """Resolve a local directory or download weights from Hugging Face Hub."""
    local = Path(weights)
    if local.is_dir():
        return local
    downloaded = snapshot_download(
        repo_id=str(weights),
        allow_patterns=[
            "pytorch_lora_weights.safetensors",
            "pollution_net.safetensors",
            "pollution_processor.safetensors",
            "pollution_net.pt",
            "pollution_processor.pt",
            "config.json",
        ],
    )
    return Path(downloaded)


def _load_state_dict(weights_dir: Path, stem: str) -> dict[str, torch.Tensor]:
    st_path = weights_dir / f"{stem}.safetensors"
    if st_path.is_file():
        return load_file(str(st_path))
    pt_path = weights_dir / f"{stem}.pt"
    if pt_path.is_file():
        return torch.load(pt_path, map_location="cpu", weights_only=True)
    raise FileNotFoundError(
        f"Expected {stem}.safetensors (or {stem}.pt) inside {weights_dir}."
    )


def _build_image_pipeline(
    source: str | Path,
    *,
    dtype: torch.dtype,
    quantize_4bit: bool = False,
) -> LPRPipeline:
    """Load only scheduler, VAE, and image-stream transformer (skipping text encoders)."""
    quant_kwargs = {}
    if quantize_4bit:
        quant_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
        )

    source_str = str(source)
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        source_str,
        subfolder="scheduler",
    )
    vae = AutoencoderKL.from_pretrained(
        source_str,
        subfolder="vae",
        torch_dtype=dtype,
    )
    transformer = FluxImageTransformer.from_pretrained(
        source_str,
        subfolder="transformer",
        torch_dtype=dtype,
        **quant_kwargs,
    )
    return LPRPipeline(scheduler=scheduler, vae=vae, transformer=transformer)


def load_lpr_pipeline(
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    weights: str = DEFAULT_WEIGHTS_REPO,
    fused_backbone: Optional[str] = None,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    quantize_4bit: bool = False,
) -> LPRPipeline:
    """Load the Light Pollution Removal inference pipeline.

    Loads the image-only FLUX.1-Kontext-dev backbone (skipping text encoders)
    and attaches the LoRA, field predictor, and updater weights. When
    ``fused_backbone`` is provided (from ``merge_lora.py``), loads the merged
    image-only backbone directly.
    """
    weights_dir = resolve_weights_dir(weights)

    if fused_backbone is not None:
        pipeline = _build_image_pipeline(
            Path(fused_backbone),
            dtype=dtype,
            quantize_4bit=quantize_4bit,
        )
    else:
        pipeline = _build_image_pipeline(
            base_model,
            dtype=dtype,
            quantize_4bit=quantize_4bit,
        )
        lora_path = weights_dir / "pytorch_lora_weights.safetensors"
        if not lora_path.is_file():
            raise FileNotFoundError(f"Missing LoRA weights: {lora_path}")
        pipeline.load_lora_weights(
            str(weights_dir),
            weight_name="pytorch_lora_weights.safetensors",
        )

    num_layers = len(pipeline.transformer.transformer_blocks) + len(
        pipeline.transformer.single_transformer_blocks
    )
    field_predictor = PollutionNet(in_channels=3, feat_dim=256)
    field_predictor.load_state_dict(_load_state_dict(weights_dir, "pollution_net"))

    updater_bank = PollutionProcessorBank(
        num_layers=num_layers,
        feat_dim=256,
        hidden_dim=int(pipeline.transformer.inner_dim),
        bottleneck=128,
    )
    updater_bank.load_state_dict(_load_state_dict(weights_dir, "pollution_processor"))

    if quantize_4bit:
        pipeline.vae.to(device=device, dtype=dtype)
        updater_bank.to(device=device, dtype=dtype)
    else:
        pipeline.to(device=device)
        updater_bank.to(device=device, dtype=dtype)

    install_pollution_processors(pipeline.transformer, updater_bank)
    pipeline.set_pollution_net(field_predictor.to(device=device, dtype=dtype))
    pipeline.transformer.eval()
    pipeline.vae.eval()
    pipeline.pollution_net.eval()
    return pipeline


def merge_lora_into_backbone(
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    weights: str = DEFAULT_WEIGHTS_REPO,
    output_dir: str | Path,
    dtype: torch.dtype = torch.float16,
) -> Path:
    """Merge LoRA weights into a local image-only FLUX.1-Kontext-dev backbone.

    Produces a fused image-only pipeline directory (without text encoders) that
    can be passed to ``infer.py --fused-backbone``.
    """
    weights_dir = resolve_weights_dir(weights)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    pipeline = _build_image_pipeline(base_model, dtype=dtype, quantize_4bit=False)
    pipeline.load_lora_weights(
        str(weights_dir),
        weight_name="pytorch_lora_weights.safetensors",
    )
    pipeline.fuse_lora()
    pipeline.unload_lora_weights()
    pipeline.save_pretrained(str(out))
    return out
