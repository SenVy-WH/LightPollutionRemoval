"""Image-only FLUX transformer backbone for prompt-free light pollution removal."""

from typing import Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from diffusers.configuration_utils import FrozenDict, register_to_config
from diffusers.models.embeddings import apply_rotary_emb
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.transformers.transformer_flux import FluxTransformer2DModel
from diffusers.utils import scale_lora_layers, unscale_lora_layers


class ImageAttnProcessor:
    """Self-attention processor over image tokens without text branches."""

    def __init__(self, project_output: bool) -> None:
        self.project_output = bool(project_output)

    def __call__(self, attn, hidden_states, image_rotary_emb=None):
        query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        output = (
            F.scaled_dot_product_attention(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                dropout_p=0.0,
                is_causal=False,
            )
            .transpose(1, 2)
            .flatten(2, 3)
        )
        if self.project_output:
            output = attn.to_out[1](attn.to_out[0](output))
        return output


class ImageTimeEmbed(nn.Module):
    """Timestep and guidance embedder stripped of pooled text projections."""

    def __init__(self, embedding, guidance_embeds: bool) -> None:
        super().__init__()
        self.time_proj = embedding.time_proj
        self.timestep_embedder = embedding.timestep_embedder
        if guidance_embeds:
            self.guidance_embedder = embedding.guidance_embedder
        self.guidance_embeds = bool(guidance_embeds)

    def forward(self, timestep, guidance, dtype):
        output = self.timestep_embedder(self.time_proj(timestep).to(dtype=dtype))
        if self.guidance_embeds:
            if guidance is None:
                raise ValueError("This backbone requires a guidance value.")
            output = output + self.guidance_embedder(
                self.time_proj(guidance).to(dtype=dtype)
            )
        elif guidance is not None:
            raise ValueError("This backbone does not use guidance embeddings.")
        return output


class ImageBlock(nn.Module):
    """Dual-gate FLUX image block with cross-modal text projections removed."""

    def __init__(self, block) -> None:
        super().__init__()
        self.norm1 = block.norm1
        self.norm2 = block.norm2
        self.ff = block.ff
        self.attn = block.attn
        self.attn.added_kv_proj_dim = None
        for attr in (
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
            "norm_added_q",
            "norm_added_k",
            "to_add_out",
        ):
            delattr(self.attn, attr)
        self.attn.set_processor(ImageAttnProcessor(project_output=True))

    def forward(self, hidden_states, temb, image_rotary_emb, attention_kwargs):
        normalized, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.norm1(
            hidden_states, emb=temb
        )
        attention = self.attn.processor(
            self.attn,
            hidden_states=normalized,
            image_rotary_emb=image_rotary_emb,
            **attention_kwargs,
        )
        hidden_states = hidden_states + gate_msa[:, None] * attention
        normalized = (
            self.norm2(hidden_states) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        )
        return hidden_states + gate_mlp[:, None] * self.ff(normalized)


class ImageSingleBlock(nn.Module):
    """Single-stream FLUX image block."""

    def __init__(self, block) -> None:
        super().__init__()
        self.norm = block.norm
        self.proj_mlp = block.proj_mlp
        self.act_mlp = block.act_mlp
        self.proj_out = block.proj_out
        self.attn = block.attn
        self.attn.set_processor(ImageAttnProcessor(project_output=False))

    def forward(self, hidden_states, temb, image_rotary_emb, attention_kwargs):
        normalized, gate = self.norm(hidden_states, emb=temb)
        mlp = self.act_mlp(self.proj_mlp(normalized))
        attention = self.attn.processor(
            self.attn,
            hidden_states=normalized,
            image_rotary_emb=image_rotary_emb,
            **attention_kwargs,
        )
        output = hidden_states + gate[:, None] * self.proj_out(
            torch.cat([attention, mlp], dim=2)
        )
        if output.dtype == torch.float16:
            output = output.clip(-65504, 65504)
        return output


class FluxImageTransformer(FluxTransformer2DModel):
    """FLUX.1-Kontext transformer retaining only image-stream layers."""

    _no_split_modules = ["ImageBlock", "ImageSingleBlock"]
    _keys_to_ignore_on_load_unexpected = [
        r"context_embedder\..*",
        r"time_text_embed\.text_embedder\..*",
        r"transformer_blocks\.\d+\.(norm1_context|norm2_context|ff_context)\..*",
        r"transformer_blocks\.\d+\.attn\.(add_q_proj|add_k_proj|add_v_proj|norm_added_q|norm_added_k|to_add_out)\..*",
    ]

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        report = kwargs.pop("output_loading_info", False)
        model, info = super().from_pretrained(
            pretrained_model_name_or_path, output_loading_info=True, **kwargs
        )
        if any(info.values()):
            raise ValueError(f"Image backbone weights do not match: {info}")
        return (model, info) if report else model

    @register_to_config
    def __init__(
        self,
        patch_size: int = 1,
        in_channels: int = 64,
        out_channels: Optional[int] = None,
        num_layers: int = 19,
        num_single_layers: int = 38,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        guidance_embeds: bool = False,
        axes_dims_rope: Tuple[int, int, int] = (16, 56, 56),
    ) -> None:
        super().__init__(
            patch_size=patch_size,
            in_channels=in_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            num_single_layers=num_single_layers,
            attention_head_dim=attention_head_dim,
            num_attention_heads=num_attention_heads,
            joint_attention_dim=1,
            pooled_projection_dim=1,
            guidance_embeds=guidance_embeds,
            axes_dims_rope=axes_dims_rope,
        )
        del self.context_embedder
        self.time_text_embed = ImageTimeEmbed(self.time_text_embed, guidance_embeds)
        self.transformer_blocks = nn.ModuleList(
            [ImageBlock(block) for block in self.transformer_blocks]
        )
        self.single_transformer_blocks = nn.ModuleList(
            [ImageSingleBlock(block) for block in self.single_transformer_blocks]
        )
        self._internal_dict = FrozenDict(
            {
                key: value
                for key, value in self.config.items()
                if key not in ("joint_attention_dim", "pooled_projection_dim")
            }
        )

    def forward(
        self,
        hidden_states,
        timestep,
        img_ids,
        guidance=None,
        joint_attention_kwargs=None,
        condition_cache=None,
        return_dict: bool = True,
    ):
        if hidden_states.ndim != 3 or hidden_states.shape[-1] != self.config.in_channels:
            raise ValueError("Expected packed image tokens of shape [B, N, in_channels].")
        if img_ids.shape != (hidden_states.shape[1], 3):
            raise ValueError("Image position IDs must match the packed token sequence.")

        attention_kwargs = dict(joint_attention_kwargs or {})
        scale = attention_kwargs.pop("scale", 1.0)
        if condition_cache is not None:
            if not condition_cache:
                condition_cache["queries"] = (
                    self.pollution_processor_bank.prepare_condition_queries(
                        attention_kwargs["condition_tokens"],
                        attention_kwargs.get("source_grid_shape"),
                    )
                )
            attention_kwargs["condition_queries"] = condition_cache["queries"]

        scale_lora_layers(self, scale)
        try:
            hidden_states = self.x_embedder(hidden_states)
            timestep = timestep.to(hidden_states.dtype) * 1000
            if guidance is not None:
                guidance = guidance.to(hidden_states.dtype) * 1000
            temb = self.time_text_embed(timestep, guidance, hidden_states.dtype)
            rotary = self.pos_embed(img_ids)
            for block in (*self.transformer_blocks, *self.single_transformer_blocks):
                hidden_states = block(hidden_states, temb, rotary, attention_kwargs)
            output = self.proj_out(self.norm_out(hidden_states, temb))
        finally:
            unscale_lora_layers(self, scale)

        return Transformer2DModelOutput(sample=output) if return_dict else (output,)
