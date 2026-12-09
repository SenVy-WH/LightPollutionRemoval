"""Pollution-Aware Updater for localized spatial conditioning in FLUX blocks."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

from diffusers.models.embeddings import apply_rotary_emb


class PollutionLayerAdapter(nn.Module):
    """Per-layer bottleneck adapter projecting condition tokens C into queries Q_l^c."""

    def __init__(self, feat_dim: int, hidden_dim: int, bottleneck: int) -> None:
        super().__init__()
        self.query = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, hidden_dim),
        )

    def forward(self, condition_tokens: torch.Tensor) -> torch.Tensor:
        norm, first, activation, last = self.query
        value = F.layer_norm(
            condition_tokens.float(),
            norm.normalized_shape,
            norm.weight.float(),
            norm.bias.float(),
            norm.eps,
        )
        value = F.linear(value, first.weight.float(), first.bias.float())
        return F.linear(activation(value), last.weight.float(), last.bias.float())


class PollutionProcessorBank(nn.Module):
    """Bank of layer-wise adapters and signed residual scales for local gated updates."""

    def __init__(
        self,
        *,
        num_layers: int = 57,
        feat_dim: int = 256,
        hidden_dim: int = 3072,
        bottleneck: int = 128,
    ) -> None:
        super().__init__()
        self.num_layers = int(num_layers)
        self.feat_dim = int(feat_dim)
        self.hidden_dim = int(hidden_dim)
        self.local_gain = nn.Parameter(torch.zeros(self.num_layers))
        self.adapters = nn.ModuleList(
            [
                PollutionLayerAdapter(self.feat_dim, self.hidden_dim, int(bottleneck))
                for _ in range(self.num_layers)
            ]
        )

    def prepare_condition_queries(
        self,
        condition_tokens: torch.Tensor,
        source_grid_shape: Optional[tuple[int, int]] = None,
    ) -> tuple[torch.Tensor, ...]:
        """Precompute layer-wise condition queries once per image before Euler sampling."""
        with torch.autocast(device_type=condition_tokens.device.type, enabled=False):
            return tuple(
                self._condition_query(condition_tokens, layer_id, source_grid_shape)
                for layer_id in range(self.num_layers)
            )

    def _condition_query(
        self,
        condition_tokens: torch.Tensor,
        layer_id: int,
        source_grid_shape: Optional[tuple[int, int]],
    ) -> torch.Tensor:
        query = self.adapters[int(layer_id)](condition_tokens.float())
        if source_grid_shape is not None:
            expected_tokens = source_grid_shape[0] * source_grid_shape[1]
            if query.shape[1] != expected_tokens:
                raise ValueError(
                    f"Condition tokens ({query.shape[1]}) must match source token grid ({expected_tokens})."
                )
        return query

    def locate(
        self,
        image_tokens: torch.Tensor,
        condition_tokens: torch.Tensor,
        *,
        layer_id: int,
        heads: int,
        head_dim: int,
        image_value: torch.Tensor,
        pollution_prior: torch.Tensor,
        source_grid_shape: tuple[int, int],
        condition_queries: Optional[tuple[torch.Tensor, ...]] = None,
    ) -> torch.Tensor:
        grid_h, grid_w = source_grid_shape
        if grid_h * grid_w != image_tokens.shape[1]:
            raise ValueError("source_grid_shape must match the input token count.")

        with torch.autocast(device_type=image_tokens.device.type, enabled=False):
            query = (
                self._condition_query(condition_tokens, layer_id, source_grid_shape)
                if condition_queries is None
                else condition_queries[int(layer_id)]
            ).to(device=image_tokens.device)

            key = image_tokens.float().view(
                image_tokens.shape[0], image_tokens.shape[1], heads, head_dim
            )
            value = image_value.float().view(
                image_value.shape[0], image_value.shape[1], heads, head_dim
            )
            prior = pollution_prior.float().clamp(0.0, 1.0)

            local_query = query.reshape_as(key)
            scores = (local_query * key).sum(dim=-1) / math.sqrt(head_dim)
            gate = scores.sigmoid() * prior[:, :, None]
            gain = self.local_gain[int(layer_id)].float().tanh()
            located = (value * gate[:, :, :, None] * gain).reshape(
                image_value.shape[0], image_value.shape[1], heads * head_dim
            )

        return located.to(image_value.dtype)

    @staticmethod
    def pollution_map_to_tokens(
        pollution_map: torch.Tensor, grid_shape: tuple[int, int]
    ) -> torch.Tensor:
        """Convert RGB pollution field P_hat to BT.709 luminance prior p on the token grid."""
        value = pollution_map.float().clamp(0.0, 1.0)
        if value.shape[1] == 3:
            weights = value.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
            value = (value * weights).sum(dim=1, keepdim=True)
        return F.adaptive_avg_pool2d(value, grid_shape).flatten(1)


class PollutionAttnProcessor:
    """Self-attention processor with position-wise gated residual injection on target tokens."""

    _attention_backend = None
    _parallel_config = None

    def __init__(
        self, bank: PollutionProcessorBank, *, layer_id: int, project_output: bool
    ) -> None:
        self.bank = bank
        self.layer_id = int(layer_id)
        self.project_output = bool(project_output)

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        condition_tokens: Optional[torch.Tensor] = None,
        condition_target_len: Optional[int] = None,
        pollution_prior: Optional[torch.Tensor] = None,
        source_grid_shape: Optional[tuple[int, int]] = None,
        condition_queries: Optional[tuple[torch.Tensor, ...]] = None,
    ) -> torch.Tensor:
        target_len = int(condition_target_len)
        if target_len < 1 or hidden_states.shape[1] != 2 * target_len:
            raise ValueError("Target and input token sequences must have equal length.")

        query = attn.to_q(hidden_states).to(dtype=attn.norm_q.weight.dtype)
        key = attn.to_k(hidden_states).to(dtype=attn.norm_k.weight.dtype)
        value = attn.to_v(hidden_states).to(dtype=query.dtype)

        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
        value = value.unflatten(-1, (attn.heads, -1))

        source_key = key[:, target_len:].flatten(2, 3)
        source_value = value[:, target_len:].flatten(2, 3)
        located = self.bank.locate(
            source_key,
            condition_tokens,
            layer_id=self.layer_id,
            heads=attn.heads,
            head_dim=attn.head_dim,
            image_value=source_value,
            pollution_prior=pollution_prior,
            source_grid_shape=source_grid_shape,
            condition_queries=condition_queries,
        )

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        out = F.scaled_dot_product_attention(
            query.permute(0, 2, 1, 3),
            key.permute(0, 2, 1, 3),
            value.permute(0, 2, 1, 3),
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        out = out.permute(0, 2, 1, 3).flatten(2, 3).to(query.dtype)
        out[:, :target_len].add_(located)

        if self.project_output:
            out = attn.to_out[0](out)
            out = attn.to_out[1](out)
        return out


def install_pollution_processors(transformer, bank: PollutionProcessorBank) -> None:
    """Attach Pollution-Aware Updater attention processors to all 57 FLUX image blocks."""
    dual_count = len(transformer.transformer_blocks)
    single_count = len(transformer.single_transformer_blocks)
    if bank.num_layers != dual_count + single_count:
        raise ValueError(
            f"Processor bank layers ({bank.num_layers}) != transformer layers ({dual_count + single_count})."
        )

    transformer.pollution_processor_bank = bank
    for layer_id, block in enumerate(transformer.transformer_blocks):
        block.attn.set_processor(
            PollutionAttnProcessor(bank, layer_id=layer_id, project_output=True)
        )
    for index, block in enumerate(transformer.single_transformer_blocks):
        block.attn.set_processor(
            PollutionAttnProcessor(
                bank, layer_id=dual_count + index, project_output=False
            )
        )
