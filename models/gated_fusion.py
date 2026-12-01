"""Multi-view fusion variants used by GatedProv and its baselines."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor, nn

from .dynamic_gate import AdaptiveFeedForward, DynamicScoreGate, ScoreGateOutput


@dataclass(frozen=True)
class GatedFusionConfig:
    dimension: int = 256
    num_views: int = 3
    num_heads: int = 4
    dropout: float = 0.1
    fusion_type: str = "gatedprov"
    gate_hidden_dim: int = 16
    use_input_gate: bool = True
    use_memory_gate: bool = True
    use_output_gate: bool = True
    adaptive_feedforward: bool = True
    feedforward_multiplier: int = 4
    readout_type: str = "mean"
    reliability_score_strength: float = 0.75
    reliability_readout_strength: float = 0.75
    dynamic_average_anchor: bool = False

    def __post_init__(self) -> None:
        supported = {
            "average",
            "standard_mha",
            "mha_adaptive_ffn",
            "post_softmax_scalar_gate",
            "static_stgan",
            "gatedprov",
            "dynamic_gatedprov",
        }
        if self.fusion_type not in supported:
            raise ValueError("unsupported fusion type: %s" % self.fusion_type)
        if self.readout_type not in {"mean", "learned_attention"}:
            raise ValueError("unsupported fusion readout type")
        if self.dimension <= 0 or self.num_views <= 0 or self.num_heads <= 0:
            raise ValueError("fusion dimensions must be positive")
        if self.dimension % self.num_heads != 0:
            raise ValueError("dimension must be divisible by num_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.reliability_score_strength < 0.0:
            raise ValueError("reliability_score_strength cannot be negative")
        if self.reliability_readout_strength < 0.0:
            raise ValueError("reliability_readout_strength cannot be negative")
        if self.fusion_type == "static_stgan" and self.num_views != 3:
            raise ValueError("static_stgan expects attribute, structure, and causal views")


@dataclass(frozen=True)
class FusionOutput:
    fused: Tensor
    tokens: Tensor
    attention: Optional[Tensor]
    input_gate: Optional[Tensor]
    memory_gate: Optional[Tensor]
    output_gate: Optional[Tensor]
    ffn_input_gate: Optional[Tensor]
    ffn_memory_gate: Optional[Tensor]
    ffn_output_gate: Optional[Tensor]
    post_softmax_gate: Optional[Tensor]
    readout_weights: Optional[Tensor]
    view_reliability: Optional[Tensor] = None
    reliability_score_bias: Optional[Tensor] = None
    attention_contribution: Optional[Tensor] = None
    view_contribution: Optional[Tensor] = None
    dynamic_anchor_gate: Optional[Tensor] = None


class GatedFusion(nn.Module):
    """Unified interface for GatedProv fusion and controlled baselines."""

    def __init__(self, config: GatedFusionConfig) -> None:
        super().__init__()
        self.config = config
        self.head_dim = config.dimension // config.num_heads
        uses_attention = config.fusion_type != "average"
        self.query = (
            nn.Linear(config.dimension, config.dimension, bias=False)
            if uses_attention
            else None
        )
        self.key = (
            nn.Linear(config.dimension, config.dimension, bias=False)
            if uses_attention
            else None
        )
        self.value = (
            nn.Linear(config.dimension, config.dimension, bias=False)
            if uses_attention
            else None
        )
        self.output_projection = (
            nn.Linear(config.dimension, config.dimension)
            if uses_attention
            else None
        )
        self.attention_normalization = (
            nn.LayerNorm(config.dimension) if uses_attention else None
        )
        self.attention_dropout = nn.Dropout(config.dropout)
        self.score_gate = (
            DynamicScoreGate(
                num_views=config.num_views,
                num_heads=config.num_heads,
                hidden_dim=config.gate_hidden_dim,
                use_input_gate=config.use_input_gate,
                use_memory_gate=config.use_memory_gate,
                use_output_gate=config.use_output_gate,
            )
            if config.fusion_type in {"gatedprov", "dynamic_gatedprov"}
            else None
        )
        self.reliability_scale_logit = (
            nn.Parameter(torch.tensor(-3.0))
            if config.fusion_type == "dynamic_gatedprov" else None
        )
        self.adaptive_feedforward = (
            AdaptiveFeedForward(
                dimension=config.dimension,
                hidden_multiplier=config.feedforward_multiplier,
                dropout=config.dropout,
                # ``standard_mha`` is the conventional Transformer control.
                # Keep the adaptive FFN in an explicitly named intervention so
                # that score-gating and FFN-gating effects are not conflated.
                adaptive=(
                    config.adaptive_feedforward
                    and config.fusion_type != "standard_mha"
                ),
            )
            if uses_attention and config.fusion_type != "static_stgan"
            else None
        )
        self.standard_feedforward = (
            AdaptiveFeedForward(
                dimension=config.dimension,
                hidden_multiplier=config.feedforward_multiplier,
                dropout=config.dropout,
                adaptive=False,
            )
            if config.fusion_type == "static_stgan"
            else None
        )
        self.post_gate_logits = (
            nn.Parameter(torch.zeros(config.num_heads, config.num_views))
            if config.fusion_type == "post_softmax_scalar_gate"
            else None
        )
        self.stgan_spatial_projection = (
            nn.Sequential(
                nn.Linear(2 * config.dimension, config.dimension),
                nn.GELU(),
                nn.LayerNorm(config.dimension),
            )
            if config.fusion_type == "static_stgan"
            else None
        )
        self.readout_score = (
            nn.Linear(config.dimension, 1, bias=False)
            if config.readout_type == "learned_attention"
            and config.fusion_type not in {"average", "static_stgan"}
            else None
        )
        self.readout_view_bias = (
            nn.Parameter(torch.zeros(config.num_views))
            if self.readout_score is not None
            else None
        )
        self.dynamic_average_gate = (
            nn.Sequential(
                nn.Linear(2 * config.dimension + config.num_views, config.dimension),
                nn.GELU(),
                nn.Linear(config.dimension, 1),
                nn.Sigmoid(),
            )
            if config.fusion_type == "dynamic_gatedprov"
            and config.dynamic_average_anchor else None
        )
        if self.dynamic_average_gate is not None:
            nn.init.zeros_(self.dynamic_average_gate[-2].weight)
            nn.init.constant_(self.dynamic_average_gate[-2].bias, -2.2)

    def _project_attention(self, tokens: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        if (
            self.query is None
            or self.key is None
            or self.value is None
        ):
            raise RuntimeError("attention projections are unavailable for average fusion")
        node_count, view_count, _ = tokens.shape
        query = self.query(tokens).view(
            node_count, view_count, self.config.num_heads, self.head_dim
        ).transpose(1, 2)
        key = self.key(tokens).view(
            node_count, view_count, self.config.num_heads, self.head_dim
        ).transpose(1, 2)
        value = self.value(tokens).view(
            node_count, view_count, self.config.num_heads, self.head_dim
        ).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)
        return query, key, value, scores

    @staticmethod
    def _masked_softmax(scores: Tensor, view_mask: Tensor) -> Tensor:
        key_mask = view_mask[:, None, None, :]
        minimum = torch.finfo(scores.dtype).min
        masked_scores = scores.masked_fill(~key_mask, minimum)
        attention = torch.softmax(masked_scores, dim=-1)
        attention = attention * key_mask.to(dtype=attention.dtype)
        attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(attention.dtype).eps
        )
        attention = attention * view_mask[:, None, :, None].to(
            dtype=attention.dtype
        )
        return attention

    def _attention_tokens(
        self,
        tokens: Tensor,
        view_mask: Tensor,
        mode: str,
        view_reliability: Optional[Tensor] = None,
    ) -> Tuple[
        Tensor, Tensor, Optional[ScoreGateOutput], Optional[Tensor], Optional[Tensor]
    ]:
        _, _, value, raw_scores = self._project_attention(tokens)
        gate_output: Optional[ScoreGateOutput] = None
        post_gate: Optional[Tensor] = None
        reliability_bias: Optional[Tensor] = None
        if mode in {"gatedprov", "dynamic_gatedprov"}:
            if self.score_gate is None:
                raise RuntimeError("dynamic score gate is unavailable")
            pair_mask = (
                view_mask[:, None, :, None]
                & view_mask[:, None, None, :]
            )
            gate_scores = raw_scores * pair_mask.to(dtype=raw_scores.dtype)
            gate_output = self.score_gate(gate_scores)
            scores = gate_output.gated_scores
            if mode == "dynamic_gatedprov":
                if view_reliability is None:
                    raise ValueError("dynamic_gatedprov requires view_reliability")
                if self.reliability_scale_logit is None:
                    raise RuntimeError("reliability scale is unavailable")
                strength = self.config.reliability_score_strength * torch.sigmoid(
                    self.reliability_scale_logit
                )
                reliability_bias = strength * torch.log(
                    view_reliability.clamp_min(1.0e-6)
                )
                scores = scores + reliability_bias[:, None, None, :]
            attention = self._masked_softmax(scores, view_mask)
        else:
            attention = self._masked_softmax(raw_scores, view_mask)
            if mode == "post_softmax_scalar_gate":
                if int(tokens.shape[1]) != self.config.num_views:
                    raise ValueError("post-softmax gate view count mismatch")
                if self.post_gate_logits is None:
                    raise RuntimeError("post-softmax gate is unavailable")
                post_gate = torch.sigmoid(self.post_gate_logits)
                attention = attention * post_gate[None, :, None, :]
                attention = attention * view_mask[:, None, None, :].to(
                    dtype=attention.dtype
                )
                attention = attention / attention.sum(
                    dim=-1, keepdim=True
                ).clamp_min(torch.finfo(attention.dtype).eps)

        attended = torch.matmul(self.attention_dropout(attention), value)
        node_count, _, view_count, _ = attended.shape
        attended = attended.transpose(1, 2).reshape(
            node_count, view_count, self.config.dimension
        )
        if self.output_projection is None or self.attention_normalization is None:
            raise RuntimeError("attention output modules are unavailable")
        attended = self.output_projection(attended)
        refined = self.attention_normalization(tokens + attended)
        refined = refined * view_mask.unsqueeze(-1).to(dtype=refined.dtype)
        return refined, attention, gate_output, post_gate, reliability_bias

    @staticmethod
    def _pool(tokens: Tensor, view_mask: Tensor) -> Tensor:
        float_mask = view_mask.unsqueeze(-1).to(dtype=tokens.dtype)
        return (tokens * float_mask).sum(dim=1) / float_mask.sum(dim=1).clamp_min(1.0)

    def _readout(
        self,
        tokens: Tensor,
        view_mask: Tensor,
        view_reliability: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        if self.readout_score is None or self.readout_view_bias is None:
            return self._pool(tokens, view_mask), None
        scores = self.readout_score(tokens).squeeze(-1)
        scores = scores + self.readout_view_bias.view(1, -1)
        if view_reliability is not None:
            if self.reliability_scale_logit is None:
                raise RuntimeError("reliability scale is unavailable")
            strength = self.config.reliability_readout_strength * torch.sigmoid(
                self.reliability_scale_logit
            )
            scores = scores + strength * torch.log(
                view_reliability.clamp_min(1.0e-6)
            )
        minimum = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~view_mask, minimum)
        weights = torch.softmax(scores, dim=-1)
        weights = weights * view_mask.to(dtype=weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(weights.dtype).eps
        )
        return (tokens * weights.unsqueeze(-1)).sum(dim=1), weights

    def _validate_inputs(
        self,
        tokens: Tensor,
        view_mask: Optional[Tensor],
        view_reliability: Optional[Tensor],
    ) -> Tuple[Tensor, Optional[Tensor]]:
        if tokens.ndim != 3:
            raise ValueError("tokens must have shape [N, V, D]")
        if tuple(tokens.shape[1:]) != (self.config.num_views, self.config.dimension):
            raise ValueError("token shape does not match fusion config")
        if view_mask is None:
            view_mask = torch.ones(
                tokens.shape[:2], dtype=torch.bool, device=tokens.device
            )
        if view_mask.shape != tokens.shape[:2] or view_mask.dtype != torch.bool:
            raise TypeError("view_mask must be boolean with shape [N, V]")
        if view_mask.numel() and torch.any(~view_mask.any(dim=1)).item():
            raise ValueError("each node must retain at least one view")
        if view_reliability is not None:
            if view_reliability.shape != tokens.shape[:2]:
                raise ValueError("view_reliability must have shape [N, V]")
            if not torch.is_floating_point(view_reliability):
                raise TypeError("view_reliability must be floating point")
            if not torch.isfinite(view_reliability).all().item():
                raise ValueError("view_reliability must be finite")
            view_reliability = view_reliability.clamp(min=1.0e-6, max=1.0)
            view_reliability = view_reliability * view_mask.to(
                dtype=view_reliability.dtype
            )
        return view_mask, view_reliability

    def forward(
        self,
        tokens: Tensor,
        view_mask: Optional[Tensor] = None,
        view_reliability: Optional[Tensor] = None,
    ) -> FusionOutput:
        view_mask, view_reliability = self._validate_inputs(
            tokens, view_mask, view_reliability
        )
        fusion_type = self.config.fusion_type
        if fusion_type == "average":
            masked_tokens = tokens * view_mask.unsqueeze(-1).to(dtype=tokens.dtype)
            return FusionOutput(
                fused=self._pool(masked_tokens, view_mask),
                tokens=masked_tokens,
                attention=None,
                input_gate=None,
                memory_gate=None,
                output_gate=None,
                ffn_input_gate=None,
                ffn_memory_gate=None,
                ffn_output_gate=None,
                post_softmax_gate=None,
                readout_weights=None,
                view_reliability=view_reliability,
                view_contribution=(
                    view_mask.to(dtype=tokens.dtype)
                    / view_mask.sum(dim=1, keepdim=True).clamp_min(1)
                ),
            )

        if fusion_type == "static_stgan":
            if not torch.all(view_mask).item():
                raise ValueError("static_stgan requires all three views")
            if self.stgan_spatial_projection is None or self.standard_feedforward is None:
                raise RuntimeError("static STGAN modules are unavailable")
            spatial = self.stgan_spatial_projection(
                torch.cat((tokens[:, 0], tokens[:, 1]), dim=-1)
            )
            stgan_tokens = torch.stack((spatial, tokens[:, 2]), dim=1)
            stgan_mask = torch.ones(
                stgan_tokens.shape[:2], dtype=torch.bool, device=tokens.device
            )
            refined, attention, _, _, _ = self._attention_tokens(
                stgan_tokens, stgan_mask, mode="standard_mha"
            )
            feedforward = self.standard_feedforward(refined)
            return FusionOutput(
                fused=self._pool(feedforward.output, stgan_mask),
                tokens=feedforward.output,
                attention=attention,
                input_gate=None,
                memory_gate=None,
                output_gate=None,
                ffn_input_gate=feedforward.input_gate,
                ffn_memory_gate=feedforward.memory_gate,
                ffn_output_gate=feedforward.output_gate,
                post_softmax_gate=None,
                readout_weights=None,
            )

        refined, attention, gate_output, post_gate, reliability_bias = self._attention_tokens(
            tokens, view_mask, mode=fusion_type, view_reliability=view_reliability
        )
        if self.adaptive_feedforward is None:
            raise RuntimeError("fusion feedforward module is unavailable")
        feedforward = self.adaptive_feedforward(refined)
        final_tokens = feedforward.output * view_mask.unsqueeze(-1).to(
            dtype=feedforward.output.dtype
        )
        fused, readout_weights = self._readout(
            final_tokens,
            view_mask,
            view_reliability if fusion_type == "dynamic_gatedprov" else None,
        )
        dynamic_anchor_gate = None
        if self.dynamic_average_gate is not None:
            if view_reliability is None:
                raise RuntimeError("dynamic average anchor requires view reliability")
            average_fused = self._pool(tokens, view_mask)
            dynamic_anchor_gate = self.dynamic_average_gate(
                torch.cat((average_fused, fused, view_reliability), dim=-1)
            )
            fused = average_fused + dynamic_anchor_gate * (fused - average_fused)
        attention_contribution = attention.mean(dim=(1, 2))
        attention_contribution = attention_contribution * view_mask.to(
            dtype=attention_contribution.dtype
        )
        attention_contribution = attention_contribution / attention_contribution.sum(
            dim=1, keepdim=True
        ).clamp_min(torch.finfo(attention_contribution.dtype).eps)
        if readout_weights is None:
            readout_contribution = view_mask.to(dtype=final_tokens.dtype)
            readout_contribution = readout_contribution / readout_contribution.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
        else:
            readout_contribution = readout_weights
        effective_reliability = (
            torch.ones_like(readout_contribution)
            if view_reliability is None or fusion_type != "dynamic_gatedprov"
            else view_reliability
        )
        contribution = (
            attention_contribution * readout_contribution * effective_reliability
        )
        contribution = contribution * view_mask.to(dtype=contribution.dtype)
        contribution = contribution / contribution.sum(
            dim=1, keepdim=True
        ).clamp_min(torch.finfo(contribution.dtype).eps)
        return FusionOutput(
            fused=fused,
            tokens=final_tokens,
            attention=attention,
            input_gate=None if gate_output is None else gate_output.input_gate,
            memory_gate=None if gate_output is None else gate_output.memory_gate,
            output_gate=None if gate_output is None else gate_output.output_gate,
            ffn_input_gate=feedforward.input_gate,
            ffn_memory_gate=feedforward.memory_gate,
            ffn_output_gate=feedforward.output_gate,
            post_softmax_gate=post_gate,
            readout_weights=readout_weights,
            view_reliability=view_reliability,
            reliability_score_bias=reliability_bias,
            attention_contribution=attention_contribution,
            view_contribution=contribution,
            dynamic_anchor_gate=dynamic_anchor_gate,
        )
