"""Learnable score and feedforward gates used by GatedProv fusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ScoreGateOutput:
    gated_scores: Tensor
    candidate_scores: Tensor
    input_gate: Tensor
    memory_gate: Tensor
    output_gate: Tensor
    alpha: Tensor
    beta: Tensor


class ScoreRowNetwork(nn.Module):
    """Apply the same small MLP to every attention-score row."""

    def __init__(self, num_views: int, hidden_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(num_views, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_views),
        )

    def forward(self, scores: Tensor) -> Tensor:
        return self.network(scores)


class DynamicScoreGate(nn.Module):
    """Implement the pre-softmax I/M/O equations from GatedProv."""

    def __init__(
        self,
        num_views: int,
        num_heads: int,
        hidden_dim: int = 16,
        use_input_gate: bool = True,
        use_memory_gate: bool = True,
        use_output_gate: bool = True,
    ) -> None:
        super().__init__()
        if num_views <= 0 or num_heads <= 0 or hidden_dim <= 0:
            raise ValueError("gate dimensions must be positive")
        self.num_views = int(num_views)
        self.num_heads = int(num_heads)
        self.use_input_gate = bool(use_input_gate)
        self.use_memory_gate = bool(use_memory_gate)
        self.use_output_gate = bool(use_output_gate)
        self.phi_input = (
            ScoreRowNetwork(num_views, hidden_dim) if self.use_input_gate else None
        )
        self.phi_memory = (
            ScoreRowNetwork(num_views, hidden_dim) if self.use_memory_gate else None
        )
        self.phi_output = (
            ScoreRowNetwork(num_views, hidden_dim) if self.use_output_gate else None
        )
        self.phi_update = ScoreRowNetwork(num_views, hidden_dim)
        self.alpha_beta_logits = nn.Parameter(torch.zeros(num_heads, 2))

    def forward(self, scores: Tensor) -> ScoreGateOutput:
        expected = (self.num_heads, self.num_views, self.num_views)
        if scores.ndim != 4 or tuple(scores.shape[1:]) != expected:
            raise ValueError(
                "scores must have shape [N, %d, %d, %d]" % expected
            )
        ones = torch.ones_like(scores)
        zeros = torch.zeros_like(scores)
        input_gate = (
            torch.sigmoid(self.phi_input(scores))
            if self.phi_input is not None
            else zeros
        )
        memory_gate = (
            torch.sigmoid(self.phi_memory(scores))
            if self.phi_memory is not None
            else zeros
        )
        output_gate = (
            torch.sigmoid(self.phi_output(scores))
            if self.phi_output is not None
            else ones
        )
        update = self.phi_update(scores)
        mixture = torch.softmax(self.alpha_beta_logits, dim=-1)
        alpha = mixture[:, 0].view(1, self.num_heads, 1, 1)
        beta = mixture[:, 1].view(1, self.num_heads, 1, 1)
        candidate = alpha * torch.nn.functional.silu(update)
        candidate = candidate + beta * torch.tanh(update)
        gated_scores = output_gate * (
            input_gate * candidate + memory_gate * scores
        )
        return ScoreGateOutput(
            gated_scores=gated_scores,
            candidate_scores=candidate,
            input_gate=input_gate,
            memory_gate=memory_gate,
            output_gate=output_gate,
            alpha=alpha,
            beta=beta,
        )


@dataclass(frozen=True)
class AdaptiveFeedForwardOutput:
    output: Tensor
    input_gate: Optional[Tensor]
    memory_gate: Optional[Tensor]
    output_gate: Optional[Tensor]


class AdaptiveFeedForward(nn.Module):
    """Transformer FFN with optional element-wise I/M/O residual gating."""

    def __init__(
        self,
        dimension: int,
        hidden_multiplier: int = 4,
        dropout: float = 0.1,
        adaptive: bool = True,
    ) -> None:
        super().__init__()
        if dimension <= 0 or hidden_multiplier <= 0:
            raise ValueError("feedforward dimensions must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.dimension = int(dimension)
        self.adaptive = bool(adaptive)
        hidden_dim = dimension * hidden_multiplier
        self.feedforward = nn.Sequential(
            nn.Linear(dimension, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dimension),
            nn.Dropout(dropout),
        )
        self.gate_projection = (
            nn.Linear(2 * dimension, 3 * dimension) if adaptive else None
        )
        self.normalization = nn.LayerNorm(dimension)

    def forward(self, tokens: Tensor) -> AdaptiveFeedForwardOutput:
        if tokens.ndim != 3 or int(tokens.shape[-1]) != self.dimension:
            raise ValueError("tokens must have shape [N, V, D]")
        candidate = self.feedforward(tokens)
        if not self.adaptive:
            return AdaptiveFeedForwardOutput(
                output=self.normalization(tokens + candidate),
                input_gate=None,
                memory_gate=None,
                output_gate=None,
            )
        if self.gate_projection is None:
            raise RuntimeError("adaptive gate projection is unavailable")
        gates = torch.sigmoid(
            self.gate_projection(torch.cat((tokens, candidate), dim=-1))
        )
        input_gate, memory_gate, output_gate = gates.chunk(3, dim=-1)
        gated_candidate = output_gate * (
            input_gate * candidate + memory_gate * tokens
        )
        output = self.normalization(tokens + gated_candidate)
        return AdaptiveFeedForwardOutput(
            output=output,
            input_gate=input_gate,
            memory_gate=memory_gate,
            output_gate=output_gate,
        )
