"""Compact per-view prototype memory for representation distillation.

Only embeddings and small metadata tensors are stored. Raw audit records,
attributes, edge lists, and temporal messages are intentionally absent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn.functional as functional
from torch import Tensor, nn


VIEW_NAMES = ("attribute", "structure", "causal")
ALLOWED_UPDATE_SOURCES = ("phase0_train", "adaptation")


@dataclass(frozen=True)
class PrototypeMemoryConfig:
    embedding_dim: int
    capacity_per_view: int = 128
    num_classes: int = 2
    class_balanced: bool = True
    contrastive_margin: float = 0.0
    similarity_aggregation: str = "nearest"
    similarity_topk: int = 3
    epsilon: float = 1.0e-8

    def __post_init__(self) -> None:
        if self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        if self.capacity_per_view <= 0:
            raise ValueError("capacity_per_view must be positive")
        if self.num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if self.class_balanced and self.capacity_per_view < self.num_classes:
            raise ValueError(
                "class-balanced capacity must provide at least one slot per class"
            )
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        if not 0.0 <= self.contrastive_margin <= 2.0:
            raise ValueError("contrastive_margin must be in [0, 2]")
        if self.similarity_aggregation not in {
            "nearest", "centroid", "topk_mean"
        }:
            raise ValueError("unsupported prototype similarity aggregation")
        if self.similarity_topk <= 0:
            raise ValueError("similarity_topk must be positive")

    def class_quota(self, class_id: int) -> int:
        if not 0 <= class_id < self.num_classes:
            raise ValueError("class_id is outside configured classes")
        if not self.class_balanced:
            return self.capacity_per_view
        base = self.capacity_per_view // self.num_classes
        remainder = self.capacity_per_view % self.num_classes
        return base + (1 if class_id < remainder else 0)


@dataclass(frozen=True)
class PrototypeUpdateStats:
    accepted_samples: int
    prototypes_per_view: Mapping[str, int]


@dataclass(frozen=True)
class PrototypeDistillationOutput:
    total: Tensor
    per_view: Mapping[str, Tensor]
    matched_per_view: Mapping[str, int]


@dataclass(frozen=True)
class PrototypeRehearsalBatch:
    view_embeddings: Tensor
    labels: Tensor
    view_mask: Tensor


class PrototypeBank(nn.Module):
    """Fixed-capacity normalized centroids for one provenance view."""

    def __init__(self, config: PrototypeMemoryConfig) -> None:
        super().__init__()
        self.config = config
        capacity = config.capacity_per_view
        self.register_buffer(
            "embeddings", torch.zeros(capacity, config.embedding_dim)
        )
        self.register_buffer(
            "labels", torch.full((capacity,), -1, dtype=torch.long)
        )
        self.register_buffer(
            "counts", torch.zeros(capacity, dtype=torch.long)
        )
        self.register_buffer(
            "phase_created", torch.full((capacity,), -1, dtype=torch.long)
        )
        self.register_buffer(
            "valid", torch.zeros(capacity, dtype=torch.bool)
        )

    @property
    def size(self) -> int:
        return int(self.valid.sum().item())

    def class_indices(self, class_id: int) -> Tensor:
        return ((self.labels == class_id) & self.valid).nonzero().flatten()

    def representatives(
        self, class_id: Optional[int] = None
    ) -> Tuple[Tensor, Tensor, Tensor]:
        selected = self.valid
        if class_id is not None:
            selected = selected & (self.labels == class_id)
        return (
            self.embeddings[selected].detach().clone(),
            self.labels[selected].detach().clone(),
            self.counts[selected].detach().clone(),
        )

    def _free_slot(self) -> int:
        free = (~self.valid).nonzero().flatten()
        if not free.numel():
            raise RuntimeError("prototype bank has no free slot")
        return int(free[0].item())

    @torch.no_grad()
    def update_class(
        self,
        embeddings: Tensor,
        class_id: int,
        phase_id: int,
    ) -> None:
        if embeddings.ndim != 2 or int(embeddings.shape[1]) != self.config.embedding_dim:
            raise ValueError("embeddings must have shape [N, D]")
        if not embeddings.numel():
            return
        quota = self.config.class_quota(class_id)
        normalized = functional.normalize(
            embeddings.detach().to(
                device=self.embeddings.device, dtype=self.embeddings.dtype
            ),
            dim=-1,
            eps=self.config.epsilon,
        )
        remaining = torch.ones(
            int(normalized.shape[0]), dtype=torch.bool, device=normalized.device
        )

        while (
            int(self.class_indices(class_id).numel()) < quota
            and remaining.any().item()
            and self.size < self.config.capacity_per_view
        ):
            class_indices = self.class_indices(class_id)
            candidates = normalized[remaining]
            candidate_positions = remaining.nonzero().flatten()
            if not class_indices.numel():
                mean = functional.normalize(
                    candidates.mean(dim=0, keepdim=True),
                    dim=-1,
                    eps=self.config.epsilon,
                )
                selected_local = int(
                    torch.matmul(candidates, mean.squeeze(0)).argmax().item()
                )
            else:
                similarity = torch.matmul(
                    candidates, self.embeddings[class_indices].transpose(0, 1)
                )
                nearest_similarity = similarity.max(dim=1).values
                selected_local = int(nearest_similarity.argmin().item())
            selected_position = int(candidate_positions[selected_local].item())
            slot = self._free_slot()
            self.embeddings[slot].copy_(normalized[selected_position])
            self.labels[slot] = class_id
            self.counts[slot] = 1
            self.phase_created[slot] = int(phase_id)
            self.valid[slot] = True
            remaining[selected_position] = False

        if not remaining.any().item():
            return
        class_indices = self.class_indices(class_id)
        if not class_indices.numel():
            # An unbalanced bank may already be full before a new class first
            # appears. Existing classes remain valid; no arbitrary eviction is
            # performed because that would make update order a hidden policy.
            return
        candidates = normalized[remaining]
        similarity = torch.matmul(
            candidates, self.embeddings[class_indices].transpose(0, 1)
        )
        assignment = similarity.argmax(dim=1)
        for local_index, prototype_index in enumerate(class_indices.tolist()):
            assigned = candidates[assignment == local_index]
            if not assigned.numel():
                continue
            old_count = int(self.counts[prototype_index].item())
            combined = (
                self.embeddings[prototype_index] * float(old_count)
                + assigned.sum(dim=0)
            )
            combined = functional.normalize(
                combined.unsqueeze(0), dim=-1, eps=self.config.epsilon
            ).squeeze(0)
            self.embeddings[prototype_index].copy_(combined)
            self.counts[prototype_index] += int(assigned.shape[0])

    def tensor_bytes(self) -> int:
        tensors = (
            self.embeddings,
            self.labels,
            self.counts,
            self.phase_created,
            self.valid,
        )
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


class PrototypeMemory(nn.Module):
    """Three independent prototype banks with class-aware distillation."""

    def __init__(self, config: PrototypeMemoryConfig) -> None:
        super().__init__()
        self.config = config
        self.banks = nn.ModuleDict(
            {name: PrototypeBank(config) for name in VIEW_NAMES}
        )

    @staticmethod
    def _validate_batch(
        view_embeddings: Tensor,
        labels: Tensor,
        label_mask: Tensor,
        view_mask: Optional[Tensor],
        embedding_dim: int,
    ) -> Tensor:
        if view_embeddings.ndim != 3 or tuple(view_embeddings.shape[1:]) != (
            len(VIEW_NAMES),
            embedding_dim,
        ):
            raise ValueError("view_embeddings must have shape [N, 3, D]")
        if labels.ndim != 1 or labels.dtype != torch.long:
            raise TypeError("labels must be torch.long with shape [N]")
        if label_mask.shape != labels.shape or label_mask.dtype != torch.bool:
            raise TypeError("label_mask must be boolean with shape [N]")
        if int(view_embeddings.shape[0]) != int(labels.shape[0]):
            raise ValueError("embedding and label batch sizes differ")
        if view_mask is None:
            view_mask = torch.ones(
                view_embeddings.shape[:2],
                dtype=torch.bool,
                device=view_embeddings.device,
            )
        if view_mask.shape != view_embeddings.shape[:2] or view_mask.dtype != torch.bool:
            raise TypeError("view_mask must be boolean with shape [N, 3]")
        return view_mask

    @torch.no_grad()
    def update(
        self,
        view_embeddings: Tensor,
        labels: Tensor,
        label_mask: Tensor,
        phase_id: int,
        source: str,
        view_mask: Optional[Tensor] = None,
    ) -> PrototypeUpdateStats:
        if source not in ALLOWED_UPDATE_SOURCES:
            raise ValueError(
                "prototype update source must be phase0_train or adaptation"
            )
        if phase_id < 0:
            raise ValueError("phase_id cannot be negative")
        view_mask = self._validate_batch(
            view_embeddings,
            labels,
            label_mask,
            view_mask,
            self.config.embedding_dim,
        )
        selected_labels = labels[label_mask]
        if selected_labels.numel():
            if torch.any(selected_labels < 0).item() or torch.any(
                selected_labels >= self.config.num_classes
            ).item():
                raise ValueError("label outside configured prototype classes")

        for view_index, view_name in enumerate(VIEW_NAMES):
            eligible = label_mask & view_mask[:, view_index]
            for class_id in range(self.config.num_classes):
                class_mask = eligible & (labels == class_id)
                self.banks[view_name].update_class(
                    view_embeddings[class_mask, view_index],
                    class_id=class_id,
                    phase_id=phase_id,
                )
        return PrototypeUpdateStats(
            accepted_samples=int(
                (label_mask & view_mask.any(dim=1)).sum().item()
            ),
            prototypes_per_view={
                name: self.banks[name].size for name in VIEW_NAMES
            },
        )

    def distillation_loss(
        self,
        view_embeddings: Tensor,
        labels: Tensor,
        label_mask: Tensor,
        view_mask: Optional[Tensor] = None,
    ) -> PrototypeDistillationOutput:
        view_mask = self._validate_batch(
            view_embeddings,
            labels,
            label_mask,
            view_mask,
            self.config.embedding_dim,
        )
        selected_labels = labels[label_mask]
        if selected_labels.numel() and (
            torch.any(selected_labels < 0).item()
            or torch.any(selected_labels >= self.config.num_classes).item()
        ):
            raise ValueError("label outside configured prototype classes")
        zero = view_embeddings.sum() * 0.0
        losses: Dict[str, Tensor] = {}
        matched: Dict[str, int] = {}
        for view_index, view_name in enumerate(VIEW_NAMES):
            bank = self.banks[view_name]
            view_losses = []
            match_count = 0
            for class_id in range(self.config.num_classes):
                prototype_indices = bank.class_indices(class_id)
                sample_mask = (
                    label_mask
                    & view_mask[:, view_index]
                    & (labels == class_id)
                )
                if not prototype_indices.numel() or not sample_mask.any().item():
                    continue
                current = functional.normalize(
                    view_embeddings[sample_mask, view_index],
                    dim=-1,
                    eps=self.config.epsilon,
                )
                prototypes = bank.embeddings[prototype_indices].detach().to(
                    device=current.device, dtype=current.dtype
                )
                nearest_similarity = torch.matmul(
                    current, prototypes.transpose(0, 1)
                ).max(dim=1).values.clamp(-1.0, 1.0)
                sample_loss = 1.0 - nearest_similarity
                if self.config.contrastive_margin > 0.0:
                    negative_indices = (
                        bank.valid & (bank.labels != class_id)
                    ).nonzero().flatten()
                    if negative_indices.numel():
                        negative_prototypes = bank.embeddings[
                            negative_indices
                        ].detach().to(device=current.device, dtype=current.dtype)
                        negative_similarity = torch.matmul(
                            current, negative_prototypes.transpose(0, 1)
                        ).max(dim=1).values.clamp(-1.0, 1.0)
                        sample_loss = sample_loss + functional.relu(
                            self.config.contrastive_margin
                            + negative_similarity
                            - nearest_similarity
                        )
                view_losses.append(sample_loss)
                match_count += int(current.shape[0])
            losses[view_name] = (
                torch.cat(view_losses).mean() if view_losses else zero
            )
            matched[view_name] = match_count
        matched_losses = [
            losses[name] for name in VIEW_NAMES if matched[name] > 0
        ]
        total = torch.stack(matched_losses).mean() if matched_losses else zero
        return PrototypeDistillationOutput(
            total=total,
            per_view=losses,
            matched_per_view=matched,
        )

    def class_margin(
        self,
        view_embeddings: Tensor,
        view_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Return mean per-view max-similarity margin: malicious minus benign."""

        per_view = self.class_margin_by_view(view_embeddings, view_mask)
        if view_mask is None:
            enabled = torch.ones_like(per_view)
        else:
            enabled = view_mask.to(device=per_view.device, dtype=per_view.dtype)
        return (per_view * enabled).sum(dim=1) / enabled.sum(dim=1).clamp_min(1.0)

    def class_margin_by_view(
        self,
        view_embeddings: Tensor,
        view_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Return independent ``[N, 3]`` malicious-minus-benign margins.

        Keeping the views separate lets the continual adapter suppress a view
        whose prototype geometry has drifted without discarding reliable
        evidence from the other two views. Missing/disabled views contribute
        exactly zero and are never imputed from another view.
        """

        node_count = int(view_embeddings.shape[0])
        labels = torch.zeros(node_count, dtype=torch.long, device=view_embeddings.device)
        label_mask = torch.zeros(node_count, dtype=torch.bool, device=view_embeddings.device)
        view_mask = self._validate_batch(
            view_embeddings,
            labels,
            label_mask,
            view_mask,
            self.config.embedding_dim,
        )
        margins = view_embeddings.new_zeros(node_count, len(VIEW_NAMES))
        for view_index, view_name in enumerate(VIEW_NAMES):
            bank = self.banks[view_name]
            benign_indices = bank.class_indices(0)
            malicious_indices = bank.class_indices(1)
            if not benign_indices.numel() or not malicious_indices.numel():
                continue
            current = functional.normalize(
                view_embeddings[:, view_index],
                dim=-1,
                eps=self.config.epsilon,
            )
            benign = bank.embeddings[benign_indices].detach().to(
                device=current.device, dtype=current.dtype
            )
            malicious = bank.embeddings[malicious_indices].detach().to(
                device=current.device, dtype=current.dtype
            )
            if self.config.similarity_aggregation == "centroid":
                benign_reference = functional.normalize(
                    benign.mean(dim=0, keepdim=True),
                    dim=-1,
                    eps=self.config.epsilon,
                ).squeeze(0)
                malicious_reference = functional.normalize(
                    malicious.mean(dim=0, keepdim=True),
                    dim=-1,
                    eps=self.config.epsilon,
                ).squeeze(0)
                benign_similarity = torch.matmul(current, benign_reference)
                malicious_similarity = torch.matmul(
                    current, malicious_reference
                )
            else:
                benign_all = torch.matmul(
                    current, benign.transpose(0, 1)
                )
                malicious_all = torch.matmul(
                    current, malicious.transpose(0, 1)
                )
                if self.config.similarity_aggregation == "topk_mean":
                    benign_similarity = benign_all.topk(
                        min(self.config.similarity_topk, benign_all.shape[1]),
                        dim=1,
                    ).values.mean(dim=1)
                    malicious_similarity = malicious_all.topk(
                        min(
                            self.config.similarity_topk,
                            malicious_all.shape[1],
                        ),
                        dim=1,
                    ).values.mean(dim=1)
                else:
                    benign_similarity = benign_all.max(dim=1).values
                    malicious_similarity = malicious_all.max(dim=1).values
            enabled = view_mask[:, view_index].to(dtype=current.dtype)
            margins[:, view_index] = enabled * (
                malicious_similarity - benign_similarity
            )
        return margins

    def rehearsal_batch(
        self, device: torch.device, dtype: torch.dtype
    ) -> Optional[PrototypeRehearsalBatch]:
        """Expose only stored embeddings as single-view rehearsal tokens."""

        token_batches = []
        label_batches = []
        mask_batches = []
        for view_index, view_name in enumerate(VIEW_NAMES):
            embeddings, labels, _ = self.banks[view_name].representatives()
            if not embeddings.numel():
                continue
            embeddings = embeddings.to(device=device, dtype=dtype)
            count = int(embeddings.shape[0])
            tokens = torch.zeros(
                count,
                len(VIEW_NAMES),
                self.config.embedding_dim,
                device=device,
                dtype=dtype,
            )
            tokens[:, view_index] = embeddings
            view_mask = torch.zeros(
                count, len(VIEW_NAMES), dtype=torch.bool, device=device
            )
            view_mask[:, view_index] = True
            token_batches.append(tokens)
            label_batches.append(labels.to(device=device))
            mask_batches.append(view_mask)
        if not token_batches:
            return None
        return PrototypeRehearsalBatch(
            view_embeddings=torch.cat(token_batches, dim=0),
            labels=torch.cat(label_batches, dim=0),
            view_mask=torch.cat(mask_batches, dim=0),
        )

    def tensor_bytes(self) -> int:
        return sum(self.banks[name].tensor_bytes() for name in VIEW_NAMES)
