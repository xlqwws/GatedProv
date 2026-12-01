"""Native-first provenance baseline models for the shared drift protocol.

Complete repositories are imported directly.  MAGIC is re-expressed with
PyG because the installed DGL requires PyTorch >= 2 while the fixed GPU
environment provides PyTorch 1.13.  ProvFusion and THREATRACE are completed
from their released components because their repositories explicitly omit a
complete runnable detector.
"""

from __future__ import annotations

import copy
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Batch, Data, TemporalData
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATConv, SAGEConv

from data import PhaseData


REPO_ROOTS = {
    "ProvX": Path(r"D:\model code\ProvX-USENIX-artifact"),
    "ProvFusion": Path(r"D:\model code\ProvFusion-main"),
    "ORTHRUS": Path(r"D:\model code\orthrus-main"),
    "THREATRACE": Path(r"D:\model code\threaTrace-master"),
    "MAGIC": Path(r"D:\model code\MAGIC-main"),
    "KAIROS": Path(r"D:\model code\kairos-main\kairos-main"),
    "Flash-IDS": Path(r"D:\model code\Flash-IDS-main\Flash-IDS-main"),
}


@dataclass(frozen=True)
class ImplementationAudit:
    method: str
    implementation: str
    imported_components: str
    repository: str
    reason: str


IMPLEMENTATION_AUDIT: Tuple[ImplementationAudit, ...] = (
    ImplementationAudit(
        "ProvX", "native", "provx_usenix.detector.Detector",
        str(REPO_ROOTS["ProvX"]), "complete detector model is present",
    ),
    ImplementationAudit(
        "ProvFusion", "core-idea reproduction",
        "released GraphMAE concepts plus attribute/structural/causal voting",
        str(REPO_ROOTS["ProvFusion"]),
        "README states that the full training and evaluation pipeline is not released",
    ),
    ImplementationAudit(
        "ORTHRUS", "native", "src.encoders.GraphTransformer + src.decoders.EdgeTypeDecoder",
        str(REPO_ROOTS["ORTHRUS"]), "complete encoder and decoder code is present",
    ),
    ImplementationAudit(
        "THREATRACE", "API-compatible reproduction", "two-layer GraphSAGE classifier",
        str(REPO_ROOTS["THREATRACE"]),
        "repository states the complete detector is pending and uses an obsolete PyG API",
    ),
    ImplementationAudit(
        "MAGIC", "environment-compatible reproduction",
        "GAT masked-attribute and structural reconstruction",
        str(REPO_ROOTS["MAGIC"]),
        "native DGL cannot import with the fixed PyTorch 1.13 environment",
    ),
    ImplementationAudit(
        "KAIROS", "native",
        "StreamSpot/src/train_design_paper8_2 TGN components",
        str(REPO_ROOTS["KAIROS"]), "complete temporal model code is present",
    ),
    ImplementationAudit(
        "Flash-IDS", "native", "flash_dp8_gnn.FlashDP8GNN",
        str(REPO_ROOTS["Flash-IDS"]), "complete GNN model is present",
    ),
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _prepend(path: Path) -> None:
    value = str(path)
    if value not in sys.path:
        sys.path.insert(0, value)


def _hash_tokens(tokens: Tensor, mask: Tensor, width: int = 16) -> Tensor:
    tokens = tokens.detach().to(device="cpu", dtype=torch.long)
    mask = mask.detach().to(device="cpu", dtype=torch.bool)
    output = torch.zeros((tokens.size(0), width), dtype=torch.float32)
    if not tokens.numel():
        return output
    rows = torch.arange(tokens.size(0)).unsqueeze(1).expand_as(tokens)[mask]
    values = tokens[mask]
    columns = torch.remainder(values, width)
    signs = torch.where(torch.remainder(values // width, 2) == 0, 1.0, -1.0)
    output.index_put_((rows, columns), signs, accumulate=True)
    return F.normalize(output, p=2, dim=1, eps=1.0e-12)


class SharedFeatureBuilder:
    """Turn one immutable PhaseData object into inputs for native models."""

    def __init__(self, phases: Sequence[PhaseData], hash_width: int = 16):
        self.hash_width = int(hash_width)
        self.num_node_types = 1 + max(
            int(phase.node_type.max().item()) if phase.node_type.numel() else 0
            for phase in phases
        )
        self.num_edge_types = 1 + max(
            int(phase.edge_type.max().item()) if phase.edge_type.numel() else 0
            for phase in phases
        )
        self.num_endpoint_types = 1 + max(
            max(
                int(phase.src_type.max().item()) if phase.src_type.numel() else 0,
                int(phase.dst_type.max().item()) if phase.dst_type.numel() else 0,
            )
            for phase in phases
        )
        self.max_global_nodes = 1 + max(
            int(phase.global_node_ids.max().item())
            if phase.global_node_ids.numel()
            else 0
            for phase in phases
        )
        self.event_dim = (
            2 * self.hash_width
            + 2 * self.num_endpoint_types
            + self.num_edge_types
            + 2
        )
        self.entity_dim = self.num_node_types + self.hash_width + 2

    def event_features(self, phase: PhaseData) -> Tensor:
        src_hash = _hash_tokens(phase.src_attr_tokens, phase.src_attr_mask, self.hash_width)
        dst_hash = _hash_tokens(phase.dst_attr_tokens, phase.dst_attr_mask, self.hash_width)
        src_type = F.one_hot(
            phase.src_type.detach().cpu().long(), self.num_endpoint_types
        ).float()
        dst_type = F.one_hot(
            phase.dst_type.detach().cpu().long(), self.num_endpoint_types
        ).float()
        edge_type = F.one_hot(
            phase.edge_type.detach().cpu().long(), self.num_edge_types
        ).float()
        timestamp = phase.timestamp.detach().cpu().float()
        if timestamp.numel() > 1:
            time_position = (timestamp - timestamp.min()) / (
                timestamp.max() - timestamp.min()
            ).clamp_min(1.0)
            time_gap = torch.cat((torch.zeros(1), timestamp[1:] - timestamp[:-1]))
            time_gap = torch.log1p(time_gap.clamp_min(0.0))
            time_gap = time_gap / time_gap.max().clamp_min(1.0)
        else:
            time_position = torch.zeros_like(timestamp)
            time_gap = torch.zeros_like(timestamp)
        return torch.cat(
            (
                src_hash,
                dst_hash,
                src_type,
                dst_type,
                edge_type,
                time_position.unsqueeze(1),
                time_gap.unsqueeze(1),
            ),
            dim=1,
        )

    def entity_features(self, phase: PhaseData) -> Tensor:
        node_type = F.one_hot(
            phase.node_type.detach().cpu().long(), self.num_node_types
        ).float()
        src_hash = _hash_tokens(phase.src_attr_tokens, phase.src_attr_mask, self.hash_width)
        dst_hash = _hash_tokens(phase.dst_attr_tokens, phase.dst_attr_mask, self.hash_width)
        aggregate = torch.zeros((phase.num_nodes, self.hash_width), dtype=torch.float32)
        degree = torch.zeros((phase.num_nodes, 2), dtype=torch.float32)
        aggregate.index_add_(0, phase.src.detach().cpu(), src_hash)
        aggregate.index_add_(0, phase.dst.detach().cpu(), dst_hash)
        degree[:, 0].index_add_(
            0, phase.src.detach().cpu(), torch.ones(phase.num_events)
        )
        degree[:, 1].index_add_(
            0, phase.dst.detach().cpu(), torch.ones(phase.num_events)
        )
        denom = degree.sum(dim=1, keepdim=True).clamp_min(1.0)
        aggregate = F.normalize(aggregate / denom, p=2, dim=1, eps=1.0e-12)
        degree = torch.log1p(degree)
        degree = degree / degree.max(dim=0, keepdim=True).values.clamp_min(1.0)
        return torch.cat((node_type, aggregate, degree), dim=1)

    def event_graph(self, phase: PhaseData) -> Tuple[Tensor, Tensor]:
        features = self.event_features(phase)
        adjacency: List[Tuple[int, int]] = []
        last_by_node: Dict[int, int] = {}
        src = phase.src.detach().cpu().tolist()
        dst = phase.dst.detach().cpu().tolist()
        for index, endpoints in enumerate(zip(src, dst)):
            if index:
                adjacency.extend(((index - 1, index), (index, index - 1)))
            for node in set(endpoints):
                previous = last_by_node.get(int(node))
                if previous is not None and previous != index - 1:
                    adjacency.extend(((previous, index), (index, previous)))
                last_by_node[int(node)] = index
        if not adjacency:
            adjacency = [(0, 0)]
        edge_index = torch.tensor(adjacency, dtype=torch.long).t().contiguous()
        return features, edge_index

    def entity_graph(self, phase: PhaseData) -> Tuple[Tensor, Tensor, Tensor]:
        x = self.entity_features(phase)
        forward = phase.edge_index.detach().cpu().long()
        edge_index = torch.cat((forward, forward.flip(0)), dim=1)
        edge_onehot = F.one_hot(
            phase.edge_type.detach().cpu().long(), self.num_edge_types
        ).float()
        edge_attr = torch.cat((edge_onehot, edge_onehot), dim=0)
        return x, edge_index, edge_attr

    def provx_samples(self, phase: PhaseData) -> List[Data]:
        entities = self.entity_features(phase)
        edge_onehot = F.one_hot(
            phase.edge_type.detach().cpu().long(), self.num_edge_types
        ).float()
        samples: List[Data] = []
        for index in range(phase.num_events):
            src = int(phase.src[index].item())
            dst = int(phase.dst[index].item())
            relation = edge_onehot[index]
            src_x = torch.cat((entities[src], relation, torch.tensor([1.0, 0.0])))
            dst_x = torch.cat((entities[dst], relation, torch.tensor([0.0, 1.0])))
            samples.append(
                Data(
                    x=torch.stack((src_x, dst_x)),
                    edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
                    y=phase.event_label[index].detach().cpu().long().reshape(1),
                )
            )
        return samples

    def temporal_data(self, phase: PhaseData, benign_only: bool = False) -> TemporalData:
        mask = torch.ones(phase.num_events, dtype=torch.bool)
        if benign_only:
            mask = phase.event_label.detach().cpu() == 0
        return TemporalData(
            src=phase.global_node_ids[phase.src].detach().cpu().long()[mask],
            dst=phase.global_node_ids[phase.dst].detach().cpu().long()[mask],
            t=phase.timestamp.detach().cpu().long()[mask],
            msg=self.event_features(phase)[mask],
            y=phase.event_label.detach().cpu().long()[mask],
        )


def event_to_node_scores(phase: PhaseData, event_scores: Tensor) -> Tensor:
    scores = event_scores.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    if scores.numel() != phase.num_events:
        raise ValueError("one score is required per event")
    output = torch.full((phase.num_nodes,), float("-inf"), dtype=torch.float32)
    for index in range(phase.num_events):
        value = scores[index]
        src = int(phase.src[index].item())
        dst = int(phase.dst[index].item())
        output[src] = torch.maximum(output[src], value)
        output[dst] = torch.maximum(output[dst], value)
    finite = torch.isfinite(output)
    floor = scores.min() if scores.numel() else torch.tensor(0.0)
    output[~finite] = floor
    return output


class BaselineModel:
    method: str

    def __init__(self, features: SharedFeatureBuilder, device: torch.device, seed: int):
        self.features = features
        self.device = device
        self.seed = int(seed)
        self.model: Optional[nn.Module] = None
        self.peak_gpu_mb = 0.0

    def _reset_peak(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def _capture_peak(self) -> None:
        if self.device.type == "cuda":
            self.peak_gpu_mb = max(
                self.peak_gpu_mb,
                float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 ** 2),
            )

    @property
    def parameter_counts(self) -> Tuple[int, int]:
        if self.model is None:
            return 0, 0
        parameters = list(self.model.parameters())
        return (
            sum(item.numel() for item in parameters if item.requires_grad),
            sum(item.numel() for item in parameters),
        )

    def fit(self, phase: PhaseData) -> None:
        raise NotImplementedError

    def score_events(self, phase: PhaseData) -> Tensor:
        raise NotImplementedError

    def score_nodes(self, phase: PhaseData) -> Tensor:
        return event_to_node_scores(phase, self.score_events(phase))


class ProvXModel(BaselineModel):
    method = "ProvX"

    def fit(self, phase: PhaseData) -> None:
        _prepend(REPO_ROOTS["ProvX"])
        from provx_usenix.detector import Detector, DetectorConfig

        set_seed(self.seed)
        input_dim = self.features.entity_dim + self.features.num_edge_types + 2
        self.model = Detector(
            DetectorConfig(
                gnn_model="GCNConv", gnn_hidden_size=32,
                gnn_feature_dim_size=64, num_gnn_layers=2,
                graph_pooling="mean", dropout_rate=0.1, num_classes=2,
            ),
            input_feature_dim=input_dim,
        ).to(self.device)
        loader = DataLoader(self.features.provx_samples(phase), batch_size=32, shuffle=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=5.0e-3)
        self._reset_peak()
        for _ in range(20):
            self.model.train()
            for batch in loader:
                batch = batch.to(self.device)
                optimizer.zero_grad()
                logits = self.model(batch.x, batch.edge_index, batch.batch)
                loss = F.cross_entropy(logits, batch.y.view(-1))
                loss.backward()
                optimizer.step()
        self._capture_peak()

    @torch.no_grad()
    def score_events(self, phase: PhaseData) -> Tensor:
        assert self.model is not None
        self.model.eval()
        loader = DataLoader(self.features.provx_samples(phase), batch_size=64, shuffle=False)
        scores = []
        for batch in loader:
            batch = batch.to(self.device)
            logits = self.model(batch.x, batch.edge_index, batch.batch)
            scores.append(F.softmax(logits, dim=1)[:, 1].cpu())
        self._capture_peak()
        return torch.cat(scores)


class _EventSAGE(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, normalize: bool):
        super().__init__()
        self.conv1 = SAGEConv(in_dim, hidden_dim, normalize=normalize)
        self.conv2 = SAGEConv(hidden_dim, 2, normalize=normalize)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.5, training=self.training)
        return self.conv2(x, edge_index)


class _SupervisedEventGraphModel(BaselineModel):
    hidden_dim = 32
    normalize = False
    epochs = 30

    def _build_model(self) -> nn.Module:
        return _EventSAGE(self.features.event_dim, self.hidden_dim, self.normalize)

    def fit(self, phase: PhaseData) -> None:
        set_seed(self.seed)
        self.model = self._build_model().to(self.device)
        x, edge_index = self.features.event_graph(phase)
        x, edge_index = x.to(self.device), edge_index.to(self.device)
        y = phase.event_label.to(self.device).long()
        counts = torch.bincount(y, minlength=2).float()
        weights = counts.sum() / counts.clamp_min(1.0)
        weights = weights / weights.mean()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=1.0e-2, weight_decay=5.0e-4)
        self._reset_peak()
        for _ in range(self.epochs):
            self.model.train()
            optimizer.zero_grad()
            loss = F.cross_entropy(self.model(x, edge_index), y, weight=weights)
            loss.backward()
            optimizer.step()
        self._capture_peak()

    @torch.no_grad()
    def score_events(self, phase: PhaseData) -> Tensor:
        assert self.model is not None
        self.model.eval()
        x, edge_index = self.features.event_graph(phase)
        logits = self.model(x.to(self.device), edge_index.to(self.device))
        self._capture_peak()
        return F.softmax(logits, dim=1)[:, 1].cpu()


class ThreatraceModel(_SupervisedEventGraphModel):
    method = "THREATRACE"
    hidden_dim = 32
    normalize = False


class FlashModel(_SupervisedEventGraphModel):
    method = "Flash-IDS"
    hidden_dim = 64
    normalize = True

    def _build_model(self) -> nn.Module:
        _prepend(REPO_ROOTS["Flash-IDS"])
        from flash_dp8_gnn import FlashDP8GNN

        return FlashDP8GNN(
            in_dim=self.features.event_dim,
            hidden_dim=self.hidden_dim,
            out_dim=2,
            dropout=0.5,
        )


class _PerEdgeCrossEntropy:
    def __call__(self, logits: Tensor, target: Tensor, inference: bool = False) -> Tensor:
        return F.cross_entropy(logits, target, reduction="none" if inference else "mean")


class OrthrusModel(BaselineModel):
    method = "ORTHRUS"

    def fit(self, phase: PhaseData) -> None:
        _prepend(REPO_ROOTS["ORTHRUS"] / "src")
        from encoders import GraphTransformer
        from decoders import EdgeTypeDecoder

        set_seed(self.seed)
        encoder = GraphTransformer(
            in_dim=self.features.entity_dim,
            hid_dim=16,
            out_dim=32,
            edge_dim=self.features.num_edge_types,
            dropout=0.1,
            activation=F.relu,
            num_heads=2,
        )
        decoder = EdgeTypeDecoder(
            in_dim=32,
            num_edge_types=self.features.num_edge_types,
            loss_fn=_PerEdgeCrossEntropy(),
            dropout=0.1,
            num_layers=2,
            activation=nn.ReLU(),
        )
        self.model = nn.ModuleDict({"encoder": encoder, "decoder": decoder}).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=2.0e-3)
        x, edge_index, edge_attr = self.features.entity_graph(phase)
        x = x.to(self.device)
        edge_index = edge_index.to(self.device)
        edge_attr = edge_attr.to(self.device)
        original_count = phase.num_events
        relation = phase.edge_type.to(self.device).long()
        benign = phase.event_label.to(self.device) == 0
        self._reset_peak()
        for _ in range(25):
            self.model.train()
            optimizer.zero_grad()
            h = encoder(x, edge_index, edge_attr)
            onehot = F.one_hot(relation, self.features.num_edge_types).float()
            logits = decoder.lin_seq(
                torch.cat((decoder.lin_src(h[phase.src.to(self.device)]), decoder.lin_dst(h[phase.dst.to(self.device)])), dim=1)
            )
            loss = F.cross_entropy(logits[benign], relation[benign])
            loss.backward()
            optimizer.step()
        if original_count == 0:
            raise RuntimeError("ORTHRUS requires at least one training edge")
        self._capture_peak()

    @torch.no_grad()
    def score_events(self, phase: PhaseData) -> Tensor:
        assert isinstance(self.model, nn.ModuleDict)
        encoder = self.model["encoder"]
        decoder = self.model["decoder"]
        self.model.eval()
        x, edge_index, edge_attr = self.features.entity_graph(phase)
        x, edge_index, edge_attr = x.to(self.device), edge_index.to(self.device), edge_attr.to(self.device)
        h = encoder(x, edge_index, edge_attr)
        src, dst = phase.src.to(self.device), phase.dst.to(self.device)
        logits = decoder.lin_seq(torch.cat((decoder.lin_src(h[src]), decoder.lin_dst(h[dst])), dim=1))
        score = F.cross_entropy(logits, phase.edge_type.to(self.device).long(), reduction="none")
        self._capture_peak()
        return score.cpu()


class _MagicPyG(nn.Module):
    """PyG transcription of MAGIC's released masked graph autoencoder."""

    def __init__(self, in_dim: int, hidden_dim: int = 32):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, in_dim))
        self.gat1 = GATConv(in_dim, hidden_dim // 4, heads=4, concat=True, dropout=0.1)
        self.gat2 = GATConv(hidden_dim, hidden_dim // 4, heads=4, concat=True, dropout=0.1)
        self.attr_decoder = nn.Linear(hidden_dim, in_dim)
        self.edge_decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.LeakyReLU(0.2), nn.Linear(hidden_dim, 1)
        )

    def embed(self, x: Tensor, edge_index: Tensor) -> Tensor:
        x = F.elu(self.gat1(x, edge_index))
        return self.gat2(x, edge_index)

    def loss(self, x: Tensor, edge_index: Tensor, benign: Tensor) -> Tensor:
        candidates = torch.where(benign)[0]
        if not candidates.numel():
            candidates = torch.arange(x.size(0), device=x.device)
        count = max(1, int(math.ceil(0.5 * candidates.numel())))
        masked = candidates[torch.randperm(candidates.numel(), device=x.device)[:count]]
        corrupted = x.clone()
        # PyTorch 1.13 CUDA advanced indexing does not broadcast this value.
        corrupted[masked] = self.mask_token.expand(masked.numel(), -1)
        z = self.embed(corrupted, edge_index)
        reconstruction = 1.0 - F.cosine_similarity(self.attr_decoder(z[masked]), x[masked], dim=1)
        pos_count = min(edge_index.size(1), max(1, x.size(0)))
        pos = edge_index[:, torch.randperm(edge_index.size(1), device=x.device)[:pos_count]]
        neg = torch.stack(
            (
                torch.randint(0, x.size(0), (pos_count,), device=x.device),
                torch.randint(0, x.size(0), (pos_count,), device=x.device),
            )
        )
        pos_logits = self.edge_decoder(torch.cat((z[pos[0]], z[pos[1]]), dim=1)).view(-1)
        neg_logits = self.edge_decoder(torch.cat((z[neg[0]], z[neg[1]]), dim=1)).view(-1)
        structural = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
        structural += F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
        return reconstruction.mean() + structural


def _nearest_distance(
    query: Tensor,
    reference: Tensor,
    k: int = 3,
    chunk_size: int = 2048,
) -> Tensor:
    """Bound memory while preserving exact k-NN distances.

    A single ``cdist`` between the larger traffic splits and the reference
    bank can exceed a 6 GB GPU.  Chunking only changes execution order, not
    the score definition.
    """

    outputs = []
    for start in range(0, int(query.size(0)), int(chunk_size)):
        distances = torch.cdist(query[start : start + chunk_size], reference)
        outputs.append(
            distances.topk(
                min(k, reference.size(0)), largest=False, dim=1
            ).values.mean(dim=1)
        )
    return torch.cat(outputs)


class MagicModel(BaselineModel):
    method = "MAGIC"

    def fit(self, phase: PhaseData) -> None:
        set_seed(self.seed)
        self.model = _MagicPyG(self.features.event_dim).to(self.device)
        x, edge_index = self.features.event_graph(phase)
        x, edge_index = x.to(self.device), edge_index.to(self.device)
        benign = (phase.event_label == 0).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=2.0e-3)
        self._reset_peak()
        for _ in range(30):
            self.model.train()
            optimizer.zero_grad()
            loss = self.model.loss(x, edge_index, benign)
            loss.backward()
            optimizer.step()
        self.model.eval()
        with torch.no_grad():
            reference = self.model.embed(x, edge_index)[benign].detach()
            # Deterministic, evenly spaced reservoir keeps inference bounded.
            if reference.size(0) > 4096:
                indices = torch.linspace(
                    0, reference.size(0) - 1, 4096, device=reference.device
                ).long()
                reference = reference.index_select(0, indices)
            self.reference = reference
        self._capture_peak()

    @torch.no_grad()
    def score_events(self, phase: PhaseData) -> Tensor:
        assert isinstance(self.model, _MagicPyG)
        self.model.eval()
        x, edge_index = self.features.event_graph(phase)
        z = self.model.embed(x.to(self.device), edge_index.to(self.device))
        score = _nearest_distance(z, self.reference)
        self._capture_peak()
        return score.cpu()

    def raw_view_scores(self, phase: PhaseData) -> Tensor:
        return self.score_events(phase)


class _AttributeAutoencoder(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dimension, 32), nn.ReLU(), nn.Linear(32, 16))
        self.decoder = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, dimension))

    def forward(self, x: Tensor) -> Tensor:
        return self.decoder(self.encoder(x))


class _CausalGRU(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        self.gru = nn.GRU(dimension, 32, batch_first=True)
        self.decoder = nn.Linear(32, dimension)

    def forward(self, x: Tensor) -> Tensor:
        hidden, _ = self.gru(x.unsqueeze(0))
        return self.decoder(hidden.squeeze(0))


class ProvFusionModel(BaselineModel):
    method = "ProvFusion"

    def fit(self, phase: PhaseData) -> None:
        set_seed(self.seed)
        self.structure = MagicModel(self.features, self.device, self.seed)
        self.structure.fit(phase)
        self.attribute = _AttributeAutoencoder(self.features.event_dim).to(self.device)
        self.causal = _CausalGRU(self.features.event_dim).to(self.device)
        self.model = nn.ModuleDict({"attribute": self.attribute, "causal": self.causal})
        x = self.features.event_features(phase).to(self.device)
        benign = (phase.event_label == 0).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=2.0e-3)
        self._reset_peak()
        for _ in range(30):
            self.model.train()
            optimizer.zero_grad()
            attr_loss = F.mse_loss(self.attribute(x)[benign], x[benign])
            causal_prediction = self.causal(x)
            causal_mask = benign.clone()
            causal_mask[0] = False
            causal_loss = F.mse_loss(causal_prediction[causal_mask], x.roll(1, 0)[causal_mask])
            (attr_loss + causal_loss).backward()
            optimizer.step()
        self.model.eval()
        with torch.no_grad():
            views = self._uncalibrated_views(phase)
            self.reference_views = tuple(view[benign].detach().sort().values for view in views)
        self.peak_gpu_mb = max(self.peak_gpu_mb, self.structure.peak_gpu_mb)
        self._capture_peak()

    @torch.no_grad()
    def _uncalibrated_views(self, phase: PhaseData) -> Tuple[Tensor, Tensor, Tensor]:
        x = self.features.event_features(phase).to(self.device)
        attr = F.mse_loss(self.attribute(x), x, reduction="none").mean(dim=1)
        structural = self.structure.raw_view_scores(phase).to(self.device)
        causal_prediction = self.causal(x)
        causal = F.mse_loss(causal_prediction, x.roll(1, 0), reduction="none").mean(dim=1)
        causal[0] = causal[1:].median() if causal.numel() > 1 else 0.0
        return attr, structural, causal

    @torch.no_grad()
    def score_events(self, phase: PhaseData) -> Tensor:
        views = self._uncalibrated_views(phase)
        calibrated = []
        for values, reference in zip(views, self.reference_views):
            calibrated.append(
                torch.searchsorted(reference, values.contiguous(), right=True).float()
                / max(1, reference.numel())
            )
        self._capture_peak()
        return torch.stack(calibrated).mean(dim=0).cpu()


class KairosModel(BaselineModel):
    method = "KAIROS"

    def fit(self, phase: PhaseData) -> None:
        _prepend(REPO_ROOTS["KAIROS"] / "StreamSpot" / "src")
        import train_design_paper8_2 as native

        set_seed(self.seed)
        self.native = native
        # TGN storage must cover future node IDs even though only Phase-0 data
        # are used for fitting.  This reveals schema capacity, not labels.
        self.max_nodes = max(2, self.features.max_global_nodes)
        components = native._init_model(self.max_nodes, self.features.event_dim, self.device)
        (
            self.memory,
            self.gnn,
            self.link_pred,
            self.neighbor_loader,
            self.optimizer,
            self.criterion,
            self.assoc,
        ) = components
        self.model = nn.ModuleList((self.memory, self.gnn, self.link_pred))
        data = self.features.temporal_data(phase, benign_only=True)
        self._reset_peak()
        for _ in range(5):
            native._train_one_graph(
                data, self.memory, self.gnn, self.link_pred,
                self.neighbor_loader, self.optimizer, self.criterion,
                self.assoc, self.device, 128, self.max_nodes,
            )
        self._capture_peak()

    @torch.no_grad()
    def score_events(self, phase: PhaseData) -> Tensor:
        data = self.features.temporal_data(phase, benign_only=False).to(self.device)
        self.memory.eval()
        self.gnn.eval()
        self.link_pred.eval()
        self.memory.reset_state()
        self.neighbor_loader.reset_state()
        losses: List[Tensor] = []
        for start in range(0, int(data.src.numel()), 128):
            end = min(int(data.src.numel()), start + 128)
            src, dst = data.src[start:end], data.dst[start:end]
            t, msg = data.t[start:end], data.msg[start:end]
            n_id = torch.cat((src, dst)).unique()
            n_id, edge_index, e_id = self.neighbor_loader(n_id)
            self.assoc[n_id] = torch.arange(n_id.numel(), device=self.device)
            z, last_update = self.memory(n_id)
            z = self.gnn(z, last_update, edge_index, data.t[e_id], data.msg[e_id])
            logits = self.link_pred(z[self.assoc[src]], z[self.assoc[dst]]).view(-1)
            losses.append(F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits), reduction="none").cpu())
            self.memory.update_state(src, dst, t, msg)
            self.neighbor_loader.insert(src, dst)
            self.memory.detach()
        self._capture_peak()
        return torch.cat(losses)


MODEL_CLASSES = {
    "ProvX": ProvXModel,
    "ProvFusion": ProvFusionModel,
    "ORTHRUS": OrthrusModel,
    "THREATRACE": ThreatraceModel,
    "MAGIC": MagicModel,
    "KAIROS": KairosModel,
    "Flash-IDS": FlashModel,
}


def build_baseline(
    method: str,
    features: SharedFeatureBuilder,
    device: torch.device,
    seed: int,
) -> BaselineModel:
    if method not in MODEL_CLASSES:
        raise ValueError("unsupported native provenance baseline: %s" % method)
    return MODEL_CLASSES[method](features, device, seed)
