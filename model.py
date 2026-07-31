from typing import Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _batch_shape(x: torch.Tensor, batch: torch.Tensor) -> Tuple[int, int]:
    batch_size = int(batch.max().item()) + 1 if batch.numel() else 0
    return batch_size, x.size(0) // max(batch_size, 1)


def dense_adjacency(
    edge_index: torch.Tensor,
    edge_attr: Optional[torch.Tensor],
    batch_size: int,
    nodes_per_graph: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Convert batched sparse edges into dense weighted adjacency matrices."""
    adj = torch.zeros(
        (batch_size, nodes_per_graph, nodes_per_graph),
        device=device,
        dtype=dtype,
    )
    if edge_index.numel() > 0:
        src = edge_index[0].to(device)
        dst = edge_index[1].to(device)
        graph_id = torch.div(src, nodes_per_graph, rounding_mode="floor")
        local_src = src.remainder(nodes_per_graph)
        local_dst = dst.remainder(nodes_per_graph)
        values = (
            torch.ones_like(local_src, dtype=dtype, device=device)
            if edge_attr is None or edge_attr.numel() == 0
            else edge_attr.to(device=device, dtype=dtype).reshape(-1).clamp_min(0.0)
        )
        adj[graph_id, local_src, local_dst] = torch.maximum(
            adj[graph_id, local_src, local_dst], values
        )

    eye = torch.eye(nodes_per_graph, device=device, dtype=dtype).unsqueeze(0)
    return torch.maximum(adj, eye)


def global_mean_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    batch_size, nodes_per_graph = _batch_shape(x, batch)
    return x.view(batch_size, nodes_per_graph, -1).mean(dim=1)


def global_max_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    batch_size, nodes_per_graph = _batch_shape(x, batch)
    return x.view(batch_size, nodes_per_graph, -1).max(dim=1).values


class DenseGraphAttention(nn.Module):
    """Weighted dense-batch graph attention layer."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int,
        concat: bool,
        dropout: float,
        negative_slope: float,
    ) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.heads = heads
        self.concat = concat
        self.dropout = dropout
        self.negative_slope = negative_slope

        self.lin = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.edge_lin = nn.Linear(1, heads, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, out_dim))
        self.att_dst = nn.Parameter(torch.empty(heads, out_dim))
        self.bias = nn.Parameter(
            torch.zeros(heads * out_dim if concat else out_dim)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.edge_lin.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index, edge_attr, batch):
        batch_size, nodes_per_graph = _batch_shape(x, batch)
        x_dense = x.view(batch_size, nodes_per_graph, -1)
        h = self.lin(x_dense).view(
            batch_size, nodes_per_graph, self.heads, self.out_dim
        )
        adj = dense_adjacency(
            edge_index,
            edge_attr,
            batch_size,
            nodes_per_graph,
            x.device,
            x.dtype,
        )

        src_score = (
            h * self.att_src.view(1, 1, self.heads, self.out_dim)
        ).sum(dim=-1)
        dst_score = (
            h * self.att_dst.view(1, 1, self.heads, self.out_dim)
        ).sum(dim=-1)
        edge_score = self.edge_lin(adj.unsqueeze(-1))
        scores = F.leaky_relu(
            src_score.unsqueeze(2) + dst_score.unsqueeze(1) + edge_score,
            negative_slope=self.negative_slope,
        )
        scores = scores.masked_fill(
            adj.unsqueeze(-1) <= 0,
            torch.finfo(scores.dtype).min,
        )

        attn = F.dropout(
            torch.softmax(scores, dim=2),
            p=self.dropout,
            training=self.training,
        )
        out = torch.einsum("bijh,bjhc->bihc", attn, h)
        if self.concat:
            out = out.reshape(
                batch_size,
                nodes_per_graph,
                self.heads * self.out_dim,
            )
        else:
            out = out.mean(dim=2)
        return out.reshape(batch_size * nodes_per_graph, -1) + self.bias


class MixPool(nn.Module):
    """Learned mixture of graph-level mean and max pooling."""

    def __init__(self) -> None:
        super().__init__()
        self.pool_logits = nn.Parameter(torch.zeros(2))

    def forward(self, x, batch):
        weights = torch.softmax(self.pool_logits, dim=0)
        return (
            weights[0] * global_mean_pool(x, batch)
            + weights[1] * global_max_pool(x, batch)
        )


class GATViewBranch(nn.Module):
    """One view‑specific branch for PC, SR, or GCM connectivity graphs."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        gat_layers: int,
        dropout: float,
        negative_slope: float,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.gat_layers = max(1, min(int(gat_layers), 3))
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ELU(),
        )
        self.gat1 = DenseGraphAttention(
            input_dim,
            max(hidden_dim // 4, 1),
            heads=4,
            concat=True,
            dropout=dropout,
            negative_slope=negative_slope,
        )
        self.gat2 = DenseGraphAttention(
            hidden_dim,
            hidden_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            negative_slope=negative_slope,
        )
        self.gat3 = DenseGraphAttention(
            hidden_dim,
            hidden_dim,
            heads=1,
            concat=False,
            dropout=dropout,
            negative_slope=negative_slope,
        )
        self.pool = MixPool()
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.residual_gate = nn.Parameter(torch.zeros(()))

    def forward(self, x, edge_index, edge_attr, batch):
        residual = self.pool(self.input_proj(x), batch)
        h = F.dropout(
            F.elu(self.gat1(x, edge_index, edge_attr, batch)),
            p=self.dropout,
            training=self.training,
        )
        if self.gat_layers >= 2:
            h = F.dropout(
                F.elu(self.gat2(h, edge_index, edge_attr, batch)),
                p=self.dropout,
                training=self.training,
            )
        if self.gat_layers >= 3:
            h = F.dropout(
                F.elu(self.gat3(h, edge_index, edge_attr, batch)),
                p=self.dropout,
                training=self.training,
            )

        gate = torch.sigmoid(self.residual_gate)
        return self.out_norm(
            gate * self.pool(h, batch) + (1.0 - gate) * residual
        )


class CrossViewAttention(nn.Module):
    """Pairwise interaction between two graph‑level view embeddings."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.out = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.ELU(),
            nn.Dropout(dropout),
        )
        self.scale = math.sqrt(dim)

    def forward(self, a, b):
        qa, ka, va = self.query(a), self.key(a), self.value(a)
        qb, kb, vb = self.query(b), self.key(b), self.value(b)
        attn_ab = torch.sigmoid(
            torch.sum(qa * kb, dim=-1, keepdim=True) / self.scale
        )
        attn_ba = torch.sigmoid(
            torch.sum(qb * ka, dim=-1, keepdim=True) / self.scale
        )
        return self.out(
            torch.cat(
                [a + attn_ab * vb, b + attn_ba * va],
                dim=-1,
            )
        )


class DualStreamAdaptiveFusion(nn.Module):
    """Fuse raw‑view and pairwise interaction streams adaptively."""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.raw_stream = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
        )
        self.inter_stream = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
        )
        self.weight = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1),
        )
        self.enhance = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, raw_features, interaction_features):
        raw = self.raw_stream(raw_features)
        inter = self.inter_stream(interaction_features)
        weights = self.weight(torch.cat([raw, inter], dim=-1))
        fused = weights[:, 0:1] * raw + weights[:, 1:2] * inter
        return self.enhance(fused)


def poincare_expmap0(v: torch.Tensor, c: float) -> torch.Tensor:
    c_tensor = torch.as_tensor(
        c,
        dtype=v.dtype,
        device=v.device,
    ).clamp_min(1e-8)
    sqrt_c = torch.sqrt(c_tensor)
    norm = torch.linalg.norm(v, dim=-1, keepdim=True).clamp_min(1e-15)
    return torch.tanh(sqrt_c * norm) * v / (sqrt_c * norm)


def poincare_logmap0(y: torch.Tensor, c: float) -> torch.Tensor:
    c_tensor = torch.as_tensor(
        c,
        dtype=y.dtype,
        device=y.device,
    ).clamp_min(1e-8)
    sqrt_c = torch.sqrt(c_tensor)
    norm = torch.linalg.norm(y, dim=-1, keepdim=True).clamp_min(1e-15)
    scaled = (sqrt_c * norm).clamp(max=1.0 - 1e-5)
    return torch.atanh(scaled) * y / (sqrt_c * norm)


def poincare_project(
    y: torch.Tensor,
    c: float,
    eps: float = 1e-5,
) -> torch.Tensor:
    c_tensor = torch.as_tensor(
        c,
        dtype=y.dtype,
        device=y.device,
    ).clamp_min(1e-8)
    max_norm = (1.0 - eps) / torch.sqrt(c_tensor)
    norm = torch.linalg.norm(y, dim=-1, keepdim=True).clamp_min(1e-15)
    return torch.where(norm > max_norm, y / norm * max_norm, y)


class HyperbolicFeatureEncoder(nn.Module):
    """Post‑fusion Poincaré‑ball residual encoder."""

    def __init__(
        self,
        hidden_dim: int,
        dropout: float,
        num_layers: int,
        curvature: float,
        tangent_scale: float,
    ) -> None:
        super().__init__()
        self.curvature = curvature
        self.tangent_scale = tangent_scale
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(max(1, int(num_layers)))
            ]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        residual = x
        h = x
        curvature = float(max(self.curvature, 1e-6))
        scale = float(max(self.tangent_scale, 1e-4))

        for layer in self.layers:
            tangent = torch.tanh(layer(h)) * scale
            hyp = poincare_project(
                poincare_expmap0(tangent.float(), curvature),
                curvature,
            )
            h = poincare_logmap0(hyp, curvature)

        gate = torch.sigmoid(self.gate)
        return self.out_norm(gate * h + (1.0 - gate) * residual)


class MultiViewHyperbolicDAFModel(nn.Module):
    """Three‑view feature extractor and final classifier."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        dropout: float,
        gat_layers: int,
        negative_slope: float,
        hyperbolic_layers: int,
        hyperbolic_curvature: float,
        hyperbolic_tangent_scale: float,
    ) -> None:
        super().__init__()
        branch_args = (
            input_dim,
            hidden_dim,
            gat_layers,
            dropout,
            negative_slope,
        )
        self.pc_branch = GATViewBranch(*branch_args)
        self.sr_branch = GATViewBranch(*branch_args)
        self.gcm_branch = GATViewBranch(*branch_args)

        self.attn_pc_sr = CrossViewAttention(hidden_dim, dropout)
        self.attn_pc_gcm = CrossViewAttention(hidden_dim, dropout)
        self.attn_sr_gcm = CrossViewAttention(hidden_dim, dropout)

        self.fusion = DualStreamAdaptiveFusion(hidden_dim, dropout)
        self.hyperbolic_encoder = HyperbolicFeatureEncoder(
            hidden_dim,
            dropout,
            hyperbolic_layers,
            hyperbolic_curvature,
            hyperbolic_tangent_scale,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def extract_fusion_features(self, data):
        batch = data.batch
        pc = self.pc_branch(
            data.x_pc,
            data.edge_index_pc,
            data.edge_attr_pc,
            batch,
        )
        sr = self.sr_branch(
            data.x_sr,
            data.edge_index_sr,
            data.edge_attr_sr,
            batch,
        )
        gcm = self.gcm_branch(
            data.x_gcm,
            data.edge_index_gcm,
            data.edge_attr_gcm,
            batch,
        )

        raw = torch.cat([pc, sr, gcm], dim=-1)
        interactions = torch.cat(
            [
                self.attn_pc_sr(pc, sr),
                self.attn_pc_gcm(pc, gcm),
                self.attn_sr_gcm(sr, gcm),
            ],
            dim=-1,
        )
        return self.fusion(raw, interactions)

    def extract_fused_features(self, data):
        fused = self.extract_fusion_features(data)
        return self.hyperbolic_encoder(fused).float()

    def forward(self, data):
        return self.classifier(self.extract_fused_features(data))