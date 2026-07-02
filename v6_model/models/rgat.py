"""
RGAT: Relational Graph Attention Network (V6 §2.5).

Key features:
- K=4 attention heads, each learning different semantic aggregation patterns
- Relation-aware attention: each relation type r has independent attention vector a_r
- Replaces R-GCN's uniform 1/|N_v^r| aggregation with learned attention weights
- Basis decomposition B=8 for parameter efficiency across 25+ relation types
- Memory-efficient: processes edges grouped by relation type
- L=1 layer (main), L=2 for ablation
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class RGATLayer(nn.Module):
    """Single RGAT layer with multi-head relation-aware attention.

    Memory-efficient implementation: processes each relation type separately
    to avoid materializing [E, in_dim, head_dim] weight tensors.
    """

    def __init__(self,
                 in_dim: int,
                 out_dim: int,
                 num_relations: int,
                 num_heads: int = 4,
                 num_bases: int = 8,
                 dropout: float = 0.3):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_relations = num_relations
        self.num_heads = num_heads
        self.num_bases = num_bases
        self.dropout_rate = dropout

        assert out_dim % num_heads == 0, \
            f"out_dim={out_dim} must be divisible by num_heads={num_heads}"
        self.head_dim = out_dim // num_heads

        # ── Basis decomposition (V6: B=8) ──
        self.bases = nn.Parameter(torch.FloatTensor(num_bases, in_dim, self.head_dim))
        self.comps = nn.Parameter(torch.FloatTensor(num_relations, num_bases))

        # ── Self-loop weight ──
        self.W_self = nn.Parameter(torch.FloatTensor(in_dim, self.head_dim))

        # ── Attention vectors (one per relation per head) ──
        self.attention_vecs = nn.Parameter(
            torch.FloatTensor(num_heads, num_relations, 2 * self.head_dim)
        )

        # ── Output projection ──
        self.output_proj = nn.Linear(num_heads * self.head_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.dropout = nn.Dropout(dropout)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.bases, gain=nn.init.calculate_gain('relu'))
        nn.init.xavier_uniform_(self.comps)
        nn.init.xavier_uniform_(self.W_self)
        nn.init.xavier_uniform_(self.attention_vecs)
        nn.init.xavier_uniform_(self.output_proj.weight)

    def _get_relation_weights(self) -> torch.Tensor:
        """W_r = Σ_b c_{rb} · V_b.  [R, in_dim, head_dim]."""
        return torch.einsum('rb,bih->rih', self.comps, self.bases)

    def forward(self,
                x: torch.Tensor,
                edge_index: torch.LongTensor,
                edge_type: torch.LongTensor,
                num_nodes: Optional[int] = None) -> torch.Tensor:
        if num_nodes is None:
            num_nodes = x.size(0)

        device = x.device
        edge_index = edge_index.to(device)
        edge_type = edge_type.to(device).clamp(0, self.num_relations - 1)

        W_r = self._get_relation_weights()  # [R, in_dim, head_dim]
        src = edge_index[0]
        dst = edge_index[1]
        rel = edge_type

        # Pre-group edges by relation type (only relations with edges)
        active_rels = rel.unique().tolist()
        rel_masks = {r: (rel == r) for r in active_rels}

        # ── Aggregate per head ──
        agg_parts = []

        for head in range(self.num_heads):
            agg_head = torch.zeros(num_nodes, self.head_dim, device=device)

            for r in active_rels:
                mask = rel_masks[r]
                r_src = src[mask]
                r_dst = dst[mask]

                W = W_r[r]  # [in_dim, head_dim]

                # Transform source and destination
                h_src = x[r_src] @ W  # [E_r, head_dim]
                h_dst = x[r_dst] @ W

                # Attention: a_r ∈ [2*head_dim]
                a_r = self.attention_vecs[head, r]  # [2*head_dim]
                concat_h = torch.cat([h_dst, h_src], dim=-1)  # [E_r, 2*head_dim]
                attn_raw = (a_r.unsqueeze(0) * concat_h).sum(dim=-1)
                attn = F.leaky_relu(attn_raw, negative_slope=0.2)

                # Softmax per destination node
                attn_max = attn.max().detach()
                attn_exp = torch.exp(attn - attn_max)
                sum_per_dst = torch.zeros(num_nodes, device=device)
                sum_per_dst.scatter_add_(0, r_dst, attn_exp)
                attn_norm = attn_exp / (sum_per_dst[r_dst] + 1e-10)

                # Weighted message aggregation
                msg = h_src * attn_norm.unsqueeze(-1)
                agg_head.index_add_(0, r_dst, msg)

            agg_parts.append(agg_head)

        # ── Self-loop ──
        self_x = x @ self.W_self  # [N, head_dim]

        # ── Combine heads ──
        multi_head = torch.stack(agg_parts, dim=1)  # [N, K, head_dim]
        multi_head = multi_head.reshape(num_nodes, self.num_heads * self.head_dim)
        multi_head = multi_head + self_x.repeat(1, self.num_heads)

        # ── Final output ──
        output = self.output_proj(multi_head) + self.bias
        output = F.relu(output)
        output = self.dropout(output)

        if self.in_dim == self.out_dim:
            output = output + x

        return output


class RGATEncoder(nn.Module):
    """Stackable RGAT encoder (L=1 main, L=2 for ablation)."""

    def __init__(self,
                 in_dim: int,
                 hidden_dim: int,
                 out_dim: int,
                 num_relations: int,
                 num_heads: int = 4,
                 num_bases: int = 8,
                 num_layers: int = 1,
                 dropout: float = 0.3):
        super().__init__()
        self.num_layers = num_layers

        layers = []
        current_dim = in_dim

        for i in range(num_layers):
            odim = hidden_dim if i < num_layers - 1 else out_dim
            layers.append(RGATLayer(
                in_dim=current_dim,
                out_dim=odim,
                num_relations=num_relations,
                num_heads=num_heads,
                num_bases=num_bases,
                dropout=dropout,
            ))
            current_dim = odim

        self.layers = nn.ModuleList(layers)

    def forward(self,
                x: torch.Tensor,
                edge_index: torch.LongTensor,
                edge_type: torch.LongTensor,
                num_nodes: Optional[int] = None) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, edge_index, edge_type, num_nodes)
        return x


def edges_to_coo(edges: torch.LongTensor) -> Tuple[torch.LongTensor, torch.LongTensor]:
    """Convert [E, 3] edge tensor (h, r, t) to COO (edge_index, edge_type)."""
    if edges.size(0) == 0:
        return (torch.zeros((2, 0), dtype=torch.long),
                torch.zeros(0, dtype=torch.long))
    edge_index = torch.stack([edges[:, 0], edges[:, 2]], dim=0)  # [2, E]
    edge_type = edges[:, 1]  # [E]
    return edge_index, edge_type
