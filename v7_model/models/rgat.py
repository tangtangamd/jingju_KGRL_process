"""
V7 RGAT extension: exposes per-edge attention weights for entropy regularization.

Wraps V6's RGATLayer to capture the softmax-normalized attention weights
during forward pass, enabling L_attn entropy computation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from v6_model.models.rgat import RGATLayer, RGATEncoder


class RGATLayerV7(RGATLayer):
    """RGATLayer that exposes attention weights for entropy regularization.

    After forward(), self._last_attn_weights contains the softmax-normalized
    attention scores [E, K] across all edges and heads.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._last_attn_weights = None

    def forward(self, x, edge_index, edge_type, num_nodes=None):
        if num_nodes is None:
            num_nodes = x.size(0)

        device = x.device
        edge_index = edge_index.to(device)
        edge_type = edge_type.to(device).clamp(0, self.num_relations - 1)

        W_r = self._get_relation_weights()
        src = edge_index[0]
        dst = edge_index[1]
        rel = edge_type

        active_rels = rel.unique().tolist()
        rel_masks = {r: (rel == r) for r in active_rels}

        # Collect attention weights for entropy computation
        # Organized as: per_head_weights[head_idx] = list of [E_r, 1] tensors
        per_head_weights = [[] for _ in range(self.num_heads)]
        agg_parts = []

        for head in range(self.num_heads):
            agg_head = torch.zeros(num_nodes, self.head_dim, device=device)

            for r in active_rels:
                mask = rel_masks[r]
                r_src = src[mask]
                r_dst = dst[mask]
                E_r = r_src.size(0)

                W = W_r[r]
                h_src = x[r_src] @ W
                h_dst = x[r_dst] @ W

                a_r = self.attention_vecs[head, r]
                concat_h = torch.cat([h_dst, h_src], dim=-1)
                attn_raw = (a_r.unsqueeze(0) * concat_h).sum(dim=-1)
                attn = F.leaky_relu(attn_raw, negative_slope=0.2)

                attn_max = attn.max().detach()
                attn_exp = torch.exp(attn - attn_max)
                sum_per_dst = torch.zeros(num_nodes, device=device)
                sum_per_dst.scatter_add_(0, r_dst, attn_exp)
                attn_norm = attn_exp / (sum_per_dst[r_dst] + 1e-10)

                # Capture attention weight for this (head, relation) → [E_r, 1]
                per_head_weights[head].append(attn_norm.unsqueeze(1))

                msg = h_src * attn_norm.unsqueeze(-1)
                agg_head.index_add_(0, r_dst, msg)

            agg_parts.append(agg_head)

        # Store captured attention: per-head concat → [E, K]
        head_tensors = []
        for head in range(self.num_heads):
            if per_head_weights[head]:
                # Concat all relations for this head along dim=0 → [E, 1]
                head_tensors.append(torch.cat(per_head_weights[head], dim=0))
        self._last_attn_weights = torch.cat(head_tensors, dim=-1) if head_tensors else None

        # Self-loop
        self_x = x @ self.W_self

        # Combine heads
        multi_head = torch.stack(agg_parts, dim=1)
        multi_head = multi_head.reshape(num_nodes, self.num_heads * self.head_dim)
        multi_head = multi_head + self_x.repeat(1, self.num_heads)

        output = self.output_proj(multi_head) + self.bias
        output = F.relu(output)
        output = self.dropout(output)

        if self.in_dim == self.out_dim:
            output = output + x

        return output


class RGATEncoderV7(RGATEncoder):
    """RGATEncoder using V7 layers with attention weight capture."""

    def __init__(self, *args, **kwargs):
        num_heads = kwargs.get('num_heads', 4)
        num_relations = kwargs.get('num_relations', 30)
        num_bases = kwargs.get('num_bases', 8)
        dropout = kwargs.get('dropout', 0.3)
        in_dim = args[0] if args else kwargs.get('in_dim', 128)
        hidden_dim = args[1] if len(args) > 1 else kwargs.get('hidden_dim', 128)
        out_dim = args[2] if len(args) > 2 else kwargs.get('out_dim', 128)
        num_layers = kwargs.pop('num_layers', 1)

        # Init parent without layers, we'll build our own
        super(RGATEncoder, self).__init__()
        self.num_layers = num_layers

        layers = []
        current_dim = in_dim
        for i in range(num_layers):
            odim = hidden_dim if i < num_layers - 1 else out_dim
            layers.append(RGATLayerV7(
                in_dim=current_dim, out_dim=odim,
                num_relations=num_relations, num_heads=num_heads,
                num_bases=num_bases, dropout=dropout,
            ))
            current_dim = odim
        self.layers = nn.ModuleList(layers)
