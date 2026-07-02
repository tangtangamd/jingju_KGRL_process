"""
V6 Model: RGAT encoder + ComplEx/DistMult decoder + hyperbolic concept init.

V6 §2: Full architecture combining:
  1. RGAT encoder (relation-aware graph attention)
  2. ComplEx/DistMult decoder for link prediction
  3. Poincaré hyperbolic embeddings for concept hierarchy
  4. Multi-modal feature projections
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple

from .rgat import RGATEncoder, edges_to_coo
from .decoder import ComplEx, DistMult


class V6Model(nn.Module):
    """Complete V6 representation learning model."""

    def __init__(self,
                 num_nodes: int,
                 num_relations: int,
                 d: int = 128,
                 num_heads: int = 4,
                 num_bases: int = 8,
                 num_layers: int = 1,
                 dropout: float = 0.3,
                 decoder_type: str = 'complex',
                 concept_node_indices: torch.LongTensor = None,
                 hyperbolic_dim: int = 16,
                 text_dim: int = 1024,
                 timbre_dim: int = 64,
                 image_dim: int = 768):
        super().__init__()
        self.d = d
        self.num_nodes = num_nodes
        self.num_relations = num_relations
        self.decoder_type = decoder_type

        # ── Node embeddings ──
        # ID embeddings for all nodes (learned)
        self.node_emb = nn.Parameter(torch.FloatTensor(num_nodes, d))
        nn.init.xavier_uniform_(self.node_emb)

        # ── Feature projections ──
        # Project BGE-M3 text features: 1024d → d
        self.text_proj = nn.Linear(text_dim, d, bias=False)
        # Project timbre features: 64d → d
        self.timbre_proj = nn.Linear(timbre_dim, d, bias=False)
        # Project image features: 768d → d
        self.image_proj = nn.Linear(image_dim, d, bias=False)

        # ── Hyperbolic concept projection ──
        self.hyperbolic_proj = nn.Linear(hyperbolic_dim, d, bias=False)
        self.concept_node_indices = (concept_node_indices
                                     if concept_node_indices is not None
                                     else torch.tensor([], dtype=torch.long))

        # ── Feature gate: learn how much to trust features vs ID embedding ──
        self.feature_gate = nn.Parameter(torch.zeros(1))

        # ── RGAT Encoder ──
        # Input: d → hidden → d (or directly d→d for L=1)
        self.encoder = RGATEncoder(
            in_dim=d,
            hidden_dim=d,
            out_dim=d,
            num_relations=num_relations,
            num_heads=num_heads,
            num_bases=num_bases,
            num_layers=num_layers,
            dropout=dropout,
        )

        # ── Decoder ──
        decoder_dim = d * 2 if decoder_type == 'complex' else d
        if decoder_type == 'complex':
            self.decoder = ComplEx(num_relations, d)
            # Project from d → 2d for ComplEx
            self.enc_to_dec = nn.Linear(d, d * 2, bias=False)
        else:
            self.decoder = DistMult(num_relations, d)
            self.enc_to_dec = nn.Identity()

        self.dropout = nn.Dropout(dropout)

    def _init_with_features(self,
                            initial_features: torch.FloatTensor,
                            timbre_features: Optional[torch.FloatTensor] = None,
                            image_features: Optional[torch.FloatTensor] = None,
                            text_features: Optional[torch.FloatTensor] = None,
                            hyperbolic_emb: Optional[torch.FloatTensor] = None):
        """Initialize node embeddings with multi-modal features + hyperbolic init.

        Called once before training to set initial node_emb values.
        """
        with torch.no_grad():
            # Start with ID embedding (random)
            combined = self.node_emb.clone()

            # Add timbre projection where available
            if timbre_features is not None:
                timbre_mask = (timbre_features.abs().sum(dim=-1) > 0)
                if timbre_mask.any():
                    tproj = self.timbre_proj(timbre_features[timbre_mask])
                    combined[timbre_mask] = combined[timbre_mask] + tproj

            # Add image projection where available
            if image_features is not None:
                img_mask = (image_features.abs().sum(dim=-1) > 0)
                if img_mask.any():
                    iproj = self.image_proj(image_features[img_mask])
                    combined[img_mask] = combined[img_mask] + iproj

            # Add hyperbolic init for concept nodes
            if hyperbolic_emb is not None and len(self.concept_node_indices) > 0:
                hproj = self.hyperbolic_proj(hyperbolic_emb)
                indices = self.concept_node_indices.to(hproj.device)
                valid = indices[indices < self.num_nodes]
                combined[valid] = combined[valid] + hproj[:len(valid)]

            self.node_emb.data = combined

    def _get_initial_embeddings(self) -> torch.Tensor:
        """Get initial node embeddings (before GNN)."""
        return self.node_emb

    def encode(self,
               edge_index: torch.LongTensor,
               edge_type: torch.LongTensor,
               num_nodes: Optional[int] = None) -> torch.Tensor:
        """Encode graph through RGAT to get final node representations.

        Returns:
            Node embeddings [N, d*2] for ComplEx or [N, d] for DistMult
        """
        if num_nodes is None:
            num_nodes = self.node_emb.size(0)

        x = self.dropout(self.node_emb)
        x = self.encoder(x, edge_index, edge_type, num_nodes)
        return self.enc_to_dec(x)

    def forward(self,
                edge_index: torch.LongTensor,
                edge_type: torch.LongTensor,
                triples: torch.LongTensor,
                num_nodes: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full forward pass: encode graph → score triples.

        Args:
            edge_index: GNN edges in COO format [2, E_gnn]
            edge_type: GNN edge types [E_gnn]
            triples: Query triples [B, 3] — (h, r, t)
            num_nodes: total node count

        Returns:
            (scores [B], node_embeddings [N, d*2])
        """
        if num_nodes is None:
            num_nodes = self.node_emb.size(0)

        node_emb = self.encode(edge_index, edge_type, num_nodes)

        head = triples[:, 0]
        rel = triples[:, 1]
        tail = triples[:, 2]

        scores = self.decoder(node_emb, head, rel, tail)
        return scores, node_emb

    def score_all_candidates(self,
                              node_emb: torch.Tensor,
                              head: torch.LongTensor,
                              rel: torch.LongTensor) -> torch.Tensor:
        """Score all possible tails for evaluation. Returns [B, N]."""
        return self.decoder.score_all_tails(node_emb, head, rel)
