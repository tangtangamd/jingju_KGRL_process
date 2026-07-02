"""
V7 Model: extends V6Model with rdf_type scatter_mean, role_type embeddings,
IS_INVERSE parameter sharing, and RGAT attention weight access.

V7 improvements (all retained):
  - rdf_type edges: non-parametric scatter_mean TBox-ABox bridge
  - role_type_emb: virtual edge attribute injection
  - IS_INVERSE parameter sharing applied post-init (replaces L_inv)
  - Exposes RGAT attention weights for entropy regularization
  - ComplEx-only decoder (RotatE removed — incompatible with InfoNCE)
"""
import torch
import torch.nn as nn
from typing import Optional, Tuple

from v6_model.models.v6_model import V6Model
from v7_model.decoder import apply_inverse_param_sharing
from v7_model.models.rgat import RGATEncoderV7


class V7Model(V6Model):
    """V7 model: V6Model + V7 improvements (ComplEx-only, attention hooks)."""

    def __init__(self, *args, **kwargs):
        # Pop V7-specific kwargs before passing to V6Model
        self._use_decoder2 = kwargs.pop('use_decoder2', True)
        self._inverse_pairs = kwargs.pop('inverse_rel_pairs', [])
        self._inverse_param_sharing = kwargs.pop('use_inverse_param_sharing', True)
        self._rel_name_to_idx = kwargs.pop('rel_name_to_idx', {})
        self._num_role_types = kwargs.pop('num_role_types', 0)

        # Capture RGAT params for V7 encoder replacement
        # V6Model signature: (num_nodes, num_relations, d=128, num_heads=4,
        #   num_bases=8, num_layers=1, dropout=0.3, ...)
        # All params are passed as keyword args from train.py; handle positional too.
        _num_relations = kwargs.get('num_relations', args[1] if len(args) > 1 else 30)
        _d = kwargs.get('d', 128)
        _num_heads = kwargs.get('num_heads', 4)
        _num_bases = kwargs.get('num_bases', 8)
        _num_layers = kwargs.get('num_layers', 1)
        _dropout = kwargs.get('dropout', 0.3)

        super().__init__(*args, **kwargs)

        # ── V7: Role type embedding (from virtual edges: i_识别, a_识别, t_对应) ──
        if self._num_role_types > 0:
            self.role_type_emb = nn.Embedding(self._num_role_types, self.d)

        # ── V7: Replace encoder with V7 version that captures attention weights ──
        self.encoder = RGATEncoderV7(
            in_dim=_d,
            hidden_dim=_d,
            out_dim=_d,
            num_relations=_num_relations,
            num_heads=_num_heads,
            num_bases=_num_bases,
            num_layers=_num_layers,
            dropout=_dropout,
        )

        # V7: Second decoder disabled — RotatE incompatible with InfoNCE loss.
        # ComplEx-only mode keeps all other V7 improvements active.
        self.decoder2 = None
        self.enc_to_dec2 = None

        # V7: Store for attention weight capture
        self._last_attn_weights = []

    def apply_inverse_sharing(self, data):
        """Apply IS_INVERSE parameter sharing to both decoders (post-init)."""
        if not self._inverse_param_sharing:
            return

        if not hasattr(data, 'inverse_rel_pairs') or not data.inverse_rel_pairs:
            data.inverse_rel_pairs = self._inverse_pairs

        apply_inverse_param_sharing(self.decoder, data)

    def _init_with_features(self,
                            initial_features,
                            timbre_features=None,
                            image_features=None,
                            text_features=None,
                            hyperbolic_emb=None,
                            node_role_type_ids=None,
                            video_multimodal_features=None):
        """V7 override: inject role_type + scene-clustered video features."""
        super()._init_with_features(
            initial_features, timbre_features, image_features,
            text_features, hyperbolic_emb,
        )

        # V7: role_type embedding injection (§1.5)
        if node_role_type_ids and self._num_role_types > 0:
            with torch.no_grad():
                combined = self.node_emb.data.clone()
                for node_idx, role_id in node_role_type_ids.items():
                    if node_idx < self.num_nodes and role_id < self._num_role_types:
                        combined[node_idx] = combined[node_idx] + self.role_type_emb.weight[role_id]
                self.node_emb.data = combined

        # V7: scene-clustered video multi-modal initialization (§1.3)
        if video_multimodal_features:
            with torch.no_grad():
                combined = self.node_emb.data.clone()
                for v_idx, feat in video_multimodal_features.items():
                    if v_idx < self.num_nodes:
                        feat_device = feat.to(combined.device)
                        if feat.size(0) == 768 + 1024:  # CLIP + BGE-M3
                            clip_proj = self.image_proj(feat_device[:768])
                            text_proj = self.text_proj(feat_device[768:])
                            combined[v_idx] = combined[v_idx] + 0.5 * (clip_proj + text_proj)
                        elif feat.size(0) == 768:  # CLIP only
                            projected = self.image_proj(feat_device)
                            combined[v_idx] = combined[v_idx] + 0.5 * projected
                self.node_emb.data = combined

    def set_rdf_edges(self, rdf_edge_index, class_mask):
        """Store rdf_type edges for scatter_mean aggregation in encode().

        Args:
            rdf_edge_index: [2, E] — [instance_idx, class_idx]
            class_mask: [N] bool — True for Class nodes
        """
        self.register_buffer('_rdf_edge_index', rdf_edge_index, persistent=False)
        self.register_buffer('_class_mask', class_mask, persistent=False)

    def set_role_type_mapping(self, node_role_type_id, role_type_to_class):
        """Store role_type → 行当 Class node mapping for scatter_mean.

        Symmetric to rdf_type scatter_mean: role_type annotations from virtual
        edges are treated as soft rdf_type labels. h_{Class"青衣"} = mean of all
        media nodes annotated with role_type '青衣'.

        Args:
            node_role_type_id: Dict[int, int] — media_node_idx → role_type_id
            role_type_to_class: Dict[int, int] — role_type_id → 行当 Class node idx
        """
        if not node_role_type_id or not role_type_to_class:
            self._rt_instance_idx = None
            self._rt_type_ids = None
            self._rt_class_idx = None
            return

        instance_indices = []
        type_ids = []
        for node_idx, rt_id in node_role_type_id.items():
            if rt_id in role_type_to_class:
                instance_indices.append(node_idx)
                type_ids.append(rt_id)

        if not instance_indices:
            self._rt_instance_idx = None
            self._rt_type_ids = None
            self._rt_class_idx = None
            return

        device = self.node_emb.device
        self.register_buffer('_rt_instance_idx',
                             torch.tensor(instance_indices, dtype=torch.long, device=device),
                             persistent=False)
        self.register_buffer('_rt_type_ids',
                             torch.tensor(type_ids, dtype=torch.long, device=device),
                             persistent=False)

        num_rt = max(role_type_to_class.keys()) + 1
        class_idx_list = [-1] * num_rt
        for rt_id, c_idx in role_type_to_class.items():
            class_idx_list[rt_id] = c_idx
        self.register_buffer('_rt_class_idx',
                             torch.tensor(class_idx_list, dtype=torch.long, device=device),
                             persistent=False)

        n_mapped = len(set(type_ids))
        print(f"Role type scatter_mean: {len(instance_indices)} media nodes → "
              f"{n_mapped} 行当 Class nodes")

    def _scatter_mean_class(self, x, num_nodes):
        """Replace Class node embeddings with the mean of their rdf_type instances.

        Non-parametric centroid pooling — Class = mean(instances).
        Called once after all RGAT layers because rdf_type is deterministic
        ontology knowledge, not a learnable process. Iterative interleaving
        would create a spurious feedback loop (instances→Class→instances→...).
        """
        if not hasattr(self, '_rdf_edge_index') or self._rdf_edge_index is None:
            return x
        rdf_ei = self._rdf_edge_index
        if rdf_ei.size(1) == 0:
            return x

        instance_idx = rdf_ei[0]
        class_idx = rdf_ei[1]

        summed = torch.zeros_like(x)
        count = torch.zeros(num_nodes, device=x.device)
        summed.scatter_add_(0, class_idx.unsqueeze(-1).expand(-1, x.size(1)),
                            x[instance_idx])
        count.scatter_add_(0, class_idx,
                           torch.ones(rdf_ei.size(1), device=x.device))
        mean_class = summed / count.clamp(min=1).unsqueeze(-1)

        x = x.clone()
        valid_mask = self._class_mask & (count > 0)
        x[valid_mask] = mean_class[valid_mask]
        return x

    def _scatter_mean_role_type(self, x, num_nodes):
        """Replace 行当 Class embeddings with the mean of their role_type instances.

        Symmetric to rdf_type scatter_mean (§3.1): role_type annotations
        from virtual edges are treated as deterministic labels (not learnable
        attention). Each 行当 Class node = mean of all media nodes sharing
        that role_type, across all modalities (audio, image, text) with equal
        weight — consistent with the rdf_type "one instance, one vote" principle.
        """
        if self._rt_instance_idx is None or self._rt_instance_idx.size(0) == 0:
            return x

        instance_idx = self._rt_instance_idx
        type_ids = self._rt_type_ids
        class_idx = self._rt_class_idx  # [num_role_types] → class node or -1

        num_rt = class_idx.size(0)

        summed = torch.zeros(num_rt, x.size(1), device=x.device)
        count = torch.zeros(num_rt, device=x.device)
        summed.scatter_add_(0, type_ids.unsqueeze(-1).expand(-1, x.size(1)),
                            x[instance_idx])
        count.scatter_add_(0, type_ids,
                           torch.ones(instance_idx.size(0), device=x.device))

        valid_mask = count > 0
        mean_role = summed[valid_mask] / count[valid_mask].unsqueeze(-1)

        x = x.clone()
        valid_rt_ids = valid_mask.nonzero(as_tuple=True)[0]
        for i, rt_id in enumerate(valid_rt_ids.tolist()):
            c_idx = class_idx[rt_id].item()
            if 0 <= c_idx < num_nodes:
                x[c_idx] = mean_role[i]

        return x

    def encode(self, edge_index, edge_type, num_nodes=None):
        """Encode with RGAT + final rdf_type scatter_mean pooling.

        rdf_type is deterministic expert knowledge, not a learnable parameter.
        It is applied once after all RGAT layers as a one-shot knowledge injection:
        Class node embeddings are set to the centroid of their instances.
        No iterative refinement — the ontology is known, not learned.
        """
        if num_nodes is None:
            num_nodes = self.node_emb.size(0)

        x = self.dropout(self.node_emb)

        # RGAT message passing (kg + onto + self-loop, no rdf_type)
        self._last_attn_weights = []
        for layer in self.encoder.layers:
            x = layer(x, edge_index, edge_type, num_nodes)
            if hasattr(layer, '_last_attn_weights'):
                self._last_attn_weights.append(layer._last_attn_weights)

        # One-shot deterministic injection: Class = centroid of its instances
        x = self._scatter_mean_class(x, num_nodes)

        # One-shot: 行当 Class = centroid of role_type-annotated media nodes
        x = self._scatter_mean_role_type(x, num_nodes)

        return self.enc_to_dec(x)

    def get_attn_weights(self):
        """Return captured attention weights for entropy loss computation."""
        return self._last_attn_weights

    def forward(self, edge_index, edge_type, triples, num_nodes=None):
        """Forward pass with ComplEx decoder."""
        if num_nodes is None:
            num_nodes = self.node_emb.size(0)

        node_emb = self.encode(edge_index, edge_type, num_nodes)

        head = triples[:, 0]
        rel = triples[:, 1]
        tail = triples[:, 2]

        scores = self.decoder(node_emb, head, rel, tail)
        return scores, node_emb

    def score_all_candidates(self, node_emb, head, rel):
        """Score all possible tails for evaluation."""
        return self.decoder.score_all_tails(node_emb, head, rel)
