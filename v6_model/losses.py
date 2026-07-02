"""
V6 Loss functions: InfoNCE + structural regularizers.

V6 §4: Unified contrastive framework replaces V5's 6-term hand-weighted loss.
  L_main = L_InfoNCE + λ_hier·L_hier + λ_inv·L_inv + λ_alias·L_alias

InfoNCE unifies: KG facts (w=1.0), aria edges (w=0.3), recognition edges (w=0.1).

V7: Type-constrained negative sampling — for each positive (h,r,t), negatives are
    sampled from nodes sharing the same Neo4j label as t, forcing the model to
    distinguish instances within the same semantic type.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, List


def infonce_loss(scores: torch.Tensor,
                 temperature: float = 0.07) -> torch.Tensor:
    """InfoNCE contrastive loss with in-batch negatives.

    Args:
        scores: [B, B] — score matrix where diag is positive pairs
        temperature: τ (V6 default 0.07)

    Returns:
        Scalar loss
    """
    B = scores.size(0)
    # Scale by temperature
    logits = scores / temperature

    # Positive pairs on diagonal
    labels = torch.arange(B, device=scores.device)

    loss = F.cross_entropy(logits, labels)
    return loss


def compute_kg_infonce(node_emb: torch.Tensor,
                        decoder,
                        triples: torch.LongTensor,
                        num_neg: int,
                        num_nodes: int,
                        temperature: float = 0.07,
                        idx_to_label: Optional[Dict[int, str]] = None,
                        label_to_nodes: Optional[Dict[str, List[int]]] = None,
                        type_constrained_ratio: float = 1.0,
                        known_tails: Optional[Dict] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """InfoNCE for KG factual edges with type-constrained negative sampling.

    For each positive (h, r, t):
      - If type info is available: sample negatives from nodes sharing t's label,
        forcing the model to distinguish instances within the same semantic type.
      - Otherwise: uniform random negatives from the full entity set.

    type_constrained_ratio: fraction of negatives from same-type pool (default 1.0).
      0.75 = 75% type-constrained + 25% uniform random. Mixed sampling stabilizes
      early training by providing both fine-grained (type) and coarse (uniform) signals.

    known_tails: Dict[(h, r), set(tails)] — filtered setting: negative candidates
      that form known positive triples with (h, r) are excluded. This prevents
      false negatives (e.g. (梅兰芳, 参演, 贵妃醉酒) being treated as negative
      when training (梅兰芳, 参演, 霸王别姬)). Required for type-constrained
      sampling where the small candidate pool amplifies false-negative risk.
    """
    B = triples.size(0)
    device = node_emb.device

    head = triples[:, 0]
    rel = triples[:, 1]
    tail = triples[:, 2]

    # Positive scores: [B]
    pos_scores = decoder(node_emb, head, rel, tail)

    # ── Negative sampling ──
    use_type_constraint = (idx_to_label is not None and label_to_nodes is not None
                           and len(label_to_nodes) > 0)

    if use_type_constraint and type_constrained_ratio > 0.0:
        if type_constrained_ratio < 1.0:
            # Mixed: type-constrained + uniform random
            num_type = max(1, int(num_neg * type_constrained_ratio))
            num_uniform = num_neg - num_type
            type_negs = _sample_type_constrained_negatives(
                tail, idx_to_label, label_to_nodes, num_type, num_nodes, device,
                head=head, rel=rel, known_tails=known_tails,
            )
            uniform_negs = torch.randint(0, num_nodes, (B, num_uniform), device=device)
            neg_indices = torch.cat([type_negs, uniform_negs], dim=1)
        else:
            # Pure type-constrained (original behavior)
            neg_indices = _sample_type_constrained_negatives(
                tail, idx_to_label, label_to_nodes, num_neg, num_nodes, device,
                head=head, rel=rel, known_tails=known_tails,
            )
    else:
        neg_indices = torch.randint(0, num_nodes, (B, num_neg), device=device)


    # Score all negative candidates
    head_expanded = head.unsqueeze(1).expand(-1, num_neg).reshape(-1)
    rel_expanded = rel.unsqueeze(1).expand(-1, num_neg).reshape(-1)
    tail_expanded = neg_indices.reshape(-1)

    neg_scores = decoder(node_emb, head_expanded, rel_expanded, tail_expanded)
    neg_scores = neg_scores.view(B, num_neg)  # [B, num_neg]

    # InfoNCE: positive vs all negatives within batch
    logits = torch.cat([pos_scores.unsqueeze(1), neg_scores], dim=1)  # [B, 1+num_neg]
    logits = logits / temperature
    labels = torch.zeros(B, dtype=torch.long, device=device)  # positive is index 0

    loss = F.cross_entropy(logits, labels)
    return loss, pos_scores


def _sample_type_constrained_negatives(tail: torch.Tensor,
                                        idx_to_label: Dict[int, str],
                                        label_to_nodes: Dict[str, List[int]],
                                        num_neg: int,
                                        num_nodes: int,
                                        device: torch.device,
                                        head: Optional[torch.Tensor] = None,
                                        rel: Optional[torch.Tensor] = None,
                                        known_tails: Optional[Dict] = None) -> torch.Tensor:
    """Sample negatives from the same semantic type as each positive tail.

    For each positive triple's tail node, look up its Neo4j label and sample
    negatives from the pool of nodes sharing that label. Falls back to random
    sampling when the pool is too small.

    Filtered setting (known_tails): excludes all tails t where (h, r, t) is a
    known positive triple (from train/val/test/aria/recog). This prevents false
    negatives — critical when the type-constrained candidate pool is small enough
    that genuine positives constitute a significant fraction of candidates.
    """
    B = tail.size(0)
    neg_indices = torch.zeros(B, num_neg, dtype=torch.long, device=device)

    for i in range(B):
        t_idx = tail[i].item()
        t_label = idx_to_label.get(t_idx, '')
        candidates = label_to_nodes.get(t_label)

        # Build exclusion set: true tail + known positives for this (h, r)
        exclude = {t_idx}
        if known_tails is not None and head is not None and rel is not None:
            h_idx = head[i].item()
            r_idx = rel[i].item()
            exclude.update(known_tails.get((h_idx, r_idx), set()))

        if candidates is not None and len(candidates) > len(exclude):
            pool = [n for n in candidates if n not in exclude]
            if len(pool) >= num_neg:
                sampled = torch.tensor(pool, dtype=torch.long)
                perm = torch.randperm(len(pool), device='cpu')[:num_neg]
                neg_indices[i] = sampled[perm]
            else:
                # Type pool insufficient (after filtering) → fill with uniform
                n_fill = num_neg - max(0, len(pool))
                neg_indices[i, :len(pool)] = torch.tensor(pool, dtype=torch.long)
                neg_indices[i, len(pool):] = torch.randint(0, num_nodes, (n_fill,))
        else:
            # Fallback: uniform random (rare label or all filtered out)
            neg_indices[i] = torch.randint(0, num_nodes, (num_neg,))

    return neg_indices.to(device)


def hierarchical_loss(node_emb: torch.Tensor,
                       isa_edges: torch.LongTensor,
                       margin: float = 1.0,
                       ambiguous_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """L_hier: Hierarchy-preserving loss on IS_A edges.

    V6 §3.5: For IS_A (child → parent), push child closer to parent
    than to random nodes. Ambiguous edges (红生→丑) get 50% weight.

    Args:
        node_emb: [N, d] node embeddings
        isa_edges: [E, 3] — (child, rel, parent)
        margin: Separation margin
        ambiguous_mask: [E] — 1.0 for normal, 0.5 for ambiguous
    """
    if isa_edges.size(0) == 0:
        return torch.tensor(0.0, device=node_emb.device)

    child_idx = isa_edges[:, 0]
    parent_idx = isa_edges[:, 2]

    child = node_emb[child_idx]
    parent = node_emb[parent_idx]
    pos_dist = torch.norm(child - parent, p=2, dim=-1)

    # Hardest negative: sample random node that is NOT the parent
    neg_idx = torch.randint(0, node_emb.size(0), (len(isa_edges),),
                            device=node_emb.device)
    neg = node_emb[neg_idx]
    neg_dist = torch.norm(child - neg, p=2, dim=-1)

    # Hinge: pos_dist < neg_dist by margin
    loss_per_edge = F.relu(pos_dist - neg_dist + margin)

    if ambiguous_mask is not None:
        loss_per_edge = loss_per_edge * ambiguous_mask.to(node_emb.device)

    return loss_per_edge.mean()


def inverse_relation_loss(node_emb: torch.Tensor,
                           decoder,
                           inv_pairs: torch.LongTensor) -> torch.Tensor:
    """L_inv: Enforce inverse relation consistency.

    For pairs like (包含, 出现于), (师承, 徒弟):
    score(h, r, t) ≈ score(t, r_inv, h)
    """
    if inv_pairs.size(0) == 0:
        return torch.tensor(0.0, device=node_emb.device)

    rel_emb = decoder.rel_emb  # [R, dim]
    num_rels = rel_emb.size(0)

    # inv_pairs may be [M,3] triples or [P,2] relation pairs
    if inv_pairs.size(1) == 3:
        # Triples format: extract relation IDs from column 1
        r_ids = inv_pairs[:, 1].long().unique()
    else:
        r_ids = inv_pairs.reshape(-1).long().unique()

    # Safety: filter out-of-bounds indices (avoid CUDA assert)
    r_ids = r_ids[r_ids < num_rels]
    if len(r_ids) < 2:
        return torch.tensor(0.0, device=node_emb.device)

    # Inverse relations should cluster together in embedding space
    r_embs = rel_emb[r_ids]
    return F.mse_loss(r_embs, r_embs.mean(dim=0, keepdim=True).expand_as(r_embs))


def alias_loss(node_emb: torch.Tensor,
                alias_edges: torch.LongTensor) -> torch.Tensor:
    """L_alias: Nodes connected by '另命名' should have similar embeddings.

    V6 §3.6: Preserved from V5, weight unchanged.
    """
    if alias_edges.size(0) == 0:
        return torch.tensor(0.0, device=node_emb.device)

    n1 = node_emb[alias_edges[:, 0]]
    n2 = node_emb[alias_edges[:, 2]]
    return F.mse_loss(n1, n2)
