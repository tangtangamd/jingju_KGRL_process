"""
V7 loss extensions: attention entropy regularization + cross-modal InfoNCE.

New in V7:
  - attention_entropy_loss: prevents RGAT attention collapse (§4.1)
  - compute_cross_modal_infonce: InfoNCE with per-modality temperature
    (Used with tau_aria for a_对应 cross-modal pairs; tau_recog removed in V7)
"""
import torch
import torch.nn.functional as F


def attention_entropy_loss(attn_weights_list, epsilon: float = 1e-8) -> torch.Tensor:
    """Entropy regularization on RGAT attention distributions.

    Encourages attention to stay dispersed rather than collapsing to
    a single neighbor. Applied in Stage 2+ where multi-source signals
    could otherwise cause attention concentration.

    Args:
        attn_weights_list: list of attention weight tensors, each [E, K]
                           (E edges, K heads), already softmax-normalized
        epsilon: numerical stability

    Returns:
        Scalar loss (negative of mean entropy → minimized = higher entropy)
    """
    if not attn_weights_list:
        return torch.tensor(0.0)

    entropies = []
    for attn in attn_weights_list:
        if attn is None or attn.numel() == 0:
            continue
        # entropy per attention head: -Σ α log(α)
        ent = -(attn * torch.log(attn + epsilon)).sum(dim=-1).mean()
        entropies.append(ent)

    if not entropies:
        return torch.tensor(0.0)

    # Negative mean entropy as loss (minimizing pushes entropy higher)
    return -torch.stack(entropies).mean()


def compute_cross_modal_infonce(node_emb, decoder, triples,
                                 num_neg, num_nodes,
                                 temperature=0.07):
    """InfoNCE for cross-modal positive pairs with explicit temperature.

    Used with tau_aria for a_对应 (audio↔vocal) cross-modal pairs.
    V7: tau_recog removed along with L_recog (§3.4).
    """
    B = triples.size(0)
    device = node_emb.device

    head = triples[:, 0]
    rel = triples[:, 1]
    tail = triples[:, 2]

    pos_scores = decoder(node_emb, head, rel, tail)

    neg_indices = torch.randint(0, num_nodes, (B, num_neg), device=device)

    head_expanded = head.unsqueeze(1).expand(-1, num_neg).reshape(-1)
    rel_expanded = rel.unsqueeze(1).expand(-1, num_neg).reshape(-1)
    tail_expanded = neg_indices.reshape(-1)

    neg_scores = decoder(node_emb, head_expanded, rel_expanded, tail_expanded)
    neg_scores = neg_scores.view(B, num_neg)

    logits = torch.cat([pos_scores.unsqueeze(1), neg_scores], dim=1)
    logits = logits / temperature
    labels = torch.zeros(B, dtype=torch.long, device=device)

    loss = F.cross_entropy(logits, labels)
    return loss, pos_scores
