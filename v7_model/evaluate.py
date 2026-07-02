"""
V7 evaluation wrapper — extends V6 evaluate for dual-decoder support.

V6's evaluate_link_prediction internally uses model.decoder and
model.score_all_candidates without decoder_type dispatch. This wrapper
accepts an explicit decoder callable so RotatE can be evaluated.
"""
import torch
from typing import Tuple, List
from v6_model.evaluate import evaluate_link_prediction


def evaluate_with_decoder(model, node_emb, test_triples, num_nodes,
                           decoder, score_all_fn,
                           ks: Tuple[int, ...] = (1, 3, 10)) -> Tuple[float, List[float]]:
    """Evaluate link prediction with an explicit decoder.

    Allows evaluating RotatE decoder2 in addition to the default ComplEx.

    Args:
        model: V7Model instance
        node_emb: [N, dim] node embeddings in the decoder's space
        test_triples: [M, 3]
        num_nodes: total node count
        decoder: callable (node_emb, head, rel, tail) → [B] scores
        score_all_fn: callable (node_emb, head, rel) → [B, N] scores
        ks: K values for Hits@K

    Returns:
        (MRR, [Hits@k1, Hits@k3, Hits@k10])
    """
    if test_triples.size(0) == 0:
        return 0.0, [0.0] * len(ks)

    device = node_emb.device
    test_triples = test_triples.to(device)
    M = test_triples.size(0)

    all_ranks_tail = []
    all_ranks_head = []

    batch_size = 64

    for start in range(0, M, batch_size):
        end = min(start + batch_size, M)
        batch = test_triples[start:end]

        head = batch[:, 0]
        rel = batch[:, 1]
        tail = batch[:, 2]

        # Tail prediction: score (h, r, *)
        scores_tail = score_all_fn(node_emb, head, rel)  # [B, N]

        for i in range(batch.size(0)):
            scores_tail[i, tail[i]] = float('-inf')

        true_scores_tail = decoder(node_emb, head, rel, tail)
        ranks_tail = (scores_tail > true_scores_tail.unsqueeze(1)).sum(dim=1).float() + 1
        all_ranks_tail.extend(ranks_tail.cpu().tolist())

        # Head prediction: score (*, r, t)
        scores_head = score_all_fn(node_emb, tail, rel)  # [B, N]

        for i in range(batch.size(0)):
            scores_head[i, head[i]] = float('-inf')

        true_scores_head = true_scores_tail
        ranks_head = (scores_head > true_scores_head.unsqueeze(1)).sum(dim=1).float() + 1
        all_ranks_head.extend(ranks_head.cpu().tolist())

    all_ranks = all_ranks_tail + all_ranks_head
    ranks_tensor = torch.tensor(all_ranks, dtype=torch.float)

    mrr = (1.0 / ranks_tensor).mean().item()
    hits = [(ranks_tensor <= k).float().mean().item() for k in ks]

    return mrr, hits
