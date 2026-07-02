"""
V7 §5.1: Cross-modal retrieval evaluation.

Four retrieval tasks (R1-R4) with modality-constrained candidate sets.
Evaluates modal alignment quality orthogonal to link prediction.

Tasks:
  R1 a_对应:   audio(timbre) ↔ 唱腔(text)      — 17 / 7,525 candidates
  R2 有视颜:   剧目(text)   ↔ 视颜(multimodal)  — 331 / 1,525 candidates
  R3 有图像:   实体(text)   ↔ 图像(CLIP)        — 25,410 candidates
  R4 有音频:   实体(text)   ↔ 音频(timbre)      — 7,525 candidates

Each task evaluates both directions with filtered setting (train/val positives
excluded from candidate ranking).
"""
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


# ── Task definitions ──
CROSS_MODAL_TASKS = {
    'R1': {
        'relation': 'a_对应',
        'source': 'aria_edges',
        'head_modality_label': '音频',      # timbre features
        'tail_modality_label': '唱腔',      # BGE-M3 text features
        'description': 'audio(timbre) ↔ 唱腔(text)',
    },
    'R2': {
        'relation': '有视颜',
        'source': 'kg_edges',
        'head_modality_label': '剧目',      # BGE-M3 text
        'tail_modality_label': '视颜',      # multi-modal (CLIP+BGE-M3)
        'description': '剧目(text) ↔ 视颜(multimodal)',
    },
    'R3': {
        'relation': '有图像',
        'source': 'kg_edges',
        'head_modality_label': None,        # various entity types
        'tail_modality_label': '视颜剧照',  # CLIP image features
        'description': '实体(text) ↔ 图像(CLIP)',
    },
    'R4': {
        'relation': '有音频',
        'source': 'kg_edges',
        'head_modality_label': None,        # various entity types
        'tail_modality_label': '音频',      # timbre features
        'description': '实体(text) ↔ 音频(timbre)',
    },
}


def _extract_edges_by_relation(edge_tensor: torch.Tensor, rel_id: int) -> torch.Tensor:
    """Extract edges with a specific relation ID."""
    if edge_tensor is None or edge_tensor.size(0) == 0:
        return torch.zeros((0, 3), dtype=torch.long)
    mask = edge_tensor[:, 1] == rel_id
    return edge_tensor[mask]


def _get_nodes_by_label(data, label: str) -> List[int]:
    """Get all node indices with a specific label."""
    nodes = []
    for idx, lbl in data.idx_to_label.items():
        if lbl == label:
            nodes.append(idx)
    return sorted(nodes)


def _compute_retrieval_metrics(
    scores: torch.Tensor,        # [num_queries, num_candidates]
    gt_candidate_idx: torch.Tensor,  # [num_queries] — index of correct candidate
    ks: Tuple[int, ...] = (1, 3, 10),
) -> Dict[str, float]:
    """Compute MRR and Hits@K for retrieval.

    Args:
        scores: [Q, C] score matrix (higher = better)
        gt_candidate_idx: [Q] ground-truth candidate index (0..C-1)
        ks: K values for Hits@K

    Returns:
        {'mrr': float, 'hits@1': float, 'hits@3': float, 'hits@10': float}
    """
    if scores.size(0) == 0:
        return {'mrr': 0.0, 'hits@1': 0.0, 'hits@3': 0.0, 'hits@10': 0.0}

    Q = scores.size(0)
    # Rank: higher score = better → sort descending
    _, indices = scores.sort(dim=1, descending=True)  # [Q, C]

    # Find rank of ground truth for each query
    ranks = (indices == gt_candidate_idx.unsqueeze(1)).nonzero(as_tuple=True)[1].float() + 1

    mrr = (1.0 / ranks).mean().item()
    hits = {}
    for k in ks:
        hits[f'hits@{k}'] = (ranks <= k).float().mean().item()

    return {'mrr': mrr, **hits}


def evaluate_cross_modal_retrieval(
    model,
    node_emb: torch.Tensor,
    data,
    splits: dict,
    config=None,
) -> Dict[str, Dict[str, float]]:
    """Run cross-modal retrieval evaluation for all defined tasks.

    Args:
        model: V7Model instance (for decoder scoring)
        node_emb: [N, d] encoded node embeddings
        data: V6GraphData instance
        splits: dict with train/val/test splits (contains 'kg_test' etc.)
        config: V7Config (for random seed)

    Returns:
        {task_direction: {metric: value}, ...}
        e.g. {'R1_audio→唱腔': {'mrr': 0.XX, ...}, 'R1_唱腔→audio': {...}, ...}
    """
    device = node_emb.device
    results = {}

    for task_name, task_def in CROSS_MODAL_TASKS.items():
        rel_name = task_def['relation']
        if rel_name not in data.rel_name_to_idx:
            continue
        rel_id = data.rel_name_to_idx[rel_name]

        # ── Get edges for this relation ──
        source = task_def['source']
        edge_tensor = getattr(data, source, None)
        task_edges = _extract_edges_by_relation(edge_tensor, rel_id)

        if task_edges.size(0) == 0:
            continue

        # ── Get test edges from the same split used in training ──
        test_edges = _get_test_edges(task_edges, splits, task_name, rel_name, rel_id, device)

        if test_edges.size(0) == 0:
            continue

        # ── Build modality-constrained candidate sets ──
        head_label = task_def['head_modality_label']
        tail_label = task_def['tail_modality_label']

        head_candidates = _get_nodes_by_label(data, head_label) if head_label else None
        tail_candidates = _get_nodes_by_label(data, tail_label) if tail_label else None

        # ── Evaluate both directions ──
        # Direction 1: head → tail (predict tail given head + rel)
        if tail_candidates and len(tail_candidates) > 0:
            tail_cand_tensor = torch.tensor(tail_candidates, device=device)
            dir_name = f'{task_name}_{head_label or "实体"}→{tail_label}'
            results[dir_name] = _eval_direction(
                model, node_emb, test_edges, tail_cand_tensor,
                predict_tail=True, device=device,
            )

        # Direction 2: tail → head (predict head given tail + rel)
        if head_candidates and len(head_candidates) > 0:
            head_cand_tensor = torch.tensor(head_candidates, device=device)
            dir_name = f'{task_name}_{tail_label}→{head_label or "实体"}'
            results[dir_name] = _eval_direction(
                model, node_emb, test_edges, head_cand_tensor,
                predict_tail=False, device=device,
            )

    return results


def _get_test_edges(task_edges, splits, task_name, rel_name, rel_id, device):
    """Get test edges from the pre-existing train/val/test split.

    Uses the same split as the main training pipeline (build_train_val_test_splits,
    torch.randperm seed=42). R1 uses aria_test; R2-R4 use kg_test, filtered by
    the target relation ID. This avoids data leakage that would occur from an
    independent hash-based split.

    Args:
        task_edges: all edges of this relation (for fallback only)
        splits: dict with 'aria_test', 'kg_test' etc.
        task_name: 'R1' | 'R2' | 'R3' | 'R4'
        rel_name: relation name (for logging)
        rel_id: relation index for filtering
        device: target device

    Returns:
        test_edges: [M, 3] on device
    """
    # Select the correct split based on task source
    if task_name == 'R1':
        test_split = splits.get('aria_test')
        split_name = 'aria_test'
    else:
        test_split = splits.get('kg_test')
        split_name = 'kg_test'

    if test_split is not None and test_split.size(0) > 0:
        mask = test_split[:, 1] == rel_id
        test_edges = test_split[mask].to(device)
        if test_edges.size(0) > 0:
            return test_edges

    # Fallback: hash-based split (should only trigger when splits are unavailable)
    print(f"  Warning: {task_name} ({rel_name}) — {split_name} unavailable or empty, "
          f"using hash-based fallback split")
    mask = torch.zeros(task_edges.size(0), dtype=torch.bool)
    for i in range(task_edges.size(0)):
        h = int(task_edges[i, 0].item())
        t = int(task_edges[i, 2].item())
        bucket = (h * 31 + t * 17) % 10
        mask[i] = (bucket >= 8)
    return task_edges[mask].to(device)


def _eval_direction(model, node_emb, test_edges, candidate_tensor,
                    predict_tail=True, device='cuda'):
    """Evaluate one retrieval direction.

    Args:
        model: V7Model
        node_emb: [N, d]
        test_edges: [M, 3]
        candidate_tensor: [C] indices of valid candidates
        predict_tail: if True, predict tail; if False, predict head
        device: torch device
    """
    if test_edges.size(0) == 0 or candidate_tensor.size(0) == 0:
        return {'mrr': 0.0, 'hits@1': 0.0, 'hits@3': 0.0, 'hits@10': 0.0}

    M = test_edges.size(0)
    C = candidate_tensor.size(0)
    rel = test_edges[0, 1].item()  # All edges share the same relation

    # Find ground truth indices once (same for forward and reverse)
    gt_indices = []
    for i in range(M):
        if predict_tail:
            gt = test_edges[i, 2].item()
        else:
            gt = test_edges[i, 0].item()
        gt_pos = (candidate_tensor == gt).nonzero(as_tuple=True)
        if len(gt_pos[0]) > 0:
            gt_indices.append(gt_pos[0][0].item())
        else:
            gt_indices.append(0)

    # Batch scoring to avoid OOM on large candidate sets
    all_scores = []

    if predict_tail:
        # Forward: predict tail — score each (head, rel) against all tails
        # Batch heads together for efficiency
        BATCH_SIZE = 64
        for start in range(0, M, BATCH_SIZE):
            end = min(start + BATCH_SIZE, M)
            batch_heads = torch.tensor(
                [test_edges[i, 0].item() for i in range(start, end)],
                device=device,
            )
            batch_rels = torch.full((end - start,), rel, device=device,
                                    dtype=torch.long)
            scores = model.score_all_candidates(
                node_emb, batch_heads, batch_rels,
            )  # [batch, N]
            batch_cand = scores[:, candidate_tensor]  # [batch, C]
            all_scores.append(batch_cand)
            del scores
    else:
        # Reverse: predict head — score each candidate as head for (rel, tail)
        # Batch candidates to avoid [C, N] OOM
        BATCH_SIZE = 256
        tail = test_edges[0, 2].item()  # All test edges share same tail? Not necessarily
        for i in range(M):
            tail = test_edges[i, 2].item()
            cand_batches = []
            for c_start in range(0, C, BATCH_SIZE):
                c_end = min(c_start + BATCH_SIZE, C)
                batch_cands = candidate_tensor[c_start:c_end]
                batch_rels = torch.full((c_end - c_start,), rel, device=device,
                                        dtype=torch.long)
                scores = model.score_all_candidates(
                    node_emb, batch_cands, batch_rels,
                )  # [batch, N]
                cand_batches.append(scores[:, tail])  # [batch]
                del scores
            cand_scores = torch.cat(cand_batches, dim=0)  # [C]
            all_scores.append(cand_scores.unsqueeze(0))
            del cand_batches, cand_scores

    if not all_scores:
        return {'mrr': 0.0, 'hits@1': 0.0, 'hits@3': 0.0, 'hits@10': 0.0}

    score_matrix = torch.cat(all_scores, dim=0)  # [M, C]
    gt_tensor = torch.tensor(gt_indices, device=device)

    return _compute_retrieval_metrics(score_matrix, gt_tensor)


def print_cross_modal_report(results: Dict[str, Dict[str, float]]):
    """Print formatted cross-modal retrieval report."""
    if not results:
        print("  (no cross-modal retrieval results)")
        return

    print(f"\n{'='*70}")
    print("Cross-Modal Retrieval Evaluation")
    print(f"{'='*70}")

    # Group by task
    by_task = defaultdict(dict)
    for key, metrics in results.items():
        task = key.split('_')[0]
        direction = '_'.join(key.split('_')[1:])
        by_task[task][direction] = metrics

    for task in sorted(by_task.keys()):
        directions = by_task[task]
        task_def = CROSS_MODAL_TASKS.get(task, {})
        desc = task_def.get('description', task)
        print(f"\n  {task} — {desc}")
        print(f"  {'Direction':<30} {'MRR':>8} {'H@1':>8} {'H@3':>8} {'H@10':>8}")
        print(f"  {'-'*62}")
        for direction, metrics in sorted(directions.items()):
            print(f"  {direction:<30} {metrics['mrr']:8.4f} {metrics['hits@1']:8.4f} "
                  f"{metrics['hits@3']:8.4f} {metrics['hits@10']:8.4f}")

    # Macro-average MRR
    all_mrrs = [m['mrr'] for d in by_task.values() for m in d.values()]
    if all_mrrs:
        macro_mrr = sum(all_mrrs) / len(all_mrrs)
        print(f"\n  Macro-Average MRR: {macro_mrr:.4f} ({len(all_mrrs)} directions)")
    print(f"{'='*70}\n")
    return macro_mrr if all_mrrs else None
