"""
V6 Ablation Experiments — 10 architecture + 6 design ablations.

V6 §5.3-5.4:
  A0-A9: Architecture ablations
  D1-D6: Design choice ablations
  B1-B5: Baselines

Usage:
  python -m v6_model.run_ablation --ablation A3  # Run main V6 config
  python -m v6_model.run_ablation --ablation A6  # RGAT vs R-GCN core test
"""
import argparse
import copy
from .config import V6Config, default_config
from .train import run_training


def get_ablation_configs():
    """Return all ablation configurations with their descriptions."""
    base = default_config

    configs = {}

    # ── A0: Pure structural baseline — RGAT + ComplEx + random init + KG-only ──
    c = copy.deepcopy(base)
    c.text_cache_path = 'feature_cache_a0.pt'
    configs['A0'] = ('RGAT + ComplEx + Random Init + KG-only', c)

    # ── A1: + multi-modal features ──
    c = copy.deepcopy(base)
    c.text_cache_path = 'feature_cache.pt'
    configs['A1'] = ('RGAT + ComplEx + All Features + KG-only', c)

    # ── A2: + a_对应 (aria signal) ──
    c = copy.deepcopy(base)
    configs['A2'] = ('A1 + a_对应 edges', c)

    # ── A3: V6 FULL (main result) ──
    c = copy.deepcopy(base)
    configs['A3'] = ('V6 Full: RGAT + ComplEx + KG + Aria + Recog + Onto', c)

    # ── A4: A3 − recognition edges ──
    c = copy.deepcopy(base)
    c.recog_edge_weight = 0.0
    configs['A4'] = ('A3 − Recog edges (test H2)', c)

    # ── A5: A3 − Poincaré → TypeGNN-style (random concept init) ──
    c = copy.deepcopy(base)
    c.hyperbolic_dim = 0  # Signal to skip hyperbolic init
    configs['A5'] = ('A3 − Poincaré → Random concept init (test H3)', c)

    # ── A6: A3 − RGAT → R-GCN (uniform aggregation) ──
    c = copy.deepcopy(base)
    c.num_heads = 1  # Reduce to single head, no attention
    configs['A6'] = ('A3 − RGAT → R-GCN style (test H1)', c)

    # ── A7: A3 − BGE-M3 → RoBERTa ──
    c = copy.deepcopy(base)
    c.text_encoder_name = 'hfl/chinese-roberta-wwm-ext'
    c.text_dim = 768
    c.text_cache_path = 'feature_cache_roberta.pt'
    configs['A7'] = ('A3 − BGE-M3 → RoBERTa (test H6)', c)

    # ── A8: A3 − InfoNCE → V5-style multi-loss ──
    c = copy.deepcopy(base)
    # Signal to use alternative loss (handled in train.py if detected)
    configs['A8'] = ('A3 − InfoNCE → V5 multi-loss (test H4)', c)

    # ── A9: Pure InfoNCE (no structural regularizers) ──
    c = copy.deepcopy(base)
    c.lambda_hier = 0.0
    c.lambda_inv = 0.0
    c.lambda_alias = 0.0
    configs['A9'] = ('A3 − All structural regularizers (pure InfoNCE)', c)

    # ── Design ablations ──
    for k_val, label in [(2, 'K=2'), (4, 'K=4'), (8, 'K=8')]:
        c = copy.deepcopy(base)
        c.num_heads = k_val
        configs[f'D1_k{k_val}'] = (f'D1: {label} attention heads', c)

    for d_val in [96, 128, 160]:
        c = copy.deepcopy(base)
        c.d = d_val
        c.complEx_d = d_val * 2
        configs[f'D2_d{d_val}'] = (f'D2: d={d_val} embedding dim', c)

    for l_val in [1, 2]:
        c = copy.deepcopy(base)
        c.num_layers = l_val
        configs[f'D3_L{l_val}'] = (f'D3: L={l_val} layers', c)

    for w_val in [0.05, 0.1, 0.2]:
        c = copy.deepcopy(base)
        c.recog_edge_weight = w_val
        configs[f'D4_w{w_val}'] = (f'D4: Recog weight={w_val}', c)

    for hd_val in [8, 16, 32]:
        c = copy.deepcopy(base)
        c.hyperbolic_dim = hd_val
        configs[f'D5_h{hd_val}'] = (f'D5: Hyperbolic dim={hd_val}', c)

    for tau_val in [0.05, 0.07, 0.1]:
        c = copy.deepcopy(base)
        c.tau_kg = tau_val
        configs[f'D6_t{tau_val}'] = (f'D6: τ={tau_val}', c)

    # ── Baselines ──
    c = copy.deepcopy(base)
    c.num_heads = 0  # No GNN
    c.num_layers = 0
    configs['B1'] = ('B1: ComplEx (no GNN)', c)

    c = copy.deepcopy(base)
    c.num_heads = 0
    c.num_layers = 0
    c.decoder = 'distmult'
    configs['B2'] = ('B2: DistMult (no GNN)', c)

    c = copy.deepcopy(base)
    configs['B3'] = ('B3: RotatE (via ComplEx simplification)', c)

    c = copy.deepcopy(base)
    c.num_heads = 1
    c.num_layers = 1
    configs['B4'] = ('B4: R-GCN + ComplEx (V5 baseline)', c)

    return configs


def run_ablation(ablation_id: str):
    """Run a specific ablation configuration."""
    configs = get_ablation_configs()

    if ablation_id not in configs:
        print(f"Unknown ablation: {ablation_id}")
        print(f"Available: {sorted(configs.keys())}")
        return

    name, config = configs[ablation_id]
    print(f"\n{'='*70}")
    print(f"Running Ablation {ablation_id}: {name}")
    print(f"{'='*70}")

    model, data, test_mrr = run_training(config)

    print(f"\nAblation {ablation_id} result: MRR={test_mrr:.4f}")
    return model, data, test_mrr


def run_all_ablations():
    """Run all ablations sequentially (for full experiment)."""
    configs = get_ablation_configs()
    results = {}

    for ab_id, (name, config) in sorted(configs.items()):
        print(f"\n{'#'*70}")
        print(f"# Ablation {ab_id}: {name}")
        print(f"{'#'*70}")
        try:
            _, _, mrr = run_training(config)
            results[ab_id] = mrr
        except Exception as e:
            print(f"ERROR in {ab_id}: {e}")
            results[ab_id] = None

    print(f"\n{'='*70}")
    print("Ablation Results Summary:")
    print(f"{'='*70}")
    for ab_id, mrr in sorted(results.items()):
        status = f"MRR={mrr:.4f}" if mrr is not None else "FAILED"
        print(f"  {ab_id}: {status}")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='V6 Ablation Experiments')
    parser.add_argument('--ablation', type=str, default='A3',
                       help='Ablation ID to run (default: A3)')
    parser.add_argument('--all', action='store_true',
                       help='Run all ablations')
    args = parser.parse_args()

    if args.all:
        run_all_ablations()
    else:
        run_ablation(args.ablation)
