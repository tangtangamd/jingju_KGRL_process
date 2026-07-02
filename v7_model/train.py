"""
V7 Training Pipeline — extends V6 3-stage progressive training.

V7 changes (vs V6):
  - rdf_type scatter_mean aggregation (non-parametric TBox-ABox bridge)
  - IS_INVERSE hard parameter sharing replaces L_inv (applied post-init)
  - Attention entropy regularization (Stage 2+, prevents attention collapse)
  - role_type embedding from virtual edge extraction
  - Type-constrained negative sampling (same-label negatives)
  - Cross-modal temperature differentiation (tau_aria)
  - L_recog removed (inconsistent with virtual edge separation)
  - MultiStepLR removed (curriculum stages provide sufficient scheduling)
  - ComplEx-only decoder (RotatE removed — incompatible with InfoNCE loss)

Stage 0: Poincaré pre-training + BGE-M3 + rdf_type edge construction
Stage 1 (Epoch 1-80):   ComplEx InfoNCE (KG edges only)
Stage 2 (Epoch 81-200):  +aria (tau_aria) + L_hier + L_attn
Stage 3 (Epoch 201-300): +L_alias
"""
import os
import torch
from collections import defaultdict
from torch.optim import AdamW

from v6_model.data_loader import (
    load_graph_from_neo4j,
    load_milvus_vectors,
    load_graph_data,
    save_graph_data,
    build_initial_features,
    build_train_val_test_splits,
)
from v6_model.hyperbolic import train_poincare_embeddings
from v6_model.text_encoder import encode_texts_with_bge_m3
from v6_model.models.rgat import edges_to_coo
from v6_model.losses import (
    compute_kg_infonce,
    hierarchical_loss,
    alias_loss,
)
from v6_model.evaluate import evaluate_link_prediction

from .config import V7Config, default_config
from .data_loader import (
    classify_virtual_edges, extract_role_types,
    add_rdf_type_to_gnn, identify_inverse_pairs,
    build_role_type_class_mapping,
)
from .losses import attention_entropy_loss
from .models.v7_model import V7Model
from .scene_clustering import build_video_multimodal_features
from .cross_modal_eval import evaluate_cross_modal_retrieval, print_cross_modal_report


def run_training(config: V7Config = None):
    """Main V7 training entry point with dual-decoder + attention regularization."""
    if config is None:
        config = default_config

    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    print(f"V7 Training — device: {device}")
    print(f"Config: d={config.d}, heads={config.num_heads}, bases={config.num_bases}, "
          f"layers={config.num_layers}, ComplEx-only, "
          f"rdf_type={config.use_rdf_type_edges}, inv_share={config.use_inverse_param_sharing}")
    print(f"  patience={config.patience}, warmup={config.warmup_epochs}, "
          f"attn_lambda={config.lambda_attn}")

    # ═══════════════════════════════════════════════
    # Stage 0: Data Loading & Pre-training
    # ═══════════════════════════════════════════════
    data_dir = config.data_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exported_dir = os.path.join(data_dir, config.exported_data_dir)

    saved_path = os.path.join(data_dir, 'graph_export')
    if os.path.exists(os.path.join(saved_path, 'graph_data.pt')):
        print("\n" + "=" * 60)
        print("Stage 0a: Loading graph from exported files")
        print("=" * 60)
        data = load_graph_data(saved_path)
        data = load_milvus_vectors(exported_dir, data)
    else:
        print("\n" + "=" * 60)
        print("Stage 0a: Loading graph from Neo4j")
        print("=" * 60)
        data = load_graph_from_neo4j(config.neo4j_uri, config.neo4j_user, config.neo4j_pass)
        data = load_milvus_vectors(exported_dir, data)
        print("\nExporting graph data for remote transfer...")
        save_graph_data(data, saved_path)

    # ── V7: Classify virtual edges (separate AI recognition from real KG) ──
    print("\n" + "=" * 60)
    print("Stage 0a+: V7 — Virtual edge classification")
    print("=" * 60)
    data = classify_virtual_edges(data)

    # ── V7: Extract role_type attributes from virtual edges ──
    print("\n" + "=" * 60)
    print("Stage 0a+: V7 — Role type extraction")
    print("=" * 60)
    data = extract_role_types(data)

    # ── V7: Build role_type → 行当 Class node mapping (§3.1 scatter_mean) ──
    role_type_to_class = build_role_type_class_mapping(data)

    # ── V7: Add rdf_type edges BEFORE model creation (updates num_relations) ──
    if config.use_rdf_type_edges:
        print("\n" + "=" * 60)
        print("Stage 0a+: V7 — Building rdf_type edges")
        print("=" * 60)
        data = add_rdf_type_to_gnn(data, config)

    # ── V7: Identify inverse relation pairs for IS_INVERSE sharing ──
    if config.use_inverse_param_sharing:
        data = identify_inverse_pairs(data, config.inverse_rel_pairs)

    print("\n" + data.summary())

    # Stage 0b: Poincaré pre-training
    print("\n" + "=" * 60)
    print("Stage 0b: Poincaré hyperbolic pre-training on IS_A hierarchy")
    print("=" * 60)

    if data.onto_edges.size(0) > 0:
        isa_rel_idx = data.rel_name_to_idx.get('IS_A', None)
        if isa_rel_idx is not None:
            isa_mask = data.onto_edges[:, 1] == isa_rel_idx
            isa_edges = data.onto_edges[isa_mask]

            concept_set = set(data.concept_nodes)
            concept_list = sorted(concept_set)
            concept_to_local = {c: i for i, c in enumerate(concept_list)}

            local_edges = []
            for h, r, t in isa_edges.tolist():
                if h in concept_to_local and t in concept_to_local:
                    local_edges.append([concept_to_local[h], r, concept_to_local[t]])

            if local_edges:
                local_edges_t = torch.tensor(local_edges, dtype=torch.long)
                hyperbolic_emb = train_poincare_embeddings(
                    local_edges_t, len(concept_list), config.hyperbolic_dim
                )
                print(f"Poincaré embeddings trained: {hyperbolic_emb.shape}")
            else:
                hyperbolic_emb = None
                print("No valid IS_A edges for concept nodes.")
        else:
            hyperbolic_emb = None
    else:
        hyperbolic_emb = None

    # Stage 0c: BGE-M3 text encoding
    print("\n" + "=" * 60)
    print("Stage 0c: BGE-M3 text encoding")
    print("=" * 60)

    cache_path = os.path.join(data_dir, config.text_cache_path)
    text_features = encode_texts_with_bge_m3(
        data.node_text_attrs,
        cache_path=cache_path,
        model_name=config.text_encoder_name,
        device=str(device),
    )

    # ── V7: Build scene-clustered video multi-modal features (§1.3) ──
    print("\n" + "=" * 60)
    print("Stage 0c+: V7 — Scene clustering for video nodes")
    print("=" * 60)
    video_multimodal_features = build_video_multimodal_features(
        data, text_features=text_features,
    )

    # ── Build initial features ──
    initial_features = build_initial_features(data, config.d)

    # ── Train/val/test split ──
    print("\nSplitting data...")
    splits = build_train_val_test_splits(data)

    # ═══════════════════════════════════════════════
    # Build model
    # ═══════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Building V7 Model")
    print("=" * 60)

    concept_indices = torch.tensor(data.concept_nodes, dtype=torch.long)

    model = V7Model(
        num_nodes=data.num_nodes,
        num_relations=data.num_relations,
        d=config.d,
        num_heads=config.num_heads,
        num_bases=config.num_bases,
        num_layers=config.num_layers,
        dropout=config.dropout,
        decoder_type=config.decoder,
        concept_node_indices=concept_indices,
        hyperbolic_dim=config.hyperbolic_dim,
        text_dim=config.text_dim,
        timbre_dim=config.timbre_dim,
        image_dim=config.image_dim,
        # V7-specific kwargs (ComplEx-only, no RotatE)
        use_decoder2=False,
        inverse_rel_pairs=data.inverse_rel_pairs if hasattr(data, 'inverse_rel_pairs') else [],
        use_inverse_param_sharing=config.use_inverse_param_sharing,
        rel_name_to_idx=data.rel_name_to_idx,
        num_role_types=data.num_role_types,
    ).to(device)

    # Initialize with features
    model._init_with_features(
        initial_features.to(device),
        timbre_features=data.timbre_features.to(device) if data.timbre_features is not None else None,
        image_features=data.image_features.to(device) if data.image_features is not None else None,
        text_features=text_features.to(device) if text_features is not None else None,
        hyperbolic_emb=hyperbolic_emb.to(device) if hyperbolic_emb is not None else None,
        node_role_type_ids=data.node_role_type_id,
        video_multimodal_features=video_multimodal_features,
    )

    # ── V7: Apply IS_INVERSE parameter sharing (post-init, before training) ──
    if config.use_inverse_param_sharing:
        model.apply_inverse_sharing(data)

    # ── V7: Register role_type → 行当 Class mapping for scatter_mean (§3.1) ──
    model.set_role_type_mapping(data.node_role_type_id, role_type_to_class)

    # ── V7R4: Build (h,r)→{tails} filter for false-negative-free neg sampling ──
    # Standard filtered setting (Bordes et al. 2013): negative candidates that
    # form known positive triples with (h, r) are excluded. Critical for
    # type-constrained sampling where the small candidate pool amplifies
    # false-negative risk (e.g. 梅兰芳 may have genuinely acted in multiple 剧目).
    known_tails = defaultdict(set)
    edge_sources = [
        splits.get('kg_train'), splits.get('kg_val'), splits.get('kg_test'),
        getattr(data, 'aria_edges', None), getattr(data, 'recog_edges', None),
    ]
    for edges in edge_sources:
        if edges is not None and edges.size(0) > 0:
            for h, r, t in edges.cpu().tolist():
                known_tails[(int(h), int(r))].add(int(t))
    n_filter_entries = len(known_tails)
    n_filter_tails = sum(len(v) for v in known_tails.values())
    print(f"\nFiltered neg sampling: {n_filter_entries} (h,r) pairs → "
          f"{n_filter_tails} known tails excluded from candidates")

    # Move remaining data to device
    data = data.to(device)
    for k in splits:
        splits[k] = splits[k].to(device)

    # Prepare GNN edges (kg + onto + self-loops; rdf_type handled by scatter_mean)
    gnn_edge_index, gnn_edge_type = edges_to_coo(data.all_gnn_edges)
    gnn_edge_index = gnn_edge_index.to(device)
    gnn_edge_type = gnn_edge_type.to(device)

    # ── V7: Register rdf_type edges for scatter_mean aggregation ──
    if hasattr(data, 'rdf_type_edges') and data.rdf_type_edges.size(0) > 0:
        rdf_ei = data.rdf_type_edges.t().contiguous().to(device)  # [2, E]
        class_mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=device)
        class_mask[data.concept_nodes] = True
        model.set_rdf_edges(rdf_ei, class_mask)
        print(f"rdf_type scatter_mean: {rdf_ei.size(1)} edges → "
              f"{class_mask.sum().item()} Class nodes")

    # ── V7: Build label→nodes index for type-constrained negative sampling ──
    label_to_nodes = {}
    idx_to_label = data.idx_to_label
    for node_idx, label in idx_to_label.items():
        if label not in label_to_nodes:
            label_to_nodes[label] = []
        label_to_nodes[label].append(node_idx)
    n_labels_usable = sum(1 for v in label_to_nodes.values() if len(v) >= config.num_neg_samples + 1)
    print(f"\nType-constrained neg sampling: {n_labels_usable}/{len(label_to_nodes)} labels "
          f"with >= {config.num_neg_samples}+1 nodes")

    # ── Optimizer (V7: no MultiStepLR — curriculum stages provide scheduling) ──
    optimizer = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    # ── Training ──
    best_val_mrr = 0.0
    best_epoch = 0
    patience_counter = 0

    print(f"\n{'='*60}")
    print(f"Starting V7 3-stage training ({config.total_epochs} epochs, "
          f"batch_size={config.batch_size})")
    print(f"  Decoder: ComplEx only")
    print(f"  Early stopping patience: {config.patience}")
    print(f"  LR schedule: warmup {config.lr_warmup_epochs}ep → {config.lr}, then constant")
    print(f"  Neg sampling: {config.type_constrained_neg_ratio:.0%} type-constrained "
          f"+ {1-config.type_constrained_neg_ratio:.0%} uniform")
    print(f"  Temperature: tau_kg={config.tau_kg}")
    print(f"{'='*60}")

    for epoch in range(1, config.total_epochs + 1):
        model.train()
        epoch_loss = 0.0
        comp_losses = {'kg': 0.0, 'aria': 0.0, 'hier': 0.0, 'attn': 0.0, 'alias': 0.0}

        # ── LR warmup at training start (V7R4) ──
        if epoch <= config.lr_warmup_epochs:
            lr = config.lr * epoch / config.lr_warmup_epochs
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

        # Determine active loss components based on stage
        if epoch <= config.stage1_epochs:
            stage = 1
            use_aria = False
            use_hier = False
            use_attn = False
            use_alias = False
        elif epoch <= config.stage1_epochs + config.stage2_epochs:
            stage = 2
            use_aria = True
            use_hier = True
            use_attn = True
            use_alias = False
        else:
            stage = 3
            use_aria = True
            use_hier = True
            use_attn = True
            use_alias = True

        # ── Warmup factors: linear ramp at stage transitions ──
        warmup_dur = config.warmup_epochs
        if stage == 2:
            warmup_factor = min(1.0, (epoch - config.stage1_epochs) / warmup_dur)
        elif stage == 3:
            warmup_factor = min(1.0, (epoch - config.stage1_epochs - config.stage2_epochs) / warmup_dur)
        else:
            warmup_factor = 1.0

        # ── Shuffle and batch KG edges ──
        kg_train = splits['kg_train']
        perm = torch.randperm(kg_train.size(0), device=device)
        kg_train_shuffled = kg_train[perm]

        num_batches = max(1, kg_train.size(0) // config.batch_size)

        for batch_idx in range(num_batches):
            start = batch_idx * config.batch_size
            end = min(start + config.batch_size, kg_train.size(0))
            batch_triples = kg_train_shuffled[start:end]

            # ── Encode with V7 RGAT + rdf_type scatter_mean ──
            node_emb = model.encode(gnn_edge_index, gnn_edge_type, data.num_nodes)

            # ── KG InfoNCE (ComplEx decoder) ──
            kg_infonce_kwargs = dict(
                num_neg=config.num_neg_samples,
                num_nodes=data.num_nodes,
                temperature=config.tau_kg,
                idx_to_label=idx_to_label,
                label_to_nodes=label_to_nodes,
                type_constrained_ratio=config.type_constrained_neg_ratio,
                known_tails=known_tails,
            )
            kg_loss_val, _ = compute_kg_infonce(
                node_emb, model.decoder, batch_triples, **kg_infonce_kwargs)

            loss = config.kg_edge_weight * kg_loss_val
            comp_losses['kg'] += kg_loss_val.item()

            # ── Aria InfoNCE (Stage 2+, tau_aria) ──
            aria_loss_val = torch.tensor(0.0, device=device)
            if use_aria and splits['aria_train'].size(0) > 0:
                aria_batch = _sample_batch(splits['aria_train'], config.batch_size)
                aria_kwargs = dict(
                    num_neg=min(config.num_neg_samples, data.num_nodes - 1),
                    num_nodes=data.num_nodes,
                    temperature=config.tau_aria,
                    idx_to_label=idx_to_label,
                    label_to_nodes=label_to_nodes,
                    type_constrained_ratio=config.type_constrained_neg_ratio,
                    known_tails=known_tails,
                )
                aria_loss_val, _ = compute_kg_infonce(
                    node_emb, model.decoder, aria_batch, **aria_kwargs)
                loss = loss + config.aria_edge_weight * warmup_factor * aria_loss_val
                comp_losses['aria'] += aria_loss_val.item()

            # ── Hierarchy loss (Stage 2+) ──
            hier_loss_val = torch.tensor(0.0, device=device)
            if use_hier and data.onto_edges.size(0) > 0:
                hier_loss_val = hierarchical_loss(
                    node_emb[:, :config.d], data.onto_edges)
                loss = loss + config.lambda_hier * warmup_factor * hier_loss_val
                comp_losses['hier'] += hier_loss_val.item()

            # ── Attention entropy loss (Stage 2+, V7) ──
            attn_loss_val = torch.tensor(0.0, device=device)
            if use_attn:
                attn_weights = model.get_attn_weights()
                attn_loss_val = attention_entropy_loss(attn_weights)
                loss = loss + config.lambda_attn * warmup_factor * attn_loss_val
                comp_losses['attn'] += attn_loss_val.item()

            # ── Alias loss (Stage 3) ──
            alias_loss_val = torch.tensor(0.0, device=device)
            if use_alias and data.alias_edges.size(0) > 0:
                alias_loss_val = alias_loss(
                    node_emb[:, :config.d], data.alias_edges)
                loss = loss + config.lambda_alias * warmup_factor * alias_loss_val
                comp_losses['alias'] += alias_loss_val.item()

            # ── Backward ──
            optimizer.zero_grad()
            loss.backward()

            # V7: Log per-component gradient norms (detect gradient dominance)
            if config.log_grad_norms and batch_idx == 0:
                # Compute raw total norm before clipping to get clip coefficient
                raw_total = _compute_total_grad_norm(model.parameters())
                _log_grad_norms(model, epoch, stage,
                                clip_coeff=min(1.0, 1.0 / raw_total) if raw_total > 0 else 1.0)

            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)  # ↑1.0→10.0 diagnostic
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / max(num_batches, 1)

        # ── Validation ──
        if epoch % 2 == 0 or epoch == 1:  # diagnostic: validate every 2 epochs
            model.eval()
            with torch.no_grad():
                node_emb_eval = model.encode(gnn_edge_index, gnn_edge_type, data.num_nodes)
                val_mrr, val_hits = evaluate_link_prediction(
                    model, node_emb_eval, splits['kg_val'], data.num_nodes,
                    decoder_type=config.decoder,
                )

            # ── Per-component loss summary ──
            comp_str = ' '.join(f"{k}={comp_losses[k]/max(num_batches,1):.3f}"
                                for k in ['kg', 'aria', 'hier', 'attn', 'alias']
                                if comp_losses[k] > 0)

            print(f"Epoch {epoch:3d} [S{stage}] | loss={avg_loss:.4f} | {comp_str}")
            print(f"        val MRR={val_mrr:.4f} H@10={val_hits[2]:.4f}")

            # ── V7: Cross-modal retrieval evaluation (§5.1) every 20 epochs ──
            if epoch % 20 == 0 or epoch == 1:
                xmodal_results = evaluate_cross_modal_retrieval(
                    model, node_emb_eval, data, splits, config,
                )
                if xmodal_results:
                    macro_mrr = sum(m['mrr'] for m in xmodal_results.values()) / len(xmodal_results)
                    print(f"        Cross-Modal Macro MRR={macro_mrr:.4f}")

            if val_mrr > best_val_mrr:
                best_val_mrr = val_mrr
                best_epoch = epoch
                patience_counter = 0
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_mrr': val_mrr,
                    'val_hits': val_hits,
                    'config': config,
                }, os.path.join(data_dir, 'v7_best_model.pt'))
            else:
                patience_counter += 1

            # ── Early stopping ──
            if patience_counter >= config.patience:
                print(f"\nEarly stopping at epoch {epoch} "
                      f"(no improvement for {config.patience} validations)")
                break

    stop_reason = "early stopping" if patience_counter >= config.patience else "max epochs"
    print(f"\n{'='*60}")
    print(f"Training complete ({stop_reason}). Best MRR: {best_val_mrr:.4f} at epoch {best_epoch}")
    print(f"{'='*60}")

    # ── Final evaluation on test set ──
    print("\nLoading best model for test evaluation...")
    checkpoint = torch.load(os.path.join(data_dir, 'v7_best_model.pt'),
                           map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    with torch.no_grad():
        node_emb_test = model.encode(gnn_edge_index, gnn_edge_type, data.num_nodes)
        test_mrr, test_hits = evaluate_link_prediction(
            model, node_emb_test, splits['kg_test'], data.num_nodes,
            decoder_type=config.decoder,
        )
        print(f"\nFinal Test Results (Link Prediction):")
        print(f"  MRR:       {test_mrr:.4f}")
        print(f"  Hits@1:    {test_hits[0]:.4f}")
        print(f"  Hits@3:    {test_hits[1]:.4f}")
        print(f"  Hits@10:   {test_hits[2]:.4f}")

        # ── V7: Cross-modal retrieval evaluation on test set (§5.1) ──
        xmodal_results = evaluate_cross_modal_retrieval(
            model, node_emb_test, data, splits, config,
        )
        print_cross_modal_report(xmodal_results)

    return model, data, test_mrr


def _compute_total_grad_norm(parameters) -> float:
    """Compute total L2 norm of all gradients without modifying them."""
    total = 0.0
    for p in parameters:
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return total ** 0.5


def _log_grad_norms(model, epoch: int, stage: int, clip_coeff: float = None):
    """Log gradient distribution diagnostics to detect anomalies.

    Diagnostics reported:
      1. Per-group total L2 norm (existing)
      2. Per-group grad statistics: mean, std, min, max, %near-zero (< 1e-7)
      3. Per-group ‖grad‖ / ‖param‖ ratio (healthy range: 1e-3 ~ 1e-2)
      4. Clip coefficient (total_norm / max_norm) — if < 1.0, clipping is active
      5. Per-encoder-layer gradient norms (detect vanishing/exploding layers)
    """
    groups = {
        'node_emb': model.node_emb,
        'encoder': model.encoder,
        'decoder': model.decoder,
    }

    # ── 1. Per-group total norm + statistics ──
    lines = [f"[Grad diagnostics epoch={epoch} S{stage}]"]
    for name, module in groups.items():
        grads = []
        if hasattr(module, 'parameters'):
            for p in module.parameters():
                if p.grad is not None:
                    grads.append(p.grad)
        elif module.grad is not None:
            grads.append(module.grad)

        if not grads:
            lines.append(f"  {name}: NO GRADS")
            continue

        total_norm = sum(g.data.norm(2).item() ** 2 for g in grads) ** 0.5

        # Per-param statistics (flattened across all params in the group)
        all_grad_vals = torch.cat([g.detach().view(-1) for g in grads])
        grad_mean = all_grad_vals.mean().item()
        grad_std = all_grad_vals.std().item()
        grad_min = all_grad_vals.min().item()
        grad_max = all_grad_vals.max().item()
        near_zero_frac = (all_grad_vals.abs() < 1e-7).float().mean().item()

        # ‖grad‖ / ‖param‖ ratio per parameter (log the median)
        ratios = []
        params_iter = module.parameters() if hasattr(module, 'parameters') else [module]
        for p in params_iter:
            if p.grad is None:
                continue
            p_norm = p.data.norm(2).item()
            g_norm = p.grad.data.norm(2).item()
            if p_norm > 1e-8:
                ratios.append(g_norm / p_norm)
        median_ratio = sorted(ratios)[len(ratios) // 2] if ratios else 0.0

        lines.append(
            f"  {name}: total={total_norm:.2f} | "
            f"mean={grad_mean:.2e} std={grad_std:.2e} "
            f"min={grad_min:.2e} max={grad_max:.2e} "
            f"zero%={near_zero_frac:.1%} | "
            f"‖g‖/‖w‖_median={median_ratio:.2e}"
        )

    # ── 2. Clip coefficient ──
    if clip_coeff is not None:
        status = "CLIPPED" if clip_coeff < 0.999 else "ok"
        lines.append(f"  clip_coeff={clip_coeff:.6f} [{status}]")

    # ── 3. Per-encoder-layer gradient norms ──
    if hasattr(model.encoder, 'layers'):
        layer_norms = []
        for i, layer in enumerate(model.encoder.layers):
            g_norm = sum(
                p.grad.data.norm(2).item() ** 2
                for p in layer.parameters() if p.grad is not None
            ) ** 0.5
            layer_norms.append(f"L{i}={g_norm:.2f}")
        lines.append(f"  encoder layers: {' '.join(layer_norms)}")

    print('\n'.join(lines))


def _sample_batch(edges: torch.LongTensor, batch_size: int) -> torch.LongTensor:
    """Sample a random batch from edges."""
    if edges.size(0) <= batch_size:
        return edges
    idx = torch.randperm(edges.size(0), device=edges.device)[:batch_size]
    return edges[idx]


def main():
    """Entry point for `python -m v7_model.train`."""
    config = default_config
    run_training(config)


if __name__ == '__main__':
    main()
