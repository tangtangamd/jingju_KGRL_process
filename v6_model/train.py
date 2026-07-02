"""
V6 Training Pipeline — 3-stage progressive training.

V6 §4.3:
  Stage 0: Poincaré pre-training + BGE-M3 offline encoding (run once)
  Stage 1 (Epoch 1-100):  L_InfoNCE (KG edges only, w=1.0)
  Stage 2 (Epoch 101-200): + a_对应 (w=0.3) + L_hier
  Stage 3 (Epoch 201-300): + 识别边 (w=0.1) + L_inv + L_alias
"""
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from typing import Dict, Optional, Tuple

from .config import V6Config, default_config
from .data_loader import (
    V6GraphData,
    load_graph_from_neo4j,
    load_milvus_vectors,
    load_graph_data,
    save_graph_data,
    build_initial_features,
    build_train_val_test_splits,
)
from .hyperbolic import train_poincare_embeddings
from .text_encoder import encode_texts_with_bge_m3
from .models.v6_model import V6Model
from .models.rgat import edges_to_coo
from .losses import (
    infonce_loss,
    compute_kg_infonce,
    hierarchical_loss,
    inverse_relation_loss,
    alias_loss,
)
from .evaluate import evaluate_link_prediction


def run_training(config: V6Config = None):
    """Main training entry point. Runs full 3-stage progressive training."""
    if config is None:
        config = default_config

    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    print(f"V6 Training — device: {device}")
    print(f"Config: d={config.d}, heads={config.num_heads}, bases={config.num_bases}, "
          f"layers={config.num_layers}")

    # ═══════════════════════════════════════════════
    # Stage 0: Data Loading & Pre-training
    # ═══════════════════════════════════════════════
    data_dir = config.data_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exported_dir = os.path.join(data_dir, config.exported_data_dir)

    # Try loading pre-exported graph data first (for remote GPU training)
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

        # Auto-export for future remote use
        print("\nExporting graph data for remote transfer...")
        save_graph_data(data, saved_path)

    print("\n" + data.summary())

    # Stage 0b: Poincaré pre-training
    print("\n" + "=" * 60)
    print("Stage 0b: Poincaré hyperbolic pre-training on IS_A hierarchy")
    print("=" * 60)

    if data.onto_edges.size(0) > 0:
        # Filter IS_A edges only
        isa_rel_idx = data.rel_name_to_idx.get('IS_A', None)
        if isa_rel_idx is not None:
            isa_mask = data.onto_edges[:, 1] == isa_rel_idx
            isa_edges = data.onto_edges[isa_mask]

            # Build local concept node mapping for Poincaré training
            concept_set = set(data.concept_nodes)
            concept_list = sorted(concept_set)
            concept_to_local = {c: i for i, c in enumerate(concept_list)}

            # Remap edges to local concept indices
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

    # ── Build initial features ──
    initial_features = build_initial_features(data, config.d)

    # ── Train/val/test split ──
    print("\nSplitting data...")
    splits = build_train_val_test_splits(data)

    # ═══════════════════════════════════════════════
    # Build model
    # ═══════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("Building V6 Model")
    print("=" * 60)

    concept_indices = torch.tensor(data.concept_nodes, dtype=torch.long)

    model = V6Model(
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
    ).to(device)

    # Initialize with features (move to device first)
    model._init_with_features(
        initial_features.to(device),
        timbre_features=data.timbre_features.to(device) if data.timbre_features is not None else None,
        image_features=data.image_features.to(device) if data.image_features is not None else None,
        text_features=text_features.to(device) if text_features is not None else None,
        hyperbolic_emb=hyperbolic_emb.to(device) if hyperbolic_emb is not None else None,
    )

    # Move remaining data to device
    data = data.to(device)
    for k in splits:
        splits[k] = splits[k].to(device)

    # Prepare GNN edges
    gnn_edge_index, gnn_edge_type = edges_to_coo(data.all_gnn_edges)
    gnn_edge_index = gnn_edge_index.to(device)
    gnn_edge_type = gnn_edge_type.to(device)

    # ── Optimizer ──
    optimizer = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    # ReduceLROnPlateau: decay LR only when MRR stagnates (R1 proven effective)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=10, min_lr=1e-6
    )

    # ── Training ──
    best_val_mrr = 0.0
    best_epoch = 0
    patience_counter = 0

    print(f"\n{'='*60}")
    print(f"Starting 3-stage training ({config.total_epochs} epochs, batch_size={config.batch_size})")
    print(f"{'='*60}")

    for epoch in range(1, config.total_epochs + 1):
        model.train()
        epoch_loss = 0.0

        # Determine active loss components based on stage
        if epoch <= config.stage1_epochs:
            stage = 1
            use_aria = False
            use_recog = False
            use_hier = False
            use_inv = False
            use_alias = False
        elif epoch <= config.stage1_epochs + config.stage2_epochs:
            stage = 2
            use_aria = True
            use_recog = False
            use_hier = True
            use_inv = False
            use_alias = False
        else:
            stage = 3
            use_aria = True
            use_recog = True
            use_hier = True
            use_inv = True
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

            # ── Forward pass ──
            scores, node_emb = model(
                gnn_edge_index, gnn_edge_type, batch_triples, data.num_nodes
            )

            # ── KG InfoNCE loss (always active) ──
            kg_loss, pos_scores = compute_kg_infonce(
                node_emb, model.decoder, batch_triples,
                num_neg=config.num_neg_samples,
                num_nodes=data.num_nodes,
                temperature=config.tau_kg,
            )
            loss = config.kg_edge_weight * kg_loss

            # ── Aria InfoNCE (Stage 2+) ──
            aria_loss_val = torch.tensor(0.0, device=device)
            if use_aria and splits['aria_train'].size(0) > 0:
                aria_batch = _sample_batch(splits['aria_train'], config.batch_size)
                aria_loss_val, _ = compute_kg_infonce(
                    node_emb, model.decoder, aria_batch,
                    num_neg=min(config.num_neg_samples, data.num_nodes - 1),
                    num_nodes=data.num_nodes,
                    temperature=config.tau_kg,
                )
                effective_aria_w = config.aria_edge_weight * warmup_factor
                loss = loss + effective_aria_w * aria_loss_val

            # ── Recognition InfoNCE (Stage 3) ──
            recog_loss_val = torch.tensor(0.0, device=device)
            if use_recog and splits['recog_train'].size(0) > 0:
                recog_batch = _sample_batch(splits['recog_train'], config.batch_size)
                recog_loss_val, _ = compute_kg_infonce(
                    node_emb, model.decoder, recog_batch,
                    num_neg=min(config.num_neg_samples, data.num_nodes - 1),
                    num_nodes=data.num_nodes,
                    temperature=config.tau_kg,
                )
                effective_recog_w = config.recog_edge_weight * warmup_factor
                loss = loss + effective_recog_w * recog_loss_val

            # ── Hierarchy loss (Stage 2+) ──
            hier_loss_val = torch.tensor(0.0, device=device)
            if use_hier and data.onto_edges.size(0) > 0:
                hier_loss_val = hierarchical_loss(
                    node_emb[:, :config.d], data.onto_edges)
                effective_lambda_hier = config.lambda_hier * warmup_factor
                loss = loss + effective_lambda_hier * hier_loss_val

            # ── Inverse relation loss (Stage 3) ──
            inv_loss_val = torch.tensor(0.0, device=device)
            if use_inv and data.inv_edges.size(0) > 0:
                inv_loss_val = inverse_relation_loss(
                    node_emb[:, :config.d], model.decoder, data.inv_edges)
                effective_lambda_inv = config.lambda_inv * warmup_factor
                loss = loss + effective_lambda_inv * inv_loss_val

            # ── Alias loss (Stage 3) ──
            alias_loss_val = torch.tensor(0.0, device=device)
            if use_alias and data.alias_edges.size(0) > 0:
                alias_loss_val = alias_loss(
                    node_emb[:, :config.d], data.alias_edges)
                effective_lambda_alias = config.lambda_alias * warmup_factor
                loss = loss + effective_lambda_alias * alias_loss_val

            # ── Backward ──
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / max(num_batches, 1)

        # ── Validation ──
        if epoch % 5 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                node_emb_eval = model.encode(gnn_edge_index, gnn_edge_type, data.num_nodes)
                val_mrr, val_hits = evaluate_link_prediction(
                    model, node_emb_eval, splits['kg_val'], data.num_nodes,
                    decoder_type=config.decoder,
                )

            print(f"Epoch {epoch:3d} [S{stage}] | loss={avg_loss:.4f} | "
                  f"val MRR={val_mrr:.4f} Hits@10={val_hits[2]:.4f}")

            if val_mrr > best_val_mrr:
                best_val_mrr = val_mrr
                best_epoch = epoch
                patience_counter = 0
                # Save best model
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_mrr': val_mrr,
                    'val_hits': val_hits,
                    'config': config,
                }, os.path.join(data_dir, 'v6_best_model.pt'))
            else:
                patience_counter += 1

            # Early stopping disabled — let 3-stage training complete fully
            # if patience_counter >= config.patience:
            #     print(f"Early stopping at epoch {epoch}")
            #     break

            scheduler.step(val_mrr)

    print(f"\n{'='*60}")
    print(f"Training complete. Best val MRR: {best_val_mrr:.4f} at epoch {best_epoch}")
    print(f"{'='*60}")

    # ── Final evaluation on test set ──
    print("\nLoading best model for test evaluation...")
    checkpoint = torch.load(os.path.join(data_dir, 'v6_best_model.pt'),
                           map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    with torch.no_grad():
        node_emb_test = model.encode(gnn_edge_index, gnn_edge_type, data.num_nodes)
        test_mrr, test_hits = evaluate_link_prediction(
            model, node_emb_test, splits['kg_test'], data.num_nodes,
            decoder_type=config.decoder,
        )

    print(f"\nFinal Test Results:")
    print(f"  MRR:       {test_mrr:.4f}")
    print(f"  Hits@1:    {test_hits[0]:.4f}")
    print(f"  Hits@3:    {test_hits[1]:.4f}")
    print(f"  Hits@10:   {test_hits[2]:.4f}")

    return model, data, test_mrr


def _sample_batch(edges: torch.LongTensor, batch_size: int) -> torch.LongTensor:
    """Sample a random batch from edges."""
    if edges.size(0) <= batch_size:
        return edges
    idx = torch.randperm(edges.size(0), device=edges.device)[:batch_size]
    return edges[idx]


def main():
    """Entry point for `python -m v6_model.train`."""
    config = default_config
    run_training(config)


if __name__ == '__main__':
    main()
