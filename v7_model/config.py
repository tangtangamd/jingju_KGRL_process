"""
V7 configuration — extends V6Config with V7-specific parameters.

V7 adds:
  1. rdf_type edges in GNN message passing
  2. IS_INVERSE hard parameter sharing (replaces L_inv)
  3. Attention entropy regularization
  4. Cross-modal temperature differentiation (tau_aria)
  5. role_type_emb attribute injection
  6. Scene-clustered video multi-modal initialization (§1.3)

V7 removes (vs V6):
  - RotatE dual-decoder — incompatible with InfoNCE loss (V7R2)
  - L_recog (AI recognition InfoNCE) — inconsistent with virtual edge separation
  - L_inv (MSE soft constraint) — replaced by IS_INVERSE hard parameter sharing
  - MultiStepLR — curriculum training provides sufficient scheduling
  - DistMult baseline decoder — no gain in V6 experiments
"""
from dataclasses import dataclass, field
from v6_model.config import V6Config


@dataclass
class V7Config(V6Config):
    # ── V7: rdf_type edges ──
    use_rdf_type_edges: bool = True

    # ── V7: Dual decoder (disabled — ComplEx-only, RotatE incompatible with InfoNCE) ──
    decoder2: str = ''               # '' = ComplEx-only (RotatE removed per V7R2)
    decoder2_weight: float = 0.0     # Not used when decoder2 is empty

    # ── V7: IS_INVERSE parameter sharing (replaces L_inv) ──
    use_inverse_param_sharing: bool = True

    # ── V7: Cross-modal temperature ──
    tau_kg: float = 0.30             # V7R4: ↑0.15→0.30 reduce initial grad magnitude
    tau_aria: float = 0.30           # V7R4: matched to tau_kg

    # ── V7: Mixed negative sampling (§R4) ──
    type_constrained_neg_ratio: float = 0.75  # 75% type-constrained + 25% uniform

    # ── V7: LR warmup at training start (§R4) ──
    lr_warmup_epochs: int = 5        # Linear warmup from lr/1000 to lr

    # ── V7: Attention entropy regularization ──
    lambda_attn: float = 0.05        # Plan §4.3: λ_attn=0.05, Stage 2+

    # ── V7: IS_INVERSE pairs (hardcoded from ontology) ──
    inverse_rel_pairs: tuple = (
        ('师承', '徒弟'),
        ('包含', '出现于'),
    )

    # ── V7: No MultiStepLR — curriculum stages provide sufficient scheduling ──
    # V6/V7 R3 experience: LR decay at stage boundaries cripples adaptation
    # to newly introduced loss terms. Fixed LR throughout.

    # ── V6 overrides for V7 ──
    patience: int = 30               # Early stopping (R3: best at epoch 110/300)
    warmup_epochs: int = 10          # Linear warmup at stage transitions
    recog_edge_weight: float = 0.0   # V7: L_recog removed (§3.4)

    # ── V7: Gradient monitoring ──
    log_grad_norms: bool = True


default_config = V7Config()
