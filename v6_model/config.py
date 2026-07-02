"""
V6 configuration — all hyperparameters from V6 spec §2.7, §4.1, §5.6.
"""
from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class V6Config:
    # ── Embeddings ──
    d: int = 128                     # Unified embedding dimension
    hyperbolic_dim: int = 16         # Poincaré embedding dim (before projection)
    text_dim: int = 1024             # BGE-M3 output dim
    timbre_dim: int = 64             # Milvus timbre vector dim
    image_dim: int = 768             # Milvus image vector dim (Chinese-CLIP)
    image_b32_dim: int = 512         # CLIP ViT-B-32 dim (for ablation)

    # ── RGAT ──
    num_heads: int = 4               # K=4 attention heads
    num_bases: int = 8               # Basis decomposition B=8
    num_layers: int = 1              # L=1 (L=2 for ablation)
    dropout: float = 0.3             # Dropout rate
    leaky_relu_slope: float = 0.2    # LeakyReLU slope for attention

    # ── Decoder ──
    decoder: str = 'complex'         # 'complex' | 'distmult'
    complEx_d: int = 256             # 2*d for complex representation

    # ── Training ──
    batch_size: int = 256
    max_epochs: int = 300
    patience: int = 999              # Early stopping disabled — run full schedule
    lr: float = 0.001
    weight_decay: float = 1e-5
    num_neg_samples: int = 128       # Negative samples per positive in batch
    label_smoothing: float = 0.0

    # ── InfoNCE ──
    tau_kg: float = 0.07             # Contrastive temperature (structure triples)
    lambda_hier: float = 0.05        # Hierarchy constraint weight
    lambda_alias: float = 0.05       # Alias relation weight
    lambda_inv: float = 0.01         # Inverse relation constraint weight
    recog_edge_weight: float = 0.1   # Recognition edge weight in InfoNCE
    aria_edge_weight: float = 0.3    # Aria edge weight in InfoNCE
    kg_edge_weight: float = 1.0      # KG fact edge weight in InfoNCE

    # ── Progressive training stages ──
    stage1_epochs: int = 30        # ↓100→30 for fast diagnostic
    stage2_epochs: int = 10        # ↓100→10 for fast diagnostic
    stage3_epochs: int = 10        # ↓100→10 for fast diagnostic
    warmup_epochs: int = 3         # ↓5→3 to match shorter stages

    # ── Negative sampling ──
    onto_p_reject: float = 0.95      # Ontology-guided rejection probability

    # ── Data ──
    neo4j_uri: str = 'bolt://localhost:7687'
    neo4j_user: str = 'neo4j'
    neo4j_pass: str = 'h1he2li3'
    exported_data_dir: str = 'exported_data'
    data_dir: str = '.'              # Override at runtime

    # ── Text encoder ──
    text_encoder_name: str = 'BAAI/bge-m3'
    use_text_cache: bool = True
    text_cache_path: str = 'feature_cache.pt'

    # ── Random seed ──
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 1024])

    # ── Device ──
    device: str = 'cuda'             # 'cuda' | 'cpu'

    @property
    def complex_dim(self) -> int:
        return 2 * self.d

    @property
    def total_epochs(self) -> int:
        return self.stage1_epochs + self.stage2_epochs + self.stage3_epochs


# Default config instance
default_config = V6Config()
