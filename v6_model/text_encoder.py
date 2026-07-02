"""
Text encoder: BGE-M3 (1024d) offline encoding with caching.

V6 §2.2: BGE-M3 replaces chinese-roberta-wwm-ext for better
Chinese classical/lyrical text encoding.
"""
import os
import torch
from typing import Dict, Optional


def encode_texts_with_bge_m3(node_text_attrs: Dict[int, Dict[str, str]],
                              cache_path: Optional[str] = None,
                              model_name: str = 'BAAI/bge-m3',
                              device: str = 'cpu') -> torch.FloatTensor:
    """Encode text attributes using BGE-M3, with disk cache.

    Args:
        node_text_attrs: {node_idx: {attr_name: text_value}}
        cache_path: Path to .pt cache file
        model_name: HuggingFace model name
        device: 'cuda' or 'cpu'

    Returns:
        Tensor [num_nodes, 1024] of BGE-M3 embeddings
    """
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached text features from {cache_path}")
        return torch.load(cache_path, map_location='cpu')

    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(model_name, device=device)
    except ImportError:
        print("Warning: sentence_transformers not available. Using random init for text features.")
        return _fallback_text_features(node_text_attrs, 1024)

    if not node_text_attrs:
        print("No text attributes to encode.")
        return torch.zeros(0, 1024)

    num_nodes = max(node_text_attrs.keys()) + 1
    features = torch.zeros(num_nodes, 1024)

    # Prepare texts: concatenate all attributes per node
    texts = []
    node_indices = []
    for idx, attrs in node_text_attrs.items():
        combined = ' '.join(f"{k}: {v}" for k, v in attrs.items())
        texts.append(combined)
        node_indices.append(idx)

    print(f"Encoding {len(texts)} texts with BGE-M3 (this may take a while)...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    for i, idx in enumerate(node_indices):
        features[idx] = torch.from_numpy(embeddings[i])

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or '.', exist_ok=True)
        torch.save(features, cache_path)
        print(f"Cached text features to {cache_path}")

    return features


def encode_texts_with_roberta(node_text_attrs: Dict[int, Dict[str, str]],
                               cache_path: Optional[str] = None,
                               device: str = 'cpu') -> torch.FloatTensor:
    """RoBERTa baseline encoder (V5 reference, V6 ablation A7)."""
    if cache_path and os.path.exists(cache_path):
        return torch.load(cache_path, map_location='cpu')

    try:
        from transformers import AutoTokenizer, AutoModel
        tokenizer = AutoTokenizer.from_pretrained('hfl/chinese-roberta-wwm-ext')
        model = AutoModel.from_pretrained('hfl/chinese-roberta-wwm-ext').to(device)
        model.eval()
    except ImportError:
        return _fallback_text_features(node_text_attrs, 768)

    if not node_text_attrs:
        return torch.zeros(0, 768)

    num_nodes = max(node_text_attrs.keys()) + 1
    features = torch.zeros(num_nodes, 768)

    for idx, attrs in node_text_attrs.items():
        combined = ' '.join(f"{k}: {v}" for k, v in attrs.items())
        inputs = tokenizer(combined, return_tensors='pt', truncation=True,
                          max_length=512, padding=True).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        features[idx] = outputs.last_hidden_state[:, 0, :].cpu()

    if cache_path:
        torch.save(features, cache_path)

    return features


def _fallback_text_features(node_text_attrs: Dict[int, Dict[str, str]],
                             dim: int) -> torch.FloatTensor:
    """Fallback: random features when no text encoder is available."""
    num_nodes = max(node_text_attrs.keys()) + 1 if node_text_attrs else 0
    features = torch.randn(num_nodes, dim) * 0.01
    print(f"Using random text features: [{num_nodes}, {dim}]")
    return features
