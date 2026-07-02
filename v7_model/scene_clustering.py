"""
V7 §1.3: Video scene clustering — K-Means clustering + cluster-weighted
CLIP feature aggregation for 视颜 (video) nodes.

Each 视颜 node is connected to N 视颜剧照 (stills) via 有视颜图像 edges.
Instead of mean-pooling all still CLIP features (which would collapse scene
diversity into an average frame), we cluster the stills by visual content,
then aggregate cluster centroids weighted by cluster size.

Workflow:
  1. For each 视颜 node v with N_v stills:
     a. Get CLIP features [N_v, 768]
     b. If N_v < 5: direct mean pooling
     c. If N_v >= 5: K-Means with adaptive K (silhouette score), cluster-weighted mean
  2. scene_aggregated(v) ∈ R^768
  3. Final: [scene_aggregated(v); BGE-M3(video_name)] → projected to 128d
"""
import torch
import numpy as np
from collections import defaultdict
from typing import Dict, Optional


def _adaptive_kmeans(features: np.ndarray, max_k: int = 8, random_state: int = 42):
    """K-Means with adaptive K via silhouette score.

    Args:
        features: [N, d] L2-normalized features
        max_k: maximum number of clusters
        random_state: seed for reproducibility

    Returns:
        labels: [N] cluster assignments
        centroids: [K, d] cluster centroids
        k: chosen number of clusters
    """
    try:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
    except ImportError:
        # Fallback: fixed K = min(max_k, N//5)
        k = min(max_k, max(2, features.shape[0] // 5))
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(features)
        return labels, km.cluster_centers_, k

    N = features.shape[0]
    k_min = 2
    k_max = min(max_k, max(k_min + 1, N // 5))

    if k_max <= k_min:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=k_min, random_state=random_state, n_init=10)
        labels = km.fit_predict(features)
        return labels, km.cluster_centers_, k_min

    best_k = k_min
    best_score = -1.0
    best_result = None

    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(features)
        if k == k_min:
            best_result = (labels, km.cluster_centers_, k)
        if len(set(labels)) < 2:
            continue
        try:
            score = silhouette_score(features, labels)
        except Exception:
            score = -1.0
        if score > best_score:
            best_score = score
            best_result = (labels, km.cluster_centers_, k)
            best_k = k

    return best_result


def build_video_multimodal_features(
    data,
    text_features: Optional[torch.Tensor] = None,
    random_state: int = 42,
) -> Dict[int, torch.Tensor]:
    """Build scene-clustered multi-modal features for 视颜 nodes.

    Args:
        data: V6GraphData instance with kg_edges, image_features, node info
        text_features: [N, 1024] BGE-M3 text features (optional)
        random_state: seed for K-Means reproducibility

    Returns:
        Dict[node_idx, tensor[768 + 1024]] — scene_aggregated CLIP + BGE-M3
    """
    # ── Identify 视颜 (video) nodes ──
    video_nodes = []
    for idx, label in data.idx_to_label.items():
        if label == '视颜':
            video_nodes.append(idx)

    if not video_nodes:
        print("  No 视颜 nodes found, skipping scene clustering")
        return {}

    # ── Find 有视颜图像 relation ID ──
    has_image_rel = data.rel_name_to_idx.get('有视颜图像')
    if has_image_rel is None:
        print("  No 有视颜图像 relation, skipping scene clustering")
        return {}

    # ── Build video → still_image_nodes mapping ──
    kg = data.kg_edges
    video_to_stills = defaultdict(list)
    for h, r, t in kg.tolist():
        if int(r) == has_image_rel:
            video_to_stills[int(h)].append(int(t))

    # ── Build still_image_node → feature_row mapping (inverse of image_idx_to_node) ──
    node_to_image_row = {}
    if hasattr(data, 'image_idx_to_node'):
        for row, node_idx in data.image_idx_to_node.items():
            node_to_image_row[node_idx] = row

    # ── Build text feature lookup ──
    text_lookup = {}
    if text_features is not None:
        for idx in video_nodes:
            if idx < text_features.size(0):
                text_lookup[idx] = text_features[idx]

    image_feat = data.image_features  # [N_image, 768]
    video_features: Dict[int, torch.Tensor] = {}

    for v_idx in video_nodes:
        stills = video_to_stills.get(v_idx, [])
        if not stills:
            continue

        # Collect CLIP features for stills
        clip_vecs = []
        for s_idx in stills:
            row = node_to_image_row.get(s_idx)
            if row is not None and row < image_feat.size(0):
                clip_vecs.append(image_feat[row].numpy())

        if not clip_vecs:
            continue

        clip_arr = np.stack(clip_vecs, axis=0)  # [N_v, 768]
        N_v = clip_arr.shape[0]

        if N_v < 5:
            # Direct mean pooling for videos with too few stills
            scene_agg = clip_arr.mean(axis=0)
        else:
            # L2 normalize before clustering (as specified in §1.3)
            norms = np.linalg.norm(clip_arr, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-10)
            clip_normed = clip_arr / norms

            labels, centroids, k = _adaptive_kmeans(clip_normed, random_state=random_state)

            # Cluster-weighted aggregation: centroid weighted by cluster size
            scene_agg = np.zeros(clip_arr.shape[1], dtype=np.float32)
            for c in range(k):
                mask = labels == c
                cluster_size = mask.sum()
                if cluster_size > 0:
                    scene_agg += centroids[c] * (cluster_size / N_v)

        scene_tensor = torch.from_numpy(scene_agg).float()  # [768]

        # Concatenate with BGE-M3 text features if available
        txt = text_lookup.get(v_idx)
        if txt is not None:
            video_features[v_idx] = torch.cat([scene_tensor, txt.float().cpu()])
        else:
            video_features[v_idx] = scene_tensor

    print(f"  Scene clustering: {len(video_features)}/{len(video_nodes)} 视颜 nodes "
          f"({sum(1 for v in video_nodes if v in video_to_stills)} have stills)")
    return video_features
