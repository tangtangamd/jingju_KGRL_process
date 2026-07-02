"""
V6 Data Loader: Neo4j graph + Milvus vectors → unified graph data structure.

Schema (2026-06-29 snapshot):
  Nodes: 视颜剧照(25,410), 音频(7,525), 角色(2,702), 剧目(1,525), 演员(1,448),
         折子戏(490), 视颜(331), 作者(160), 行当(34), 唱腔(17), etc.
  Edges: i_识别(75,279), a_对应(8,635), a_识别(4,689), KG facts(~60K), IS_A(48), etc.
"""
import os
import sys
import json
import numpy as np
import torch
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Set

# Edge categorization per V6 §2.1
# E_obj: object/property edges — participate in RGAT message passing
E_OBJ = {
    '参演', '包含', '属于', '有视颜图像', '有音频', '有视颜', '有图像', '有唱谱',
    'a_演唱', 'v_参演', '饰泄', '创作', '擅长', '代表作', '出现于',
    'i_包含', 'i_参演', 'i_作曲',
}

# E_type: type/classification edges — also RGAT message passing
E_TYPE = {
    # rdf:type is implicit via node labels, handled separately
}

# E_onto: ontology edges — hierarchy injection
E_ONTO = {
    'IS_A', 'IS_EQUAL_TO', 'HAS_DOMAIN', 'HAS_RANGE', 'ATTRIBUTE_OF', 'IS_INVERSE',
}

# E_recog: recognition edges — self-supervised signal only (not in GNN)
E_RECOG = {'i_识别', 'a_识别'}

# E_alias / E_inv — handled specifically
E_ALIAS = {'另命名'}
E_INV = {'师承', '徒弟', '创立'}  # Explicit inverse pairs


class V6GraphData:
    """Unified graph data container for V6/V7 training."""

    def __init__(self):
        # ── Node mappings ──
        self.node_id_to_idx: Dict[int, int] = {}     # Neo4j internal ID → our index
        self.idx_to_node_id: Dict[int, int] = {}     # our index → Neo4j internal ID
        self.idx_to_label: Dict[int, str] = {}       # our index → primary label
        self.label_to_indices: Dict[str, List[int]] = defaultdict(list)

        # ── Node properties ──
        self.node_names: Dict[int, str] = {}          # idx → name
        self.node_unique_ids: Dict[int, str] = {}     # idx → unique_id (UUID)
        self.node_text_attrs: Dict[int, Dict[str, str]] = {}  # idx → {attr_name: value}

        # ── Edges (all as [head_idx, rel_idx, tail_idx] tensors) ──
        self.rel_name_to_idx: Dict[str, int] = {}
        self.rel_idx_to_name: Dict[int, str] = {}

        # Edge splits
        self.kg_edges: torch.LongTensor = None        # All KG facts (E_obj + E_type)
        self.onto_edges: torch.LongTensor = None       # E_onto (IS_A etc.)
        self.recog_edges: torch.LongTensor = None      # E_recog (i_识别, a_识别)
        self.alias_edges: torch.LongTensor = None      # E_alias (另命名)
        self.inv_edges: torch.LongTensor = None        # E_inv (师承/徒弟/创立)
        self.aria_edges: torch.LongTensor = None       # a_对应 edges
        self.all_gnn_edges: torch.LongTensor = None    # edges for RGAT message passing

        # V7: Inverse relation pairs for parameter sharing
        self.inverse_rel_pairs: List[Tuple[str, str]] = []

        # ── Features ──
        self.timbre_features: torch.FloatTensor = None   # [N_audio, 64]
        self.image_features: torch.FloatTensor = None    # [N_image, 768]
        self.image_b32_features: torch.FloatTensor = None  # [N_image, 512]
        self.text_features: torch.FloatTensor = None     # [N_nodes, 1024] (BGE-M3)

        # Feature node mapping: feature row → node idx
        self.timbre_idx_to_node: Dict[int, int] = {}
        self.image_idx_to_node: Dict[int, int] = {}

        # ── Statistics ──
        self.num_nodes: int = 0
        self.num_relations: int = 0

        # ── Concept (Class/行当) node information ──
        self.concept_nodes: List[int] = []  # indices of Class/行当 nodes
        self.hyperbolic_init: torch.FloatTensor = None   # Poincaré init [N_concept, 16]

    @property
    def device(self):
        return self.kg_edges.device if self.kg_edges is not None else 'cpu'

    def to(self, device):
        """Move all tensors to device."""
        for attr in ['kg_edges', 'onto_edges', 'recog_edges', 'alias_edges',
                      'inv_edges', 'aria_edges',
                      'all_gnn_edges',
                      'timbre_features', 'image_features', 'image_b32_features',
                      'text_features']:
            val = getattr(self, attr)
            if val is not None:
                setattr(self, attr, val.to(device))
        return self

    def summary(self) -> str:
        lines = [
            f"V6GraphData: {self.num_nodes} nodes, {self.num_relations} relations",
            f"  KG edges: {self.kg_edges.size(0) if self.kg_edges is not None else 0}",
            f"  Ontology edges: {self.onto_edges.size(0) if self.onto_edges is not None else 0}",
            f"  Recognition edges: {self.recog_edges.size(0) if self.recog_edges is not None else 0}",
            f"  Aria edges: {self.aria_edges.size(0) if self.aria_edges is not None else 0}",
            f"  Alias edges: {self.alias_edges.size(0) if self.alias_edges is not None else 0}",
            f"  Inverse edges: {self.inv_edges.size(0) if self.inv_edges is not None else 0}",
            f"  GNN message-passing edges: {self.all_gnn_edges.size(0) if self.all_gnn_edges is not None else 0}",
            f"  Timbre features: {self.timbre_features.shape if self.timbre_features is not None else 'None'}",
            f"  Image features: {self.image_features.shape if self.image_features is not None else 'None'}",
            f"  Text features: {self.text_features.shape if self.text_features is not None else 'None'}",
            f"  Concept nodes: {len(self.concept_nodes)}",
        ]
        return '\n'.join(lines)


def load_graph_from_neo4j(uri: str, user: str, password: str) -> V6GraphData:
    """Main entry: load full graph from Neo4j and return V6GraphData."""
    from neo4j import GraphDatabase

    data = V6GraphData()
    driver = GraphDatabase.driver(uri, auth=(user, password))

    with driver.session() as session:
        _load_nodes(session, data)
        _load_relationships(session, data)
        _build_gnn_edge_set(data)
        _identify_concept_nodes(data)

    driver.close()
    return data


def _load_nodes(session, data: V6GraphData):
    """Load all nodes from Neo4j and build index mappings."""
    result = session.run(
        "MATCH (n) RETURN id(n) AS nid, labels(n) AS lbls, properties(n) AS props"
    )

    node_records = list(result)
    next_idx = 0

    for record in node_records:
        nid = record['nid']
        lbls = record['lbls']
        props = record['props']

        # Skip pure OWL metadata nodes (Resource, ObjectProperty, DatatypeProperty)
        if 'Resource' in lbls or 'ObjectProperty' in lbls or 'DatatypeProperty' in lbls:
            continue

        # Primary label: the most specific non-meta label
        meta_lbls = {'Resource', 'Class', 'ObjectProperty', 'DatatypeProperty'}
        specific = [l for l in lbls if l not in meta_lbls]
        primary = specific[0] if specific else lbls[0]

        data.node_id_to_idx[nid] = next_idx
        data.idx_to_node_id[next_idx] = nid
        data.idx_to_label[next_idx] = primary
        data.label_to_indices[primary].append(next_idx)

        # Properties
        name = props.get('name', props.get('title', str(nid)))
        data.node_names[next_idx] = name

        uid = props.get('unique_id', None)
        if uid:
            data.node_unique_ids[next_idx] = uid

        # Store text-relevant attributes for BGE-M3 encoding
        text_attrs = {}
        for key in ['唱词', '剧情', 'name', '视频名称']:
            if key in props and props[key]:
                text_attrs[key] = str(props[key])
        if text_attrs:
            data.node_text_attrs[next_idx] = text_attrs

        next_idx += 1

    data.num_nodes = next_idx

    print(f"Loaded {data.num_nodes} nodes with {len(data.label_to_indices)} labels")
    for lbl, indices in sorted(data.label_to_indices.items(),
                                key=lambda x: -len(x[1])):
        print(f"  {lbl}: {len(indices)}")


def _load_relationships(session, data: V6GraphData):
    """Load all relationships from Neo4j and categorize by edge type."""
    result = session.run(
        "MATCH (a)-[r]->(b) "
        "RETURN id(a) AS hid, type(r) AS rel, id(b) AS tid"
    )

    # Collect edges by type
    edges_by_type: Dict[str, List[Tuple[int, int, int]]] = defaultdict(list)

    for record in result:
        hid = record['hid']
        rel = record['rel']
        tid = record['tid']

        # Skip edges involving unmapped nodes
        if hid not in data.node_id_to_idx or tid not in data.node_id_to_idx:
            continue

        hi = data.node_id_to_idx[hid]
        ti = data.node_id_to_idx[tid]
        edges_by_type[rel].append((hi, ti))

    # Build relation name → index mapping
    all_rels = sorted(edges_by_type.keys())
    data.rel_name_to_idx = {name: i for i, name in enumerate(all_rels)}
    data.rel_idx_to_name = {i: name for name, i in data.rel_name_to_idx.items()}
    data.num_relations = len(all_rels)

    print(f"\nLoaded {sum(len(v) for v in edges_by_type.values())} edges, "
          f"{data.num_relations} relation types")

    # Categorize and build edge tensors
    def _build_tensor(edge_list: List[Tuple[int, int]], rel_name: str) -> torch.LongTensor:
        if not edge_list:
            return torch.zeros((0, 3), dtype=torch.long)
        r_idx = data.rel_name_to_idx[rel_name]
        return torch.tensor(
            [(h, r_idx, t) for h, t in edge_list],
            dtype=torch.long
        )

    # Categorize: KG facts vs ontology vs recognition vs alias vs inv vs aria
    kg_parts = []
    aria_parts = []
    onto_parts = []
    recog_parts = []
    alias_parts = []
    inv_parts = []

    for rel, edges in edges_by_type.items():
        tensor = _build_tensor(edges, rel)
        if rel in E_RECOG:
            recog_parts.append(tensor)
        elif rel in E_ONTO:
            onto_parts.append(tensor)
        elif rel == 'a_对应':
            aria_parts.append(tensor)
        elif rel in E_ALIAS:
            alias_parts.append(tensor)
        elif rel in E_INV:
            inv_parts.append(tensor)
        else:
            kg_parts.append(tensor)

    data.kg_edges = torch.cat(kg_parts, dim=0) if kg_parts else torch.zeros((0, 3), dtype=torch.long)
    data.onto_edges = torch.cat(onto_parts, dim=0) if onto_parts else torch.zeros((0, 3), dtype=torch.long)
    data.recog_edges = torch.cat(recog_parts, dim=0) if recog_parts else torch.zeros((0, 3), dtype=torch.long)
    data.aria_edges = torch.cat(aria_parts, dim=0) if aria_parts else torch.zeros((0, 3), dtype=torch.long)
    data.alias_edges = torch.cat(alias_parts, dim=0) if alias_parts else torch.zeros((0, 3), dtype=torch.long)
    data.inv_edges = torch.cat(inv_parts, dim=0) if inv_parts else torch.zeros((0, 3), dtype=torch.long)

    print(f"  KG facts: {data.kg_edges.size(0)}")
    for rel, edges in sorted(edges_by_type.items(), key=lambda x: -len(x[1])):
        print(f"    {rel}: {len(edges)}")


def _build_gnn_edge_set(data: V6GraphData):
    """Build the all_gnn_edges set used for RGAT message passing."""
    parts = [data.kg_edges, data.onto_edges]
    # Add inverse edges for message passing
    inv_kg = _invert_edges(data.kg_edges, data.num_relations)
    inv_onto = _invert_edges(data.onto_edges, data.num_relations)
    parts.extend([inv_kg, inv_onto])

    # Self-loops
    self_loops = torch.tensor(
        [(i, data.num_relations, i) for i in range(data.num_nodes)],
        dtype=torch.long
    )
    parts.append(self_loops)

    data.all_gnn_edges = torch.cat(parts, dim=0)
    data.num_relations += 1  # Account for self-loop relation
    print(f"\nGNN message-passing edges (with inverse + self-loops): {data.all_gnn_edges.size(0)}")


def _invert_edges(edges: torch.LongTensor, num_rels: int) -> torch.LongTensor:
    """Create inverse edges by swapping head/tail and offsetting relation index."""
    if edges.size(0) == 0:
        return edges
    inv = torch.stack([
        edges[:, 2],                          # original tail → new head
        edges[:, 1] + num_rels,               # offset relation index
        edges[:, 0],                           # original head → new tail
    ], dim=1)
    return inv


def _identify_concept_nodes(data: V6GraphData):
    """Identify Class/行当 (concept) nodes for hyperbolic initialization."""
    concept_labels = {'Class', '行当'}
    for lbl in concept_labels:
        if lbl in data.label_to_indices:
            data.concept_nodes.extend(data.label_to_indices[lbl])
    data.concept_nodes = sorted(set(data.concept_nodes))
    print(f"\nConcept nodes (Class/行当): {len(data.concept_nodes)}")


def load_milvus_vectors(exported_dir: str, data: V6GraphData) -> V6GraphData:
    """Load Milvus vector data and align with graph nodes.

    V6 spec §1.3:
      - jingju_timbre: 7,978 × 64d → 音频 (audio) nodes
      - jingju_image: 25,204 × 768d → 视颜剧照 (video still) nodes
      - jingju_image_b32: 25,204 × 512d → alternative image encoding
    """
    # Determine base path
    if not os.path.isabs(exported_dir):
        exported_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            exported_dir
        )

    # ── Load timbre vectors ──
    timbre_dir = os.path.join(exported_dir, 'jingju_timbre')
    timbre_pt = os.path.join(timbre_dir, 'jingju_timbre.pt')
    if os.path.exists(timbre_pt):
        tb = torch.load(timbre_pt, map_location='cpu')
        vectors = tb['vectors']  # [N, 64]
        node_ids = tb['node_id'].tolist()

        # Build feature matrix aligned with node indices
        N_nodes = data.num_nodes
        timbre_mat = torch.zeros(N_nodes, 64)

        for i, nid in enumerate(node_ids):
            if nid >= 0 and nid in data.node_id_to_idx:
                idx = data.node_id_to_idx[nid]
                timbre_mat[idx] = vectors[i]
                data.timbre_idx_to_node[i] = idx

        data.timbre_features = timbre_mat
        mapped = len(data.timbre_idx_to_node)
        print(f"Loaded timbre features: {mapped}/{len(node_ids)} mapped to graph nodes")

    # ── Load image vectors (Chinese-CLIP 768d) ──
    image_dir = os.path.join(exported_dir, 'jingju_image')
    image_pt = os.path.join(image_dir, 'jingju_image.pt')
    if os.path.exists(image_pt):
        im = torch.load(image_pt, map_location='cpu')
        vectors = im['vectors']  # [N, 768]
        node_ids = im['node_id'].tolist()

        N_nodes = data.num_nodes
        image_mat = torch.zeros(N_nodes, 768)

        for i, nid in enumerate(node_ids):
            if nid >= 0 and nid in data.node_id_to_idx:
                idx = data.node_id_to_idx[nid]
                image_mat[idx] = vectors[i]
                data.image_idx_to_node[i] = idx

        data.image_features = image_mat
        mapped = len(data.image_idx_to_node)
        print(f"Loaded image features (768d): {mapped}/{len(node_ids)} mapped to graph nodes")

    # ── Load image_b32 vectors (CLIP ViT-B-32 512d) ──
    b32_dir = os.path.join(exported_dir, 'jingju_image_b32')
    b32_pt = os.path.join(b32_dir, 'jingju_image_b32.pt')
    if os.path.exists(b32_pt):
        im_b32 = torch.load(b32_pt, map_location='cpu')
        vectors = im_b32['vectors']  # [N, 512]
        node_ids = im_b32['node_id'].tolist()

        N_nodes = data.num_nodes
        b32_mat = torch.zeros(N_nodes, 512)

        for i, nid in enumerate(node_ids):
            if nid >= 0 and nid in data.node_id_to_idx:
                idx = data.node_id_to_idx[nid]
                b32_mat[idx] = vectors[i]

        data.image_b32_features = b32_mat
        print(f"Loaded image features (512d): {len(vectors)} vectors")

    return data


def save_graph_data(data: V6GraphData, path: str):
    """Save V6GraphData to disk for transfer to remote GPU server."""
    os.makedirs(path, exist_ok=True)

    save_dict = {
        # Node mappings
        'node_id_to_idx': data.node_id_to_idx,
        'idx_to_node_id': data.idx_to_node_id,
        'idx_to_label': data.idx_to_label,
        'label_to_indices': dict(data.label_to_indices),
        'node_names': data.node_names,
        'node_unique_ids': data.node_unique_ids,
        'node_text_attrs': data.node_text_attrs,
        # Edge tensors
        'kg_edges': data.kg_edges,
        'onto_edges': data.onto_edges,
        'recog_edges': data.recog_edges,
        'alias_edges': data.alias_edges,
        'inv_edges': data.inv_edges,
        'aria_edges': data.aria_edges,
        'all_gnn_edges': data.all_gnn_edges,
        # Relations
        'rel_name_to_idx': data.rel_name_to_idx,
        'rel_idx_to_name': data.rel_idx_to_name,
        # Features
        'timbre_features': data.timbre_features,
        'image_features': data.image_features,
        'image_b32_features': data.image_b32_features,
        # Metadata
        'num_nodes': data.num_nodes,
        'num_relations': data.num_relations,
        'concept_nodes': data.concept_nodes,
    }

    torch.save(save_dict, os.path.join(path, 'graph_data.pt'))
    print(f"Graph data saved to {path}/graph_data.pt "
          f"({os.path.getsize(os.path.join(path, 'graph_data.pt')) / 1024**2:.1f} MB)")


def load_graph_data(path: str) -> V6GraphData:
    """Load V6GraphData from disk (alternative to Neo4j for remote training)."""
    filepath = os.path.join(path, 'graph_data.pt')
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Graph data not found at {filepath}")

    d = torch.load(filepath, map_location='cpu', weights_only=False)

    data = V6GraphData()
    data.node_id_to_idx = d['node_id_to_idx']
    data.idx_to_node_id = d['idx_to_node_id']
    data.idx_to_label = d['idx_to_label']
    data.label_to_indices = d['label_to_indices']
    data.node_names = d['node_names']
    data.node_unique_ids = d['node_unique_ids']
    data.node_text_attrs = d['node_text_attrs']

    for key in ['kg_edges', 'onto_edges', 'recog_edges', 'alias_edges',
                'inv_edges', 'aria_edges', 'all_gnn_edges']:
        val = d.get(key)
        setattr(data, key, val if val is not None else torch.zeros((0, 3), dtype=torch.long))

    data.rel_name_to_idx = d['rel_name_to_idx']
    data.rel_idx_to_name = d['rel_idx_to_name']
    data.num_nodes = d['num_nodes']
    data.num_relations = d['num_relations']
    data.concept_nodes = d['concept_nodes']

    for key in ['timbre_features', 'image_features', 'image_b32_features']:
        setattr(data, key, d.get(key))

    print(f"Graph data loaded: {data.num_nodes} nodes, {data.num_relations} relations")
    return data


def build_initial_features(data: V6GraphData, d: int = 128) -> torch.FloatTensor:
    """Build initial node features by projecting multi-modal features to d-dim.

    Group A (text-effective): audio (timbre + lyrics), play (plot)
      → timbre(64→d/2) + BGE-M3(1024→d/2) → d
    Group B (person): character, actor, author
      → ID embedding (learned, d)
    Group C (weak): 折子戏 / other low-degree nodes
      → bias + positional encoding from "属于" edge
    """
    N = data.num_nodes

    # Initialize with small random values for ID_emb learning
    features = torch.randn(N, d) * 0.01

    # ── Group A: Inject timbre features where available ──
    if data.timbre_features is not None:
        # Project timbre 64d → d via random projection (will be refined by trainable layer)
        timbre_proj = torch.randn(64, d) * 0.02
        timbre_feat = data.timbre_features @ timbre_proj
        mask = (data.timbre_features.abs().sum(dim=1) > 0).float().unsqueeze(1)
        features = features * (1 - mask) + timbre_feat * mask

    # ── Group A: Inject image features where available ──
    if data.image_features is not None:
        image_proj = torch.randn(768, d) * 0.02
        image_feat = data.image_features @ image_proj
        mask = (data.image_features.abs().sum(dim=1) > 0).float().unsqueeze(1)
        features = features * (1 - mask) + image_feat * mask

    # ── Normalize final features ──
    features = torch.nn.functional.normalize(features, p=2, dim=1) * 0.1

    return features


def build_train_val_test_splits(data: V6GraphData,
                                train_ratio: float = 0.8,
                                val_ratio: float = 0.1,
                                seed: int = 42) -> Dict[str, torch.LongTensor]:
    """Split KG edges into train/val/test sets.

    Returns dict with keys: 'train', 'val', 'test', 'aria_train', 'aria_val', 'aria_test'
    """
    torch.manual_seed(seed)

    def _split(edges, tr, vr):
        if edges.size(0) == 0:
            return edges, edges, edges
        n = edges.size(0)
        perm = torch.randperm(n)
        n_train = int(n * tr)
        n_val = int(n * vr)
        return edges[perm[:n_train]], edges[perm[n_train:n_train + n_val]], edges[perm[n_train + n_val:]]

    kg_train, kg_val, kg_test = _split(data.kg_edges, train_ratio, val_ratio)
    aria_train, aria_val, aria_test = _split(data.aria_edges, train_ratio, val_ratio)
    recog_train, recog_val, recog_test = _split(data.recog_edges, train_ratio, val_ratio)

    return {
        'kg_train': kg_train, 'kg_val': kg_val, 'kg_test': kg_test,
        'aria_train': aria_train, 'aria_val': aria_val, 'aria_test': aria_test,
        'recog_train': recog_train, 'recog_val': recog_val, 'recog_test': recog_test,
    }
