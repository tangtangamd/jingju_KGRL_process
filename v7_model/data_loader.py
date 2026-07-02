"""
V7 data loader extensions — virtual edge classification, role_type extraction,
and rdf_type edge synthesis on top of V6GraphData.

Pipeline (applied after V6 loads graph from Neo4j or cache):
  1. classify_virtual_edges(data)  — separate E_VIRTUAL from KG edges
  2. extract_role_types(data)      — derive node_role_type_id from virtual edges
  3. add_rdf_type_to_gnn(data)     — TBox↔ABox bridge + update GNN edges
  4. identify_inverse_pairs(data)  — V7 IS_INVERSE parameter sharing
"""
import torch
from collections import defaultdict
from typing import Dict, List
from v6_model.data_loader import V6GraphData


# V7: E_VIRTUAL classification — edges that are AI recognition results, not real KG facts
E_VIRTUAL = {'i_识别', 'a_识别', 't_对应'}


def classify_virtual_edges(data: V6GraphData) -> V6GraphData:
    """Separate virtual edges (AI recognition) from real KG edges.

    Before (V6 R4):
      - i_识别, a_识别 → recog_edges (InfoNCE)
      - t_对应 → kg_edges (GNN message passing)

    After (V7):
      - i_识别, a_识别, t_对应 → virtual_edges (non-GNN, non-InfoNCE)
      - virtual_edges only used for role_type extraction (§1.5)
      - L_recog removed (§3.4); AI recognition output not used as training target
    """
    idx_to_name = data.rel_idx_to_name
    virtual_rel_ids = set()
    for rid, rname in idx_to_name.items():
        if rname in E_VIRTUAL:
            virtual_rel_ids.add(int(rid))

    if not virtual_rel_ids:
        print("  (no virtual edges found, skipping)")
        data.virtual_edges = torch.zeros((0, 3), dtype=torch.long)
        return data

    print(f"Virtual relation IDs: {sorted(virtual_rel_ids)} → "
          f"{[idx_to_name.get(i) for i in sorted(virtual_rel_ids)]}")

    virtual_parts = []

    # Extract t_对应 from kg_edges (it falls into kg_edges in V6 R4)
    if data.kg_edges.size(0) > 0:
        v_mask = torch.zeros(data.kg_edges.size(0), dtype=torch.bool)
        for vid in virtual_rel_ids:
            v_mask = v_mask | (data.kg_edges[:, 1] == vid)
        if v_mask.any():
            virtual_parts.append(data.kg_edges[v_mask])
            data.kg_edges = data.kg_edges[~v_mask]
            print(f"  Moved {v_mask.sum().item()} virtual edges from kg_edges")

    # Copy i_识别, a_识别 from recog_edges to virtual_edges (V7: no longer used for InfoNCE)
    if data.recog_edges.size(0) > 0:
        v_mask = torch.zeros(data.recog_edges.size(0), dtype=torch.bool)
        for vid in virtual_rel_ids:
            v_mask = v_mask | (data.recog_edges[:, 1] == vid)
        if v_mask.any():
            virtual_parts.append(data.recog_edges[v_mask])

    data.virtual_edges = (torch.cat(virtual_parts, dim=0) if virtual_parts
                          else torch.zeros((0, 3), dtype=torch.long))
    print(f"  Virtual edges total: {data.virtual_edges.size(0)}")

    # Rebuild all_gnn_edges without virtual edges
    _rebuild_gnn_edges(data)

    return data


def _rebuild_gnn_edges(data: V6GraphData):
    """Rebuild all_gnn_edges: kg + onto + inverses + self-loops (no virtual, no rdf_type yet).

    Relation index space (matching V6 _build_gnn_edge_set convention):
      0 .. N-1    original relation types
      N           self-loop (reserved, same as V6)
      N+r         inverse of relation r (offset = N, NOT num_rels)

    num_relations (after V6 _build_gnn_edge_set) = N + 1.
    We subtract 1 to recover N as the base offset, matching V6 convention.
    This leaves N+1 free for rdf_type in add_rdf_type_to_gnn.
    """
    # Recover original relation count N (V6 incremented num_relations for self-loop)
    num_base_rels = data.num_relations - 1

    def invert(edges, nr):
        if edges is None or edges.size(0) == 0:
            return torch.zeros((0, 3), dtype=torch.long)
        inv = torch.stack([edges[:, 2], edges[:, 1] + nr, edges[:, 0]], dim=1)
        return inv

    parts = []
    if data.kg_edges.size(0) > 0:
        parts.append(data.kg_edges)
    if data.onto_edges.size(0) > 0:
        parts.append(data.onto_edges)
    if data.kg_edges.size(0) > 0:
        parts.append(invert(data.kg_edges, num_base_rels))
    if data.onto_edges.size(0) > 0:
        parts.append(invert(data.onto_edges, num_base_rels))

    self_loops = torch.tensor(
        [(i, num_base_rels, i) for i in range(data.num_nodes)], dtype=torch.long
    )
    parts.append(self_loops)

    old_count = data.all_gnn_edges.size(0) if data.all_gnn_edges is not None else 0
    data.all_gnn_edges = torch.cat(parts, dim=0)
    print(f"  GNN edges rebuilt: {old_count} → {data.all_gnn_edges.size(0)} "
          f"(removed virtual edges from message passing)")


def extract_role_types(data: V6GraphData) -> V6GraphData:
    """Extract role_type attributes from virtual edges.

    Virtual edge semantics:
      (媒体节点) -[i_识别/a_识别/t_对应]-> (行当节点)
      → head node's role_type = tail node's name

    E.g., (音频_A) -[i_识别]-> (行当_青衣) → node[音频_A].role_type = '青衣'
    """
    if not hasattr(data, 'virtual_edges') or data.virtual_edges is None:
        data.virtual_edges = torch.zeros((0, 3), dtype=torch.long)
    if data.virtual_edges.size(0) == 0:
        data.role_type_names = []
        data.node_role_type_id = {}
        data.num_role_types = 0
        return data

    role_name_set = set()
    node_role_map: Dict[int, str] = {}

    for h, r, t in data.virtual_edges.tolist():
        tail_name = data.node_names.get(int(t), '')
        if tail_name:
            role_name_set.add(tail_name)
            if int(h) not in node_role_map:
                node_role_map[int(h)] = tail_name

    data.role_type_names = sorted(role_name_set)
    role_name_to_id = {name: i for i, name in enumerate(data.role_type_names)}
    data.num_role_types = len(data.role_type_names)
    data.node_role_type_id = {
        node_idx: role_name_to_id[name]
        for node_idx, name in node_role_map.items()
    }

    print(f"\nRole types extracted from virtual edges: {data.num_role_types}")
    for name, rid in sorted(role_name_to_id.items(),
                            key=lambda x: -list(node_role_map.values()).count(x[0])):
        count = list(node_role_map.values()).count(name)
        print(f"  {name} (id={rid}): {count} nodes")
    return data


def build_role_type_class_mapping(data: V6GraphData) -> Dict[int, int]:
    """Map each role_type_id to its corresponding 行当 Class node index.

    role_type_names (e.g. '青衣', '老生') are extracted from virtual edge tails
    (§1.5). Each name corresponds to a 行当 Class concept node. This mapping
    enables role_type scatter_mean: h_{Class"青衣"} = mean of all media nodes
    annotated with role_type '青衣'.

    Returns:
        Dict[role_type_id, class_node_idx]
        Missing mappings (no Class node found) are excluded.
    """
    if not hasattr(data, 'role_type_names') or not data.role_type_names:
        return {}

    # Build name → class_node lookup for 行当 concept nodes
    concept_set = set(data.concept_nodes)
    name_to_class = {}
    for c_idx in concept_set:
        name = data.node_names.get(c_idx, '')
        label = data.idx_to_label.get(c_idx, '')
        if label == '行当' and name:
            name_to_class[name] = c_idx

    mapping = {}
    for rt_id, rt_name in enumerate(data.role_type_names):
        if rt_name in name_to_class:
            mapping[rt_id] = name_to_class[rt_name]

    if mapping:
        print(f"\nRole type → Class node mapping: {len(mapping)}/{len(data.role_type_names)}")
        for rt_id, c_idx in sorted(mapping.items(), key=lambda x: x[0]):
            print(f"  role_type[{rt_id}]='{data.role_type_names[rt_id]}' → node[{c_idx}]")
    else:
        print("  Warning: no role_type → Class node mappings found")

    return mapping


def build_rdf_type_edges(data: V6GraphData) -> torch.LongTensor:
    """Build rdf_type edges: each non-Class instance → its Class node.

    For each node i with label L, if there's a concept node named L:
      create edge (i, rel_rdf_type, concept_idx)
    """
    concept_set = set(data.concept_nodes)

    label_to_concept = {}
    for c_idx in data.concept_nodes:
        # Match concept node name (e.g. '角色') against instance node label (e.g. '角色')
        name = data.node_names.get(c_idx, '')
        if name and name not in label_to_concept:
            label_to_concept[name] = c_idx

    edges = []
    rdf_type_rel = data.num_relations

    for i in range(data.num_nodes):
        if i in concept_set:
            continue
        label = data.idx_to_label.get(i, '')
        c_idx = label_to_concept.get(label)
        if c_idx is not None:
            edges.append([i, rdf_type_rel, c_idx])

    if edges:
        return torch.tensor(edges, dtype=torch.long)
    return torch.zeros((0, 3), dtype=torch.long)


def add_rdf_type_to_gnn(data: V6GraphData, config=None) -> V6GraphData:
    """Build rdf_type edges for non-parametric scatter_mean aggregation.

    V7 design: rdf_type edges express deterministic ontology membership.
    They are NOT added to all_gnn_edges (RGAT attention) because:
      - Learning to attend "which instances belong to Class X" is semantically wrong
      - 25K+ in-degree at Class nodes causes RGAT gradient explosion
    Instead, they are used in V7Model.encode() via scatter_mean pooling:
      h_Class = mean(h_instance1, ..., h_instanceN)

    Stores rdf_type_edges: [instance_idx, placeholder, class_idx]
    """
    rdf_edges = build_rdf_type_edges(data)
    if rdf_edges.size(0) == 0:
        print("rdf_type: no edges generated")
        data.rdf_type_edges = rdf_edges
        return data

    # Count per label (before dropping relation column)
    label_counts = defaultdict(int)
    for h, r, t in rdf_edges.tolist():
        label_counts[data.idx_to_label.get(int(h), '?')] += 1

    # Store for scatter_mean: [instance_idx, class_idx] (drop relation column)
    data.rdf_type_edges = rdf_edges[:, [0, 2]]

    gnn_before = data.all_gnn_edges.size(0)
    print(f"\nrdf_type edges: {data.rdf_type_edges.size(0)} (scatter_mean, NOT in GNN)")
    print(f"  GNN edges unchanged: {gnn_before} (rdf_type handled separately)")
    for lbl, cnt in sorted(label_counts.items(), key=lambda x: -x[1]):
        print(f"  {lbl} → Class/{lbl}: {cnt}")
    return data


def identify_inverse_pairs(data: V6GraphData, inverse_rel_pairs) -> V6GraphData:
    """Store inverse relation name pairs for IS_INVERSE parameter sharing."""
    data.inverse_rel_pairs = []
    for n1, n2 in inverse_rel_pairs:
        if n1 in data.rel_name_to_idx and n2 in data.rel_name_to_idx:
            data.inverse_rel_pairs.append((n1, n2))
    if data.inverse_rel_pairs:
        print(f"Inverse relation pairs: {data.inverse_rel_pairs}")
    return data
