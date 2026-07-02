"""
Verify: lookup a vector by unique_id from exported data.
Tests the binary-parsing solution end-to-end.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

import torch
import numpy as np
import os, json

EXPORT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exported_data')

# Step 1: Get a unique_id from Neo4j
print("=" * 60)
print("Step 1: Get unique_id from Neo4j")
print("=" * 60)

from neo4j import GraphDatabase
d = GraphDatabase.driver('bolt://localhost:7687', auth=('neo4j', 'h1he2li3'))
with d.session() as s:
    r = s.run("MATCH (n:剧照) WHERE n.unique_id IS NOT NULL "
               "RETURN n.unique_id AS uid LIMIT 3")
    targets = [row['uid'] for row in r]
d.close()

target_uid = targets[0]
print(f"  Target: {target_uid}")

# Step 2: Lookup in exported data
print("\n" + "=" * 60)
print("Step 2: Lookup vector in exported data")
print("=" * 60)

for name in ['jingju_image', 'jingju_image_b32']:
    pt_path = os.path.join(EXPORT_DIR, f'{name}.pt')
    if not os.path.exists(pt_path):
        pt_path = os.path.join(EXPORT_DIR, name, f'{name}.pt')
    if not os.path.exists(pt_path):
        print(f"  {name}.pt not found, skipping")
        continue

    data = torch.load(pt_path, map_location='cpu')
    vectors = data['vectors']
    unique_ids = data['unique_id']
    node_ids = data['node_id']

    print(f"\n  [{name}] {len(unique_ids)} entities, vectors shape={list(vectors.shape)}")

    # Search by unique_id
    found = False
    for i, uid in enumerate(unique_ids):
        if uid == target_uid:
            vec = vectors[i]
            nid = node_ids[i]
            print(f"  Found at index {i}:")
            print(f"    unique_id: {uid}")
            print(f"    node_id:   {nid.item()}")
            print(f"    vector:    dim={len(vec)}, dtype={vec.dtype}")
            print(f"    values:    mean={vec.mean():.6f}, std={vec.std():.6f}")
            print(f"    range:     [{vec.min():.6f}, {vec.max():.6f}]")
            print(f"    first 8:   {[round(v, 6) for v in vec[:8].tolist()]}")
            found = True
            break

    if not found:
        print(f"  NOT found in this collection")

# Step 3: Verify data integrity
print("\n" + "=" * 60)
print("Step 3: Data integrity check")
print("=" * 60)

for name in ['jingju_timbre', 'jingju_image', 'jingju_image_b32']:
    pt_path = os.path.join(EXPORT_DIR, f'{name}.pt')
    if not os.path.exists(pt_path):
        pt_path = os.path.join(EXPORT_DIR, name, f'{name}.pt')
    if not os.path.exists(pt_path):
        continue

    data = torch.load(pt_path, map_location='cpu')
    vecs = data['vectors']
    uids = data['unique_id']
    nids = data['node_id']

    # Basic checks
    n_nan = torch.isnan(vecs).sum().item()
    n_inf = torch.isinf(vecs).sum().item()

    print(f"\n  [{name}]")
    print(f"    Entities:  {len(uids)}")
    print(f"    Vectors:   {list(vecs.shape)}")
    print(f"    NaN:       {n_nan}")
    print(f"    Inf:       {n_inf}")
    print(f"    Mean abs:  {vecs.abs().mean():.6f}")
    print(f"    Std:       {vecs.std():.6f}")
    print(f"    node_id:   min={nids.min().item()}, max={nids.max().item()}")

print("\nDone.")
