"""
Test: query Milvus vector by unique_id (from 剧照 label).
Tests whether the empty localStorage.path fix works.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from neo4j import GraphDatabase
from pymilvus import connections, Collection

# Get a target unique_id from Neo4j
print("Getting unique_id from Neo4j...", flush=True)
d = GraphDatabase.driver('bolt://localhost:7687', auth=('neo4j', 'h1he2li3'))
with d.session() as s:
    r = s.run("MATCH (n:剧照) WHERE n.unique_id IS NOT NULL "
               "RETURN n.unique_id AS uid, n.node_id AS nid LIMIT 3")
    targets = [{'uid': row['uid'], 'nid': row['nid']} for row in r]
d.close()

if not targets:
    print("No 剧照 with unique_id found!")
    sys.exit(1)

for t in targets:
    print(f"  uid={t['uid']}, node_id={t['nid']}")
target_uid = targets[0]['uid']
print(f"\nTesting with: {target_uid}")

# Connect Milvus
print("\nConnecting to Milvus...", flush=True)
connections.connect(alias="default", host="localhost", port="19530", timeout=10)
print("Connected.", flush=True)

# Test jingju_image (which has 剧照 entities)
col_name = 'jingju_image'
vec_field = 'image_embedding'
dim = 768

col = Collection(col_name)
col.load()

# --- TEST 1: Scalar-only query (should work) ---
print(f"\n[Test 1] Scalar query by unique_id...", flush=True)
try:
    r = col.query(expr=f'unique_id == "{target_uid}"',
                   output_fields=['unique_id', 'node_id', 'type', 'image_path'], limit=1)
    if r:
        print(f"  OK: node_id={r[0].get('node_id')}, type={r[0].get('type')}")
        print(f"  image_path={r[0].get('image_path')}")
    else:
        print(f"  Not found in jingju_image")
except Exception as e:
    print(f"  ERROR: {e}")

# --- TEST 2: Query WITH vector field (the KEY test!) ---
print(f"\n[Test 2] Query WITH vector field (tests path fix)...", flush=True)
try:
    r = col.query(expr=f'unique_id == "{target_uid}"',
                   output_fields=['unique_id', vec_field], limit=1)
    if r:
        vec = r[0].get(vec_field)
        if vec is not None and len(vec) > 0:
            print(f"  SUCCESS!!! Vector dim={len(vec)}")
            print(f"  First 10 values: {[round(v, 6) for v in vec[:10]]}")
            print(f"  localStorage.path empty string fix WORKS!")
        else:
            print(f"  Result found but vector is None/empty")
    else:
        print(f"  Not found")
except Exception as e:
    print(f"  ERROR: {str(e)[:400]}")

# --- TEST 3: Search with expr ---
print(f"\n[Test 3] Search with unique_id filter...", flush=True)
try:
    dummy = [[0.0] * dim]
    results = col.search(data=dummy, anns_field=vec_field,
                         param={'metric_type': 'IP', 'params': {'nprobe': 16}},
                         limit=1, expr=f'unique_id == "{target_uid}"')
    hits = results[0]
    if hits:
        hit = hits[0]
        print(f"  Found: distance={hit.distance:.6f}")
        try:
            vec = hit.entity.get(vec_field)
            if vec is not None:
                print(f"  Vector from search: dim={len(vec)}")
                print(f"  First 10: {[round(v, 6) for v in vec[:10]]}")
            else:
                print(f"  Vector from search: None")
        except Exception as e:
            print(f"  get() error: {str(e)[:200]}")
    else:
        print(f"  No search results")
except Exception as e:
    print(f"  ERROR: {str(e)[:400]}")

connections.disconnect("default")
print("\nDone.")
