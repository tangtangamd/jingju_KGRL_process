"""
Quick Neo4j schema check: find labels and properties.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from neo4j import GraphDatabase

d = GraphDatabase.driver('bolt://localhost:7687', auth=('neo4j', 'h1he2li3'))

with d.session() as s:
    # List all node labels
    print("=== Node Labels ===")
    for r in s.run("CALL db.labels()"):
        print(f"  {r['label']}")

    # Find labels that have unique_id
    print("\n=== Labels with unique_id property ===")
    for r in s.run("""
        MATCH (n)
        WHERE n.unique_id IS NOT NULL
        RETURN DISTINCT labels(n) AS labels, count(*) AS cnt
        ORDER BY cnt DESC
        LIMIT 20
    """):
        print(f"  {r['labels']}: {r['cnt']} nodes")

    # Check image-related labels
    print("\n=== Image-related nodes (sample) ===")
    for r in s.run("""
        MATCH (n)
        WHERE any(label IN labels(n) WHERE label CONTAINS '像')
           OR any(label IN labels(n) WHERE label CONTAINS 'image')
           OR any(label IN labels(n) WHERE label CONTAINS '图片')
           OR any(label IN labels(n) WHERE label CONTAINS 'Image')
        RETURN DISTINCT labels(n) AS labels, count(*) AS cnt
        LIMIT 20
    """):
        print(f"  {r['labels']}: {r['cnt']} nodes")

    # Get one node with unique_id, any label
    print("\n=== Sample node with unique_id ===")
    for r in s.run("""
        MATCH (n)
        WHERE n.unique_id IS NOT NULL
        RETURN labels(n) AS labels, n.unique_id AS uid, keys(n) AS props
        LIMIT 3
    """):
        print(f"  labels: {r['labels']}")
        print(f"  uid: {r['uid']}")
        print(f"  props: {r['props']}")
        print()

d.close()
print("Done.")
