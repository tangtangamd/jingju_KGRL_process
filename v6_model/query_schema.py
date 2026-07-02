"""Query Neo4j for full schema information."""
import sys
sys.stdout.reconfigure(encoding='utf-8')
from neo4j import GraphDatabase

d = GraphDatabase.driver('bolt://localhost:7687', auth=('neo4j', 'h1he2li3'))

with d.session() as s:
    print('=== Node Labels & Counts ===')
    labels = [r['label'] for r in s.run('CALL db.labels()')]
    for lbl in labels:
        cnt = s.run(f'MATCH (n) WHERE $lbl IN labels(n) RETURN count(n) AS cnt', lbl=lbl).single()['cnt']
        print(f'  {lbl}: {cnt}')

    print('\n=== Relationship Types & Counts ===')
    rel_types = [r['relationshipType'] for r in s.run('CALL db.relationshipTypes()')]
    for rel in rel_types:
        cnt = s.run('MATCH ()-[r]->() WHERE type(r)=$rel RETURN count(r) AS cnt', rel=rel).single()['cnt']
        print(f'  {rel}: {cnt}')

    # Sample some nodes to understand properties
    print('\n=== Sample: 行当 (Role-type) nodes ===')
    for r in s.run("MATCH (n:行当) RETURN n.name AS name, n.unique_id AS uid LIMIT 5"):
        print(f'  name={r["name"]}, uid={r["uid"]}')

    print('\n=== Sample: 音频 (Audio) nodes ===')
    for r in s.run("MATCH (n:音频) RETURN labels(n) AS lbls, keys(n) AS props LIMIT 3"):
        print(f'  labels={r["lbls"]}, props={r["props"]}')

    print('\n=== Sample: 视频剧照 (Video Stills) nodes ===')
    for r in s.run("MATCH (n:视频剧照) RETURN labels(n) AS lbls, keys(n) AS props LIMIT 3"):
        print(f'  labels={r["lbls"]}, props={r["props"]}')

    print('\n=== Sample: IS_A relationships ===')
    for r in s.run("MATCH (a)-[r:IS_A]->(b) RETURN a.name AS child, b.name AS parent LIMIT 48"):
        print(f'  {r["child"]} -> {r["parent"]}')

    print('\n=== Sample: a_识别 relationships ===')
    for r in s.run("MATCH (a)-[r:a_识别]->(b) RETURN labels(a) AS a_lbl, labels(b) AS b_lbl, count(*) AS cnt LIMIT 5"):
        print(f'  {r["a_lbl"]} -[a_识别]-> {r["b_lbl"]}: {r["cnt"]}')

d.close()
print('\nDone.')
