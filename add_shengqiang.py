import sys
sys.stdout.reconfigure(encoding='utf-8')
from neo4j import GraphDatabase

d = GraphDatabase.driver('bolt://localhost:7687', auth=('neo4j', 'h1he2li3'))

# User's target list
target = ['西皮', '二黄', '导板', '原板', '慢板', '快三眼', '二六板', '快二六板', '流水板', '快板', '散板', '摇板']

with d.session() as s:
    # Check existing
    existing = [r[0] for r in s.run('MATCH (n:唱腔) RETURN n.name')]
    print(f'现有({len(existing)}): {sorted(existing)}')

    missing = [t for t in target if t not in existing]
    extra = [e for e in existing if e not in target]
    print(f'缺失({len(missing)}): {missing}')
    print(f'非清单但已存在({len(extra)}): {extra}')

    # Add missing ones using MERGE to avoid duplicates
    for name in missing:
        s.run('MERGE (n:唱腔 {name: $name}) SET n.type = $type', name=name, type='唱腔')
        print(f'  已添加: {name}')

# Verify final state
with d.session() as s:
    cnt = s.run('MATCH (n:唱腔) RETURN count(*) AS c').single()['c']
    print(f'\n确认: 唱腔节点总数 = {cnt}')
    print('全部唱腔:')
    for r in s.run('MATCH (n:唱腔) RETURN n.name AS name ORDER BY n.name'):
        mark = ' ✓' if r['name'] in target else ' (+extra)'
        print(f'  {r["name"]}{mark}')

d.close()
print('\nDone.')
