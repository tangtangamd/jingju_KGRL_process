import torch, sys, collections
sys.path.insert(0, '/tmp/v6_work')
from v6_model.data_loader import load_graph_data

data = load_graph_data('/home/u202420081000091/v6_training/graph_export')

idx_to_name = {v: k for k, v in data.rel_name_to_idx.items()}
rel_counts = collections.Counter()

for edge_set_name, edge_set in [
    ('kg', data.kg_edges),
    ('onto', data.onto_edges),
    ('recog', data.recog_edges),
    ('aria', data.aria_edges),
    ('alias', data.alias_edges),
    ('inv', data.inv_edges),
]:
    if edge_set is not None and edge_set.size(0) > 0:
        for rid in edge_set[:, 1].tolist():
            name = idx_to_name.get(rid, 'UNK_{}'.format(rid))
            rel_counts[name] += 1

print('=== Edge counts by relation ===')
total = 0
for name, cnt in sorted(rel_counts.items(), key=lambda x: -x[1]):
    print('  {}: {:,}'.format(name, cnt))
    total += cnt
print('\nTotal edges (all types): {:,}'.format(total))

targets = ['a_识别', 'i_识别', 't_对应']
target_total = sum(rel_counts.get(t, 0) for t in targets)
print('\nTarget relations:')
for t in targets:
    print('  {}: {:,}'.format(t, rel_counts.get(t, 0)))
print('Sum of 3 target relations: {:,}'.format(target_total))
print('Remaining after removal: {:,}'.format(total - target_total))

print('\n=== Remaining relations (sorted) ===')
for name, cnt in sorted(rel_counts.items(), key=lambda x: -x[1]):
    if name not in targets:
        print('  {}: {:,}'.format(name, cnt))
