"""
Export Milvus vector data to local files.
Parses Parquet-format data from insert_log binary files (no server required).

Strategy:
  1. Read vectors from Parquet-embedded binlog files via pyarrow
  2. Read metadata from scalar field binlog files
  3. Align and save locally as .pt and .npy
"""
import sys, os, json
sys.stdout.reconfigure(encoding='utf-8')

import numpy as np
import torch
import pyarrow.parquet as pq
import pyarrow as pa

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exported_data')
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA_BASE = 'd:/milvus_data/data'


def read_parquet_from_binlog(filepath):
    """Extract and parse embedded Parquet data from a Milvus binlog file."""
    with open(filepath, 'rb') as f:
        raw = f.read()

    pos1 = raw.find(b'PAR1')
    pos2 = raw.rfind(b'PAR1')
    if pos1 == -1 or pos2 == -1:
        return None

    parquet_bytes = raw[pos1:pos2 + 4]
    buf = pa.BufferReader(parquet_bytes)
    return pq.read_table(buf)


def read_field_data(seg_path, field_id):
    """Read all data for a specific field in a segment."""
    field_path = os.path.join(seg_path, field_id)
    if not os.path.isdir(field_path):
        return None

    tables = []
    for fname in sorted(os.listdir(field_path)):
        fpath = os.path.join(field_path, fname)
        table = read_parquet_from_binlog(fpath)
        if table is not None and len(table) > 0:
            tables.append(table)

    if tables:
        return pa.concat_tables(tables)
    return None


def collect_segments(insert_log_dir, target_coll_id):
    """Find all segments with data for a collection."""
    segments = []
    coll_path = os.path.join(insert_log_dir, target_coll_id)
    if not os.path.isdir(coll_path):
        return segments

    for part_id in sorted(os.listdir(coll_path)):
        part_path = os.path.join(coll_path, part_id)
        if not os.path.isdir(part_path):
            continue
        for seg_id in sorted(os.listdir(part_path)):
            seg_path = os.path.join(part_path, seg_id)
            if not os.path.isdir(seg_path):
                continue
            # Check if any field has actual data (>1KB)
            has_data = False
            for field_id in os.listdir(seg_path):
                field_path = os.path.join(seg_path, field_id)
                if os.path.isdir(field_path):
                    total = sum(os.path.getsize(os.path.join(field_path, f))
                               for f in os.listdir(field_path))
                    if total > 0:
                        has_data = True
                        break
            if has_data:
                segments.append(seg_path)
    return segments


def extract_vectors_from_segments(segments, target_field_id, dim):
    """Extract vector data from all segments."""
    all_vectors = []
    total_files = 0

    for seg_path in segments:
        if target_field_id:
            fields_to_check = [target_field_id]
        else:
            # Find the vector field (largest fixed_size_binary field)
            field_sizes = {}
            for fid in os.listdir(seg_path):
                fp = os.path.join(seg_path, fid)
                if os.path.isdir(fp):
                    total = sum(os.path.getsize(os.path.join(fp, f))
                               for f in os.listdir(fp))
                    field_sizes[fid] = total
            fields_to_check = [fid for fid, sz in field_sizes.items()
                              if sz >= dim * 4 * 10]

        for field_id in fields_to_check:
            table = read_field_data(seg_path, field_id)
            if table is None or len(table) == 0:
                continue

            col = table.column('val')
            col_type = col.type

            # Check if this is a vector field (fixed_size_binary)
            if not pa.types.is_fixed_size_binary(col_type):
                continue

            byte_width = col_type.byte_width
            expected_bytes = dim * 4
            if byte_width != expected_bytes:
                continue

            # Convert fixed_size_binary to numpy float32
            binary_data = col.to_pylist()
            raw_bytes = b''.join(binary_data)
            vecs = np.frombuffer(raw_bytes, dtype=np.float32).reshape(len(binary_data), dim)

            if len(vecs) > 0:
                all_vectors.append(vecs)
                total_files += 1
                print("    seg {} field={}: {} vectors".format(
                    os.path.basename(seg_path)[:16], field_id, len(vecs)), flush=True)

    if all_vectors:
        result = np.concatenate(all_vectors, axis=0).astype(np.float32)
        print("  Total: {} vectors from {} segments".format(result.shape[0], total_files), flush=True)
        return result
    return None


def read_metadata_from_segments(segments, field_specs):
    """Read scalar metadata fields from segments.

    field_specs: dict mapping field_id (str) -> column name
    Returns: dict mapping column_name -> list of values
    """
    metadata = {name: [] for name in field_specs.values()}
    field_names = {fid: name for fid, name in field_specs.items()}

    for seg_path in segments:
        for field_id, col_name in field_specs.items():
            table = read_field_data(seg_path, field_id)
            if table is None:
                continue
            col = table.column('val')
            values = col.to_pylist()
            metadata[col_name].extend(values)

    return metadata


# ═══════════════════════════════════════════════════════════════
# Collection configurations
# ═══════════════════════════════════════════════════════════════

COLLECTIONS_CONFIG = [
    {
        'name': 'jingju_timbre',
        'dim': 64,
        'insert_log_coll': '465904386316723908',
        'insert_log_field': '109',
        # Field ID -> column name mapping for metadata
        'meta_fields': {
            '108': 'node_id',
            '102': 'type',
            '104': 'title',
            '107': 'coarse_label',
        },
        'id_field': '101',  # UUID field
    },
    {
        'name': 'jingju_image',
        'dim': 768,
        'insert_log_coll': '466105304765141848',
        'insert_log_field': '104',
        'meta_fields': {
            '102': 'node_id',
            '105': 'type',
            '103': 'image_path',
        },
        'id_field': '101',
    },
    {
        'name': 'jingju_image_b32',
        'dim': 512,
        'insert_log_coll': '466122473218790617',
        'insert_log_field': '104',
        'meta_fields': {
            '102': 'node_id',
            '105': 'type',
            '103': 'image_path',
        },
        'id_field': '101',
    },
]

insert_log_dir = os.path.join(DATA_BASE, 'insert_log')

# ═══════════════════════════════════════════════════════════════
# Main Export
# ═══════════════════════════════════════════════════════════════

for col_cfg in COLLECTIONS_CONFIG:
    col_name = col_cfg['name']
    dim = col_cfg['dim']

    print("\n" + "=" * 70, flush=True)
    print("Exporting: {} (dim={})".format(col_name, dim), flush=True)
    print("=" * 70, flush=True)

    # Step 1: Collect all segments
    print("\n[Step 1] Finding segments...", flush=True)
    segments = collect_segments(insert_log_dir, col_cfg['insert_log_coll'])
    print("  Found {} data segments".format(len(segments)), flush=True)

    if not segments:
        print("  FAILED: no segments found. Skipping.", flush=True)
        continue

    # Step 2: Extract vectors
    print("\n[Step 2] Reading vectors from segment files...", flush=True)
    vectors_np = extract_vectors_from_segments(
        segments,
        target_field_id=col_cfg.get('insert_log_field'),
        dim=dim)

    if vectors_np is None or len(vectors_np) == 0:
        print("  FAILED: no vectors extracted. Skipping.", flush=True)
        continue

    count = len(vectors_np)
    print("  Extracted {} vectors of dim {}".format(count, vectors_np.shape[1]), flush=True)

    # Step 3: Read metadata from scalar fields
    print("\n[Step 3] Reading metadata...", flush=True)
    all_meta = read_metadata_from_segments(segments, col_cfg['meta_fields'])

    # Read unique_id field
    id_field_name = 'unique_id'
    id_table = None
    if 'id_field' in col_cfg:
        id_values = []
        for seg_path in segments:
            table = read_field_data(seg_path, col_cfg['id_field'])
            if table is not None:
                col = table.column('val')
                id_values.extend(col.to_pylist())
        if id_values:
            all_meta[id_field_name] = id_values

    # Print metadata stats
    for k, v in all_meta.items():
        print("  {}: {} values".format(k, len(v)), flush=True)

    # Step 4: Align data
    print("\n[Step 4] Aligning vectors and metadata...", flush=True)
    meta_count = len(next(iter(all_meta.values()))) if all_meta else 0

    if meta_count > 0 and meta_count != count:
        print("  Count mismatch: vectors={}, metadata={}".format(count, meta_count), flush=True)
        min_c = min(count, meta_count)
        vectors_np = vectors_np[:min_c]
        for k in all_meta:
            all_meta[k] = all_meta[k][:min_c]
        count = min_c
        print("  Truncated to {} entries".format(min_c), flush=True)
    else:
        print("  All aligned: {} entries".format(count), flush=True)

    # Step 5: Save
    print("\n[Step 5] Saving...", flush=True)

    # Build unique_id list and node_id list
    all_ids = all_meta.pop('unique_id', list(range(count)))
    all_node_ids = all_meta.pop('node_id', [-1] * count)

    # Convert node_ids to int if they're strings
    if all_node_ids and isinstance(all_node_ids[0], str):
        all_node_ids = [int(x) if x else -1 for x in all_node_ids]

    save_pt = os.path.join(OUTPUT_DIR, '{}.pt'.format(col_name))
    torch.save({
        'unique_id': all_ids,
        'node_id': torch.tensor(all_node_ids, dtype=torch.long),
        'vectors': torch.from_numpy(vectors_np),
        'extra': all_meta,
    }, save_pt)
    print("  {} ({:.1f} MB)".format(save_pt, os.path.getsize(save_pt) / 1024 ** 2), flush=True)

    save_npy = os.path.join(OUTPUT_DIR, '{}_vectors.npy'.format(col_name))
    np.save(save_npy, vectors_np)
    print("  {} ({:.1f} MB)".format(save_npy, os.path.getsize(save_npy) / 1024 ** 2), flush=True)

    id_map = [{'unique_id': all_ids[i], 'node_id': int(all_node_ids[i])}
              for i in range(count)]
    meta_path = os.path.join(OUTPUT_DIR, '{}_ids.json'.format(col_name))
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(id_map, f, ensure_ascii=False)
    print("  {} ({:.1f} MB)".format(meta_path, os.path.getsize(meta_path) / 1024 ** 2), flush=True)

print("\n" + "=" * 70, flush=True)
print("Export complete. Files:", flush=True)
total_mb = 0
for f in sorted(os.listdir(OUTPUT_DIR)):
    mb = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / 1024 ** 2
    total_mb += mb
    print("  {} ({:.1f} MB)".format(f, mb), flush=True)
print("  Total: {:.1f} MB".format(total_mb), flush=True)
