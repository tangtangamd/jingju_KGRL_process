"""Extract vectors from Milvus binlog files - v2 with relaxed validation."""
import struct, numpy as np, os, json, glob

def extract_vectors_bruteforce(raw, dim, max_abs_threshold=100.0):
    """Brute-force scan for valid vectors with configurable threshold."""
    fsize = len(raw)
    vec_bytes = dim * 4
    if fsize < vec_bytes * 10:
        return None

    best_vectors = None
    best_count = 0

    # Scan offsets in first 16KB
    scan_range = min(16384, fsize - vec_bytes * 5)
    for offset in range(0, scan_range, 4):
        remaining = fsize - offset
        remaining = remaining - (remaining % 4)
        if remaining < vec_bytes:
            continue

        floats = np.frombuffer(raw[offset:offset + remaining], dtype=np.float32)
        n = len(floats) // dim
        if n < 5:
            continue

        data = floats[:n * dim].reshape(n, dim)
        valid_mask = (
            ~np.any(np.isnan(data), axis=1) &
            ~np.any(np.isinf(data), axis=1) &
            (np.max(np.abs(data), axis=1) < max_abs_threshold) &
            (np.std(data, axis=1) > 1e-8)  # not all-same-value
        )
        n_valid = int(valid_mask.sum())

        if n_valid > best_count:
            best_count = n_valid
            best_vectors = data[valid_mask].copy()

    return best_vectors.astype(np.float32) if best_vectors is not None and len(best_vectors) > 0 else None


def read_vectors_from_insert_log(base_dir, dim, coll_id, field_id):
    """Read all vector files for a collection/field combination."""
    field_pattern = os.path.join(base_dir, 'insert_log', coll_id, '*', '*', field_id, '*')
    files = sorted(glob.glob(field_pattern))

    if not files:
        print(f'  No files found for {coll_id}/{field_id}')
        return None

    all_vectors = []
    total_files = 0

    for log_path in files:
        fsize = os.path.getsize(log_path)
        if fsize < dim * 4 * 10:
            continue

        with open(log_path, 'rb') as f:
            raw = f.read()

        # Try multiple thresholds
        best_vecs = None
        for threshold in [20.0, 50.0, 100.0, 500.0]:
            vecs = extract_vectors_bruteforce(raw, dim, max_abs_threshold=threshold)
            if vecs is not None and (best_vecs is None or len(vecs) > len(best_vecs)):
                best_vecs = vecs

        if best_vecs is not None and len(best_vecs) > 0:
            all_vectors.append(best_vecs)
            total_files += 1
            print(f'    {os.path.basename(log_path)[:16]}: {len(best_vecs)} vectors')

    if all_vectors:
        result = np.concatenate(all_vectors, axis=0).astype(np.float32)
        print(f'  Total: {result.shape[0]} vectors from {total_files} files')
        return result
    return None


if __name__ == '__main__':
    base = 'd:/milvus_data/data'

    collections = [
        {'name': 'jingju_timbre', 'dim': 64,
         'coll_id': '465904386316723908', 'field_id': '109'},
        {'name': 'jingju_image', 'dim': 768,
         'coll_id': '466105304765141848', 'field_id': '104'},
        {'name': 'jingju_image_b32', 'dim': 512,
         'coll_id': '466122473218790617', 'field_id': '104'},
    ]

    for cfg in collections:
        print(f'\n{"="*60}')
        print(f'{cfg["name"]} (dim={cfg["dim"]})')
        vecs = read_vectors_from_insert_log(base, cfg['dim'], cfg['coll_id'], cfg['field_id'])
        if vecs is not None:
            print(f'  Shape: {vecs.shape}, range: [{vecs.min():.4f}, {vecs.max():.4f}]')
            print(f'  Mean: {vecs.mean():.6f}, Std: {vecs.std():.6f}')
