"""
Diagnose v3: Find actual vector data structure.
Tests: multiple MAGIC markers, event boundaries at different alignments.
"""
import sys, os, struct
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np

MAGIC = 0x00FFFABC

# Test both files
FILES = [
    ('image_small', 'd:/milvus_data/data/insert_log/466105304765141848/466105304765141849/466107168793686194/104/466107168793686216', 768),
    ('image_large', 'd:/milvus_data/data/insert_log/466105304765141848/466105304765141849/466107168793686194/104/466107168793686205', 768),
    ('timbre_1', 'd:/milvus_data/data/insert_log/465904386316723908/465904386316723909/465965052976661014/109/465965052976661038', 64),
    ('timbre_2', 'd:/milvus_data/data/insert_log/465904386316723908/465904386316723909/465965052976661046/109/465965052976661057', 64),
]

for label, fpath, DIM in FILES:
    if not os.path.exists(fpath):
        print(f"\n{label}: FILE NOT FOUND: {fpath}")
        continue
    with open(fpath, 'rb') as f:
        raw = f.read()
    fsize = len(raw)
    print(f"\n{'='*70}")
    print(f"File: {label} ({fsize:,} bytes, DIM={DIM})")
    print(f"{'='*70}")

    # Find ALL MAGIC markers
    magic_positions = []
    for i in range(0, fsize - 4, 4):
        if struct.unpack_from('<I', raw, i)[0] == MAGIC:
            magic_positions.append(i)
    print(f"MAGIC (0x00FFFABC) found at positions: {magic_positions}")

    # Parse each event starting from after a MAGIC
    for mp in magic_positions:
        offset = mp + 4
        if offset + 20 > fsize:
            continue

        ts = struct.unpack_from('<Q', raw, offset)[0]
        tc = struct.unpack_from('<I', raw, offset + 8)[0]
        el = struct.unpack_from('<I', raw, offset + 12)[0]
        np_ = struct.unpack_from('<I', raw, offset + 16)[0]

        body_start = offset + 20
        body_end = body_start + el if el > 0 and body_start + el <= fsize else fsize

        print(f"\n  MAGIC at {mp}, event at offset {offset}:")
        print(f"    ts={ts}, type_code={tc} (0x{tc:08X})")
        print(f"    event_length={el} (0x{el:08X})")
        print(f"    next_position={np_} (0x{np_:08X})")
        print(f"    body_start={body_start}, body_end={body_end}")

        # Check body content
        body = raw[body_start:body_end] if body_end > body_start else b''
        if len(body) > 0:
            print(f"    body first 80 bytes: {body[:80].hex()}")
            # Check if body contains JSON
            if b'original_size' in body[:1000]:
                json_start = body.index(b'{')
                json_end = body.index(b'}', json_start) + 1 if b'}' in body[json_start:] else len(body)
                print(f"    JSON (bytes {json_start}-{json_end}): {body[json_start:json_end].decode('latin-1', errors='replace')}")

            # Check for row_count at body start
            if len(body) >= 4:
                rc = struct.unpack_from('<I', body, 0)[0]
                expected = rc * DIM * 4
                if 0 < rc < 500000 and len(body) >= 4 + expected:
                    print(f"    → Looks like INSERT: row_count={rc}, expected_bytes={expected:,}")
                    vec_data = body[4:4+expected]
                    vecs = np.frombuffer(vec_data, dtype=np.float32).reshape(rc, DIM)
                    print(f"    → Vectors: NaN={np.isnan(vecs).sum()}, Inf={np.isinf(vecs).sum()}")
                    print(f"    → Range: [{vecs.min():.4f}, {vecs.max():.4f}], mean={vecs.mean():.4f}")

    # Brute-force with varying batch sizes (try different row_counts)
    print(f"\n  Brute-force alignment scan for vector data:")
    best_results = []
    for try_off in range(0, min(2000, fsize), 4):
        remaining = fsize - try_off
        remaining = remaining - (remaining % 4)
        floats = np.frombuffer(raw[try_off:try_off + remaining], dtype=np.float32)
        n_rows = len(floats) // DIM
        if n_rows < 5:
            continue
        data = floats[:n_rows * DIM].reshape(n_rows, DIM)
        valid = (
            ~np.any(np.isnan(data), axis=1) &
            ~np.any(np.isinf(data), axis=1) &
            (np.max(np.abs(data), axis=1) < 20.0)
        )
        n_valid = int(valid.sum())
        if n_valid > 10:
            # Analyze gap pattern between invalid rows
            invalid_idx = np.where(~valid)[0]
            if len(invalid_idx) > 1:
                gaps = np.diff(invalid_idx)
                unique_gaps, counts = np.unique(gaps, return_counts=True)
                top_gap = unique_gaps[counts.argmax()]
                consistency = counts.max() / len(gaps) if len(gaps) > 0 else 0
            else:
                top_gap = 0
                consistency = 1.0
            best_results.append((n_valid, try_off, top_gap, consistency))

    best_results.sort(key=lambda x: -x[0])
    for n_valid, try_off, top_gap, consistency in best_results[:5]:
        print(f"  offset={try_off}: {n_valid} valid, gap≈{top_gap}, consistency={consistency:.1%}")
