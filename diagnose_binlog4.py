"""
Diagnose v4: Understand the data structure AFTER the event body.
The event body is small (~28KB) but files are 17-60MB.
The rest of the file must contain vector data in some format.
"""
import sys, os, struct
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np

def analyze_file(fpath, label, DIM):
    with open(fpath, 'rb') as f:
        raw = f.read()
    fsize = len(raw)
    print(f"\n{'='*70}")
    print(f"File: {label} ({fsize:,} bytes, DIM={DIM})")
    print(f"{'='*70}")

    # Parse the single event to find where it ends
    ts = struct.unpack_from('<Q', raw, 4)[0]
    tc = struct.unpack_from('<I', raw, 12)[0]
    el = struct.unpack_from('<I', raw, 16)[0]
    np_ = struct.unpack_from('<I', raw, 20)[0]
    body_start = 24
    body_end = body_start + el

    # Find JSON to extract original_size
    body = raw[body_start:body_end]
    json_start = body.index(b'{')
    json_end = body.index(b'}', json_start) + 1
    import json
    desc = json.loads(body[json_start:json_end].decode('latin-1'))
    original_size = int(desc['original_size'])
    print(f"  Event body: bytes {body_start}-{body_end} ({el} bytes)")
    print(f"  JSON at {body_start+json_start}-{body_start+json_end}: {desc}")
    print(f"  original_size: {original_size:,}")

    n_vecs_expected = original_size // (DIM * 4)
    remainder = original_size % (DIM * 4)
    print(f"  Expected vectors ({DIM}d): {n_vecs_expected} (remainder {remainder} bytes)")

    # The data from body_end to end of file
    tail_start = body_end
    tail_size = fsize - tail_start
    print(f"\n  Data after event body: {tail_start}-{fsize} ({tail_size:,} bytes)")

    # Check if tail looks like continuous float32 vectors
    if tail_size >= DIM * 4 * 5:
        tail_floats = np.frombuffer(raw[tail_start:], dtype=np.float32)
        n_tail_rows = len(tail_floats) // DIM
        tail_data = tail_floats[:n_tail_rows * DIM].reshape(n_tail_rows, DIM)
        valid_tail = (
            ~np.any(np.isnan(tail_data), axis=1) &
            ~np.any(np.isinf(tail_data), axis=1) &
            (np.max(np.abs(tail_data), axis=1) < 20.0)
        )
        n_valid_tail = int(valid_tail.sum())
        print(f"  Tail as continuous vectors: {n_valid_tail}/{n_tail_rows} valid ({n_valid_tail*100/max(1,n_tail_rows):.1f}%)")

        if n_valid_tail > 0:
            # Find where valid rows are vs invalid
            invalid_idx = np.where(~valid_tail)[0]
            if len(invalid_idx) > 1:
                gaps = np.diff(invalid_idx)
                unique_gaps, counts = np.unique(gaps, return_counts=True)
                for g, c in sorted(zip(unique_gaps, counts), key=lambda x: -x[1])[:5]:
                    print(f"    gap={g}: {c} occurrences ({c*100/len(gaps):.1f}%)")
                # Show the actual pattern for first 50 rows
                first_50 = valid_tail[:50].numpy().astype(int)
                print(f"    First 50 rows valid pattern: {first_50.tolist()}")

    # Now try: scan the WHOLE file for vector data starting at various offsets
    # But only count CONTIGUOUS valid vectors
    print(f"\n  Scanning whole file for contiguous valid vectors...")
    all_floats = np.frombuffer(raw, dtype=np.float32)

    for start_off in range(0, min(4000, fsize), 4):
        remaining = len(all_floats) - start_off // 4
        n_rows = remaining // DIM
        if n_rows < 100:
            continue
        data = all_floats[start_off//4:start_off//4 + n_rows * DIM].reshape(n_rows, DIM)
        valid = (
            ~np.any(np.isnan(data), axis=1) &
            ~np.any(np.isinf(data), axis=1) &
            (np.max(np.abs(data), axis=1) < 20.0)
        )

        # Find longest contiguous valid segment
        valid_int = valid.astype(int)
        # Find runs
        best_run = 0
        current_run = 0
        for v in valid_int:
            if v:
                current_run += 1
                best_run = max(best_run, current_run)
            else:
                current_run = 0

        if best_run > 50:
            total_valid = int(valid_int.sum())
            # Show pattern
            invalid_pos = np.where(~valid)[0]
            if len(invalid_pos) > 1:
                gaps = np.diff(invalid_pos)
                unique_gaps = np.unique(gaps)
                gap_str = ','.join(str(g) for g in unique_gaps[:5])
            else:
                gap_str = 'N/A'
            print(f"  offset={start_off}: total_valid={total_valid}, best_run={best_run}, gaps=[{gap_str}]")

    # Also examine: what are the bytes at the invalid positions?
    print(f"\n  Data at specific offsets (checking for event markers):")
    for check_off in [0, 24, 996, 204, body_end, body_end + 1000]:
        if check_off + 40 <= fsize:
            chunk = raw[check_off:check_off+40]
            hex_str = ' '.join(f'{b:02x}' for b in chunk)
            ascii_str = ''.join(chr(b) if 32 <= b < 127 else '.' for b in chunk)
            # Also parse as potential event header
            if check_off + 20 <= fsize:
                ts2 = struct.unpack_from('<Q', raw, check_off)[0]
                tc2 = struct.unpack_from('<I', raw, check_off+8)[0]
                el2 = struct.unpack_from('<I', raw, check_off+12)[0]
                np2 = struct.unpack_from('<I', raw, check_off+16)[0]
                print(f"  offset {check_off}: 0x{tc2:08X} len={el2} next={np2}  |  {hex_str[:60]}")

    return original_size, n_vecs_expected

# Analyze image files
os1, nv1 = analyze_file(
    'd:/milvus_data/data/insert_log/466105304765141848/466105304765141849/466107168793686194/104/466107168793686216',
    'image_small', 768)
os2, nv2 = analyze_file(
    'd:/milvus_data/data/insert_log/466105304765141848/466105304765141849/466107168793686194/104/466107168793686205',
    'image_large', 768)
print(f"\n  Total expected image vectors: {nv1 + nv2}")

# Analyze timbre files
os3, nv3 = analyze_file(
    'd:/milvus_data/data/insert_log/465904386316723908/465904386316723909/465965052976661014/109/465965052976661038',
    'timbre_1', 64)
os4, nv4 = analyze_file(
    'd:/milvus_data/data/insert_log/465904386316723908/465904386316723909/465965052976661046/109/465965052976661057',
    'timbre_2', 64)
print(f"\n  Total expected timbre vectors: {nv3 + nv4}")
