"""
Diagnose v2: Deep dive into binlog structure.
Tests different byte orderings and finds where actual vector data lives.
"""
import sys, os, struct
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np

DIM = 768
MAGIC = 0x00FFFABC

# Test both files
FILES = [
    ('small', 'd:/milvus_data/data/insert_log/466105304765141848/466105304765141849/466107168793686194/104/466107168793686216'),
    ('large', 'd:/milvus_data/data/insert_log/466105304765141848/466105304765141849/466107168793686194/104/466107168793686205'),
]

for label, fpath in FILES:
    with open(fpath, 'rb') as f:
        raw = f.read()
    fsize = len(raw)
    print(f"\n{'='*70}")
    print(f"File: {label} ({fsize:,} bytes)")
    print(f"{'='*70}")

    # Show first 100 bytes as hex
    print(f"\nFirst 100 bytes:")
    for i in range(0, 100, 20):
        hex_str = ' '.join(f'{b:02x}' for b in raw[i:i+20])
        ascii_str = ''.join(chr(b) if 32 <= b < 127 else '.' for b in raw[i:i+20])
        print(f"  {i:4d}: {hex_str:<60s} {ascii_str}")

    # Try different struct layouts
    print(f"\nEvent header parse attempts (after MAGIC at offset 4):")

    # Standard LE
    ts = struct.unpack_from('<Q', raw, 4)[0]
    tc = struct.unpack_from('<I', raw, 8)[0]
    el = struct.unpack_from('<I', raw, 12)[0]
    np_ = struct.unpack_from('<I', raw, 16)[0]
    print(f"  LE  <Q<I<I<I: ts={ts}, type={tc}, len={el}, next={np_}")

    # Try next_pos as BE
    np_be = struct.unpack_from('>I', raw, 16)[0]
    print(f"  Mixed (next_pos BE): ts={ts}, type={tc}, len={el}, next={np_be}")
    if np_be < fsize:
        print(f"    → Checking offset {np_be}:")
        if np_be + 20 <= fsize:
            ts2 = struct.unpack_from('<Q', raw, np_be)[0]
            tc2 = struct.unpack_from('<I', raw, np_be+8)[0]
            el2 = struct.unpack_from('<I', raw, np_be+12)[0]
            np2 = struct.unpack_from('<I', raw, np_be+16)[0]
            print(f"      ts={ts2}, type={tc2}, len={el2}, next={np2}")
            body2 = raw[np_be+20:np_be+20+min(el2, 200)]
            print(f"      body[:100]: {body2[:100].hex()}")

    # All BE
    ts_be = struct.unpack_from('>Q', raw, 4)[0]
    tc_be = struct.unpack_from('>I', raw, 12)[0]
    el_be = struct.unpack_from('>I', raw, 16)[0]
    np_be2 = struct.unpack_from('>I', raw, 20)[0]
    print(f"  BE  >Q>I>I>I: ts={ts_be}, type={tc_be}, len={el_be}, next={np_be2}")

    # Look for valid float32 sequences
    print(f"\nLooking for valid float32 vector sequences...")
    # Scan the raw data as float32
    floats = np.frombuffer(raw, dtype=np.float32)
    print(f"  Total float32s: {len(floats):,}")

    # Count valid floats (not NaN, not Inf, abs < 100)
    valid_f = ~np.isnan(floats) & ~np.isinf(floats) & (np.abs(floats) < 100)
    print(f"  Valid floats (not NaN/Inf, |v|<100): {valid_f.sum():,} / {len(floats):,} ({valid_f.float().mean()*100:.1f}%)")

    # Count valid floats with tighter bounds
    valid_f_tight = ~np.isnan(floats) & ~np.isinf(floats) & (np.abs(floats) < 20)
    print(f"  Valid floats (not NaN/Inf, |v|<20): {valid_f_tight.sum():,} / {len(floats):,} ({valid_f_tight.float().mean()*100:.1f}%)")

    # Check distribution of float values
    abs_vals = np.abs(floats[valid_f])
    if len(abs_vals) > 0:
        print(f"  Abs value distribution (valid floats):")
        print(f"    min={abs_vals.min():.4f}, max={abs_vals.max():.4f}")
        print(f"    mean={abs_vals.mean():.4f}, std={abs_vals.std():.4f}")
        print(f"    p50={np.percentile(abs_vals, 50):.4f}")
        print(f"    p90={np.percentile(abs_vals, 90):.4f}")
        print(f"    p95={np.percentile(abs_vals, 95):.4f}")
        print(f"    p99={np.percentile(abs_vals, 99):.4f}")

    # Try aligned vector extraction with different starting offsets
    print(f"\nAligned vector extraction (DIM={DIM}):")
    vec_bytes = DIM * 4
    for try_off in [0, 4, 8, 12, 16, 20, 24, 996]:
        if try_off + vec_bytes >= fsize:
            continue
        remaining = fsize - try_off
        remaining = remaining - (remaining % 4)
        if remaining < vec_bytes:
            continue
        floats_aligned = np.frombuffer(raw[try_off:try_off + remaining], dtype=np.float32)
        n_full = len(floats_aligned) // DIM
        if n_full < 1:
            continue
        data = floats_aligned[:n_full * DIM].reshape(n_full, DIM)
        valid_rows = (
            ~np.any(np.isnan(data), axis=1) &
            ~np.any(np.isinf(data), axis=1) &
            (np.max(np.abs(data), axis=1) < 20.0)
        )
        n_valid = int(valid_rows.sum())
        if n_valid > 0:
            print(f"  offset={try_off}: {n_valid}/{n_full} valid rows ({n_valid*100/n_full:.1f}%)")
            if n_valid > 10:
                # Check pattern of invalid rows
                invalid_idx = np.where(~valid_rows)[0]
                if len(invalid_idx) > 1:
                    gaps = np.diff(invalid_idx)
                    # Show gap distribution
                    unique_gaps, counts = np.unique(gaps, return_counts=True)
                    gap_summary = [(g, c) for g, c in sorted(zip(unique_gaps, counts), key=lambda x: -x[1])[:5]]
                    print(f"    Invalid gap distribution (top 5): {gap_summary}")
                    if n_valid > 100:
                        # Check if pattern is regular
                        if len(unique_gaps) <= 3:
                            expected_per_batch = gaps[0] if len(gaps) > 0 else 1
                            print(f"    Regular pattern detected! Vectors per batch ≈ {expected_per_batch}")
