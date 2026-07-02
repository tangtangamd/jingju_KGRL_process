"""
Diagnose v5: Try to parse the actual Milvus insert log format.
Check if insert events exist after the descriptor, with proper header parsing.
Also: scan for row_count markers followed by valid vector data.
"""
import sys, os, struct
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np

MAGIC = 0x00FFFABC

def analyze(fpath, label, DIM):
    with open(fpath, 'rb') as f:
        raw = f.read()
    fsize = len(raw)
    print(f"\n{'='*70}")
    print(f"File: {label} ({fsize:,} bytes, DIM={DIM})")
    print(f"{'='*70}")

    # Approach: scan for potential row_count markers
    # A valid row_count should satisfy: 0 < rc * DIM * 4 + 4 <= remaining_file_size
    # And the data after it should look like valid float32 vectors
    vec_bytes = DIM * 4

    # Find potential insert event starts by scanning for row_count
    # that is followed by valid-looking vector data
    candidates = []
    for off in range(24, min(fsize - vec_bytes * 2, 100_000), 4):
        rc = struct.unpack_from('<I', raw, off)[0]
        if not (0 < rc < 100000):
            continue
        expected = 4 + rc * vec_bytes
        if off + expected > fsize:
            continue

        # Check if the vectors after the row_count look valid
        vec_data = raw[off+4:off+4+rc*vec_bytes]
        floats = np.frombuffer(vec_data, dtype=np.float32)
        n_nan = np.isnan(floats).sum()
        n_inf = np.isinf(floats).sum()
        max_abs = np.abs(floats).max()

        if n_nan == 0 and n_inf == 0 and max_abs < 50.0:
            candidates.append((off, rc, max_abs))

    print(f"  Found {len(candidates)} potential insert events by row_count scan")
    if candidates:
        for off, rc, max_abs in candidates[:10]:
            print(f"    offset={off}: row_count={rc}, max|v|={max_abs:.4f}")
        if len(candidates) > 10:
            print(f"    ... and {len(candidates)-10} more")

    # Now try to parse the file as a sequence of events with proper navigation
    # The key issue is the next_pos field. Let's try different header layouts.
    print(f"\n  Trying sequential event parsing (various header layouts):")

    # Layout 1: Standard 20-byte header, but next_pos might be relative to file start
    offset = 4  # skip MAGIC
    event_num = 0
    total_vecs = 0
    while offset + 20 <= fsize and event_num < 20:
        ts = struct.unpack_from('<Q', raw, offset)[0]
        field_2b = struct.unpack_from('<H', raw, offset+8)[0]
        reserved_2b = struct.unpack_from('<H', raw, offset+10)[0]
        evt_len = struct.unpack_from('<I', raw, offset+12)[0]
        next_pos = struct.unpack_from('<I', raw, offset+16)[0]

        body_start = offset + 20
        body = raw[body_start:body_start+evt_len] if evt_len > 0 and body_start+evt_len <= fsize else b''

        is_descriptor = b'original_size' in body[:min(500, len(body))] if len(body) >= 20 else False
        print(f"\n  Event {event_num} at offset {offset}:")
        print(f"    field={field_2b}, reserved={reserved_2b}, evt_len={evt_len} (0x{evt_len:08X}), next_pos={next_pos} (0x{next_pos:08X})")
        print(f"    body_start={body_start}, body_end={body_start+evt_len if evt_len>0 else body_start}")
        print(f"    is_descriptor={is_descriptor}")

        if len(body) >= 4 and not is_descriptor:
            rc = struct.unpack_from('<I', body, 0)[0]
            expected = 4 + rc * vec_bytes
            if 0 < rc < 100000 and len(body) >= expected:
                vec_data = body[4:4+rc*vec_bytes]
                vecs = np.frombuffer(vec_data, dtype=np.float32).reshape(rc, DIM)
                n_nan = np.isnan(vecs).sum()
                n_inf = np.isinf(vecs).sum()
                print(f"    row_count={rc}, valid: NaN={n_nan}, Inf={n_inf}")
                total_vecs += rc
            else:
                print(f"    body first 40 bytes: {body[:40].hex()}")
        elif is_descriptor:
            json_s = body.index(b'{')
            json_e = body.index(b'}', json_s) + 1
            print(f"    JSON: {body[json_s:json_e].decode('latin-1', errors='replace')}")

        # Navigate: try next_pos first, fall back to body_end
        if 0 < next_pos < fsize and next_pos > offset:
            offset = next_pos
        else:
            offset = body_start + evt_len
            offset = offset + (4 - offset % 4) % 4

        event_num += 1
        if offset >= fsize:
            print(f"  Reached end of file")
            break

    print(f"  Total vectors found: {total_vecs}")

    # Layout 2: Maybe headers don't use 20-byte format after the first event
    # Try: from the end of the descriptor body, every N vectors has a small header
    print(f"\n  Approach 2: Scanning from after descriptor for row_count-vector patterns")

    # Find the descriptor event body end
    body_start = 24
    evt_len = struct.unpack_from('<I', raw, 16)[0]
    desc_end = body_start + evt_len

    # From desc_end to end of file, try to find repeating: [row_count(4) + vectors]
    scan_off = desc_end
    vecs_found = 0
    events_found = 0
    while scan_off + 4 <= fsize:
        rc = struct.unpack_from('<I', raw, scan_off)[0]
        expected = 4 + rc * vec_bytes
        if 0 < rc < 50000 and scan_off + expected <= fsize:
            vec_data = raw[scan_off+4:scan_off+expected]
            vecs = np.frombuffer(vec_data, dtype=np.float32)
            n_nan = np.isnan(vecs).sum()
            n_inf = np.isinf(vecs).sum()
            if n_nan == 0 and n_inf == 0 and np.abs(vecs).max() < 20.0:
                vecs_found += rc
                events_found += 1
                if events_found <= 3:
                    print(f"    Found {rc} vectors at offset {scan_off}")
                scan_off += expected
                continue
        scan_off += 4  # try next 4-byte aligned position

    print(f"    Total: {vecs_found} vectors in {events_found} events")

# Analyze all files
analyze('d:/milvus_data/data/insert_log/466105304765141848/466105304765141849/466107168793686194/104/466107168793686216',
        'image_small', 768)
analyze('d:/milvus_data/data/insert_log/466105304765141848/466105304765141849/466107168793686194/104/466107168793686205',
        'image_large', 768)
analyze('d:/milvus_data/data/insert_log/465904386316723908/465904386316723909/465965052976661014/109/465965052976661038',
        'timbre_1', 64)
analyze('d:/milvus_data/data/insert_log/465904386316723908/465904386316723909/465965052976661046/109/465965052976661057',
        'timbre_2', 64)
