"""
Diagnose: examine Milvus binlog file structure in detail.
"""
import sys, os, struct
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np

MAGIC = 0x00FFFABC
DIM = 768

# First vector file for jingju_image (smaller one, 17MB)
FILE_PATH = 'd:/milvus_data/data/insert_log/466105304765141848/466105304765141849/466107168793686194/104/466107168793686216'

with open(FILE_PATH, 'rb') as f:
    raw = f.read()

fsize = len(raw)
print(f"File: {FILE_PATH}")
print(f"Size: {fsize:,} bytes")
print(f"First 32 bytes hex: {raw[:32].hex()}")
print()

offset = 0

# Check magic
if struct.unpack_from('<I', raw, offset)[0] == MAGIC:
    print(f"MAGIC found at offset 0: 0x{struct.unpack_from('<I', raw, offset)[0]:08X}")
    offset = 4
else:
    print(f"No MAGIC at offset 0. First 4 bytes: 0x{struct.unpack_from('<I', raw, offset)[0]:08X}")

# Parse events
event_count = 0
total_vecs_found = 0
events_with_vecs = 0
descriptor_events = 0
insert_events = 0
events_skipped = 0
unknown_events = 0

while offset + 20 <= fsize and event_count < 100:
    ts = struct.unpack_from('<Q', raw, offset)[0]
    type_code = struct.unpack_from('<I', raw, offset + 8)[0]
    evt_len = struct.unpack_from('<I', raw, offset + 12)[0]
    next_pos = struct.unpack_from('<I', raw, offset + 16)[0]

    body_start = offset + 20
    body_end = body_start + evt_len

    # Validate
    if evt_len <= 0 or evt_len > 100_000_000 or body_end > fsize:
        print(f"\n[Event {event_count}] INVALID HEADER at offset {offset}")
        print(f"  ts={ts}, type={type_code}, evt_len={evt_len}, next_pos={next_pos}")
        # Try to find next valid magic or pattern
        for scan in range(offset+4, min(offset+1000, fsize), 4):
            if struct.unpack_from('<I', raw, scan)[0] == MAGIC:
                print(f"  Next MAGIC at offset {scan}")
                break
        break

    body = raw[body_start:body_end]
    is_descriptor = (len(body) >= 20 and b'original_size' in body[:min(500, len(body))])

    if is_descriptor:
        # Show descriptor content
        desc_text = body[:200].decode('latin-1', errors='replace')
        if 'original_size' in desc_text:
            idx = desc_text.index('original_size')
            print(f"\n[Event {event_count}] DESCRIPTOR at offset {offset}")
            print(f"  evt_len={evt_len}, next_pos={next_pos}")
            print(f"  Content: ...{desc_text[max(0,idx-10):idx+50]}...")
        descriptor_events += 1
    elif len(body) >= 4 + DIM * 4:
        row_count = struct.unpack_from('<I', body, 0)[0]
        expected_bytes = row_count * DIM * 4
        if 0 < row_count < 500_000 and len(body) >= 4 + expected_bytes:
            vec_data = body[4:4 + expected_bytes]
            vecs = np.frombuffer(vec_data, dtype=np.float32).reshape(row_count, DIM)
            n_nan = np.isnan(vecs).sum()
            n_inf = np.isinf(vecs).sum()
            max_abs = np.max(np.abs(vecs))
            insert_events += 1
            total_vecs_found += row_count
            events_with_vecs += 1
            print(f"\n[Event {event_count}] INSERT at offset {offset}, row_count={row_count}")
            print(f"  evt_len={evt_len}, next_pos={next_pos}")
            print(f"  NaN={n_nan}, Inf={n_inf}, max|v|={max_abs:.4f}")
        else:
            events_skipped += 1
            if events_skipped <= 5:
                print(f"\n[Event {event_count}] POSSIBLE INSERT REJECTED at offset {offset}")
                print(f"  row_count={row_count}, evt_len={evt_len}, len(body)={len(body)}")
                print(f"  expected_bytes={expected_bytes}")
                print(f"  first 32 bytes body: {body[:32].hex()}")
    else:
        unknown_events += 1
        if unknown_events <= 5:
            print(f"\n[Event {event_count}] UNKNOWN at offset {offset}")
            print(f"  evt_len={evt_len}, len(body)={len(body)}, next_pos={next_pos}")
            print(f"  body[:40]: {body[:40].hex()}")

    event_count += 1

    # Move to next event
    if next_pos > offset + 20 and next_pos < fsize:
        offset = next_pos
    else:
        offset = body_end
        offset = offset + (4 - offset % 4) % 4

print(f"\n{'='*60}")
print(f"Summary for first 100 events:")
print(f"  Total events examined: {event_count}")
print(f"  Descriptor events: {descriptor_events}")
print(f"  Insert events: {insert_events}")
print(f"  Events skipped (insert rejected): {events_skipped}")
print(f"  Unknown events: {unknown_events}")
print(f"  Total vectors found: {total_vecs_found}")
print(f"  Final offset: {offset} / {fsize}")

# Now try brute-force scan to see max possible vectors
print(f"\n{'='*60}")
print("Brute-force scan (first 4KB alignment):")
vec_bytes = DIM * 4
best_count = 0
best_offset = 0
for try_offset in range(0, min(4096, fsize - vec_bytes * 5), 4):
    remaining = fsize - try_offset
    remaining = remaining - (remaining % 4)
    if remaining < vec_bytes:
        continue
    floats = np.frombuffer(raw[try_offset:try_offset + remaining], dtype=np.float32)
    n = len(floats) // DIM
    if n < 5:
        continue
    data = floats[:n * DIM].reshape(n, DIM)
    valid = (
        ~np.any(np.isnan(data), axis=1) &
        ~np.any(np.isinf(data), axis=1) &
        (np.max(np.abs(data), axis=1) < 20.0)
    )
    n_valid = int(valid.sum())
    if n_valid > best_count:
        best_count = n_valid
        best_offset = try_offset

print(f"  Best offset: {best_offset}, valid vectors: {best_count}")
if best_count > 0:
    remaining = fsize - best_offset
    remaining = remaining - (remaining % 4)
    floats = np.frombuffer(raw[best_offset:best_offset + remaining], dtype=np.float32)
    n = len(floats) // DIM
    data = floats[:n * DIM].reshape(n, DIM)
    valid = (
        ~np.any(np.isnan(data), axis=1) &
        ~np.any(np.isinf(data), axis=1) &
        (np.max(np.abs(data), axis=1) < 20.0)
    )
    print(f"  Valid vectors at best offset: {int(valid.sum())} / {n}")

    # Show which rows are invalid
    invalid_indices = np.where(~valid)[0]
    if len(invalid_indices) > 0:
        print(f"  First 10 invalid indices: {invalid_indices[:10].tolist()}")
        # Show the first invalid row's raw bytes
        row_start = invalid_indices[0] * DIM
        row_bytes = raw[best_offset + row_start*4:best_offset + (row_start + DIM)*4]
        print(f"  First invalid row bytes: {row_bytes[:32].hex()}...")

        # Check if there's a pattern every N rows
        if len(invalid_indices) > 1:
            gaps = np.diff(invalid_indices)
            print(f"  Gaps between invalid rows: {gaps[:20].tolist()}")
