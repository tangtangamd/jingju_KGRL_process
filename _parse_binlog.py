"""Debug script to parse Milvus binlog files and find vector data."""
import struct
import numpy as np
import os

def analyze_file(fpath, dim):
    with open(fpath, 'rb') as f:
        raw = f.read()

    print(f'File: {fpath}')
    print(f'Size: {len(raw)} bytes, mod 4 = {len(raw) % 4}')

    # Parse magic and first event
    magic = struct.unpack_from('<I', raw, 0)[0]
    print(f'Magic: 0x{magic:08X}')

    # Event header
    ts = struct.unpack_from('<Q', raw, 4)[0]
    field2 = struct.unpack_from('<I', raw, 12)[0]
    field3 = struct.unpack_from('<I', raw, 16)[0]
    print(f'Timestamp: {ts}')
    print(f'Field at 12: {field2} (0x{field2:08X})')
    print(f'Field at 16: {field3} (0x{field3:08X})')

    # Event body starts at offset 20
    # Check for JSON descriptor
    body_start = 20
    for i in range(body_start, min(body_start + 200, len(raw))):
        if raw[i] == 0x7b:  # '{'
            for j in range(i + 1, min(i + 200, len(raw))):
                if raw[j] == 0x7d:  # '}'
                    json_bytes = raw[i:j+1]
                    try:
                        json_str = json_bytes.decode('utf-8')
                        print(f'JSON at offset {i}: {json_str}')
                        after_json = j + 1
                        print(f'Data after JSON starts at offset {after_json}')

                        # Try to interpret bytes after JSON as event headers + vector data
                        parse_events(raw, after_json, dim)
                    except:
                        pass
                    return
    print('No JSON found in first 200 bytes of body')

def parse_events(raw, start_offset, dim):
    """Parse data events from raw bytes starting at start_offset."""
    vec_size = dim * 4
    offset = start_offset
    total_vecs = 0
    all_vectors = []
    event_count = 0

    while offset + 20 <= len(raw) and event_count < 5000:
        # Try to parse an event header
        ts = struct.unpack_from('<Q', raw, offset)[0]
        type_code = struct.unpack_from('<I', raw, offset + 8)[0]
        evt_len = struct.unpack_from('<I', raw, offset + 12)[0]
        next_pos = struct.unpack_from('<I', raw, offset + 16)[0]

        # Validate: reasonable timestamp, reasonable event length
        # Timestamp should be a large number (nanoseconds since epoch)
        if ts < 1000000000000000 or ts > 2000000000000000000:
            # Not a valid timestamp, try next byte
            offset += 4
            continue

        if evt_len <= 0 or evt_len > 100000000:
            offset += 4
            continue

        body_start = offset + 20
        body_end = body_start + evt_len

        if body_end > len(raw):
            offset += 4
            continue

        event_count += 1
        body = raw[body_start:body_end]

        # Try to extract vectors from this event body
        # For insert events, body format is: [row_count(4)] [vectors...]
        if len(body) >= 4:
            row_count = struct.unpack_from('<I', body, 0)[0]
            expected_vec_bytes = row_count * vec_size

            if row_count > 0 and row_count < 100000 and len(body) >= 4 + expected_vec_bytes:
                vec_data = body[4:4 + expected_vec_bytes]
                vecs = np.frombuffer(vec_data, dtype=np.float32).reshape(row_count, dim)

                # Validate
                if not np.any(np.isnan(vecs)) and not np.any(np.isinf(vecs)):
                    if np.max(np.abs(vecs)) < 100.0:
                        all_vectors.append(vecs)
                        total_vecs += row_count
                        if event_count <= 3:
                            print(f'  Event {event_count}: row_count={row_count}, '
                                  f'vec mean={vecs.mean():.4f}, std={vecs.std():.4f}')

        offset += evt_len + 20  # header + body

        if offset >= next_pos > 0:
            offset = next_pos

    if all_vectors:
        result = np.concatenate(all_vectors, axis=0)
        print(f'\nTotal vectors extracted: {result.shape[0]}')
        print(f'Shape: {result.shape}')
        print(f'Value range: [{result.min():.4f}, {result.max():.4f}]')
        return result
    else:
        print(f'\nNo vectors found. Event count: {event_count}')
        return None


def brute_force_scan(raw, dim):
    """Brute-force scan the entire file for float vectors."""
    vec_size = dim * 4

    # Try all alignments
    for align in range(4):
        data = np.frombuffer(raw[align:len(raw) - ((len(raw) - align) % 4)], dtype=np.float32)

        # Count consecutive valid vectors
        i = 0
        valid_runs = []
        while i + dim <= len(data):
            chunk = data[i:i+dim]
            if (not np.any(np.isnan(chunk)) and
                not np.any(np.isinf(chunk)) and
                np.max(np.abs(chunk)) < 20.0):
                len_run = 1
                j = i + dim
                while j + dim <= len(data):
                    chunk2 = data[j:j+dim]
                    if (not np.any(np.isnan(chunk2)) and
                        not np.any(np.isinf(chunk2)) and
                        np.max(np.abs(chunk2)) < 20.0):
                        len_run += 1
                        j += dim
                    else:
                        break
                valid_runs.append((i, len_run))
                i = j
            else:
                i += 1

        total_valid = sum(r[1] for r in valid_runs)
        print(f'  align={align}: {len(valid_runs)} runs, {total_valid} total valid vectors')
        if valid_runs:
            best = max(valid_runs, key=lambda x: x[1])
            print(f'    Longest run: {best[1]} vectors starting at float index {best[0]} (byte offset {align + best[0]*4})')

    # Find the best alignment and extract
    best_align = 0
    best_total = 0
    best_runs = []

    for align in range(4):
        data = np.frombuffer(raw[align:len(raw) - ((len(raw) - align) % 4)], dtype=np.float32)
        valid_runs = []
        i = 0
        while i + dim <= len(data):
            chunk = data[i:i+dim]
            if (not np.any(np.isnan(chunk)) and
                not np.any(np.isinf(chunk)) and
                np.max(np.abs(chunk)) < 20.0):
                len_run = 1
                j = i + dim
                while j + dim <= len(data):
                    chunk2 = data[j:j+dim]
                    if (not np.any(np.isnan(chunk2)) and
                        not np.any(np.isinf(chunk2)) and
                        np.max(np.abs(chunk2)) < 20.0):
                        len_run += 1
                        j += dim
                    else:
                        break
                valid_runs.append((i, len_run))
                i = j
            else:
                i += 1
        total_valid = sum(r[1] for r in valid_runs)
        if total_valid > best_total:
            best_total = total_valid
            best_align = align
            best_runs = valid_runs

    print(f'\nBest alignment: {best_align} ({best_total} total valid vectors)')

    # Extract all vectors using best alignment
    data = np.frombuffer(raw[best_align:len(raw) - ((len(raw) - best_align) % 4)], dtype=np.float32)
    all_vecs = []
    for start, length in best_runs:
        for k in range(length):
            all_vecs.append(data[start + k*dim : start + (k+1)*dim])

    if all_vecs:
        return np.stack(all_vecs, axis=0).astype(np.float32)
    return None


if __name__ == '__main__':
    # jingju_timbre: dim=64, field 109
    base = 'd:/milvus_data/data/insert_log'

    # Find all files for jingju_timbre collection's vector field
    # Collection 465904386316723908 has field 109 as the vector field
    coll_dirs = {
        'jingju_timbre': ('465904386316723908', 64, '109'),
        'jingju_image': ('466105304765141848', 768, '104'),
        'jingju_image_b32': ('466122473218790617', 512, '104'),
    }

    for name, (coll_id, dim, field_id) in coll_dirs.items():
        print(f'\n{"="*70}')
        print(f'Analyzing {name} (coll={coll_id}, dim={dim}, field={field_id})')
        print(f'{"="*70}')

        coll_path = os.path.join(base, coll_id)
        if not os.path.exists(coll_path):
            print(f'Collection directory not found: {coll_path}')
            continue

        # Find all files in the specified field
        files = []
        for root, dirs, fnames in os.walk(coll_path):
            for fname in fnames:
                # Check if this file is in the target field directory
                if os.path.basename(os.path.dirname(root)) == field_id:
                    files.append(os.path.join(root, fname))

        print(f'Found {len(files)} files in field {field_id}')

        for fpath in sorted(files):
            sz = os.path.getsize(fpath)
            print(f'\n--- File: {os.path.basename(fpath)} ({sz:,} bytes) ---')

            if sz < 1000:
                print('  Too small, skipping')
                continue

            # Try to analyze the file
            with open(fpath, 'rb') as f:
                raw = f.read()

            # First try: parse events
            print('  Trying event-based parsing...')
            # Just try brute force for now
            vecs = brute_force_scan(raw, dim)
            if vecs is not None and len(vecs) > 0:
                print(f'  SUCCESS: extracted {len(vecs)} vectors')
            else:
                print(f'  FAILED to extract vectors')
