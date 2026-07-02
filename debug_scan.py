"""Explore binlog data from different angles."""
import struct, numpy as np

def explore(path, dim, label):
    with open(path, 'rb') as f:
        raw = f.read()
    fsize = len(raw)
    print(f'\n{"="*60}')
    print(f'{label} (dim={dim}, size={fsize})')

    # Try reading from END of file backwards (vectors might be aligned at end)
    print('Reading from end of file as float32:')
    vec_bytes = dim * 4
    for off_from_end in range(0, 100, 4):
        start = fsize - off_from_end
        # Go back 100 vectors
        n = 100
        check_start = start - n * vec_bytes
        if check_start < 0:
            continue
        vec_data = raw[check_start:start]
        vecs = np.frombuffer(vec_data, dtype=np.float32).reshape(n, dim)
        n_nan = np.isnan(vecs).sum()
        n_inf = np.isinf(vecs).sum()
        maxabs = np.abs(vecs).max()
        if n_nan == 0 and n_inf == 0 and maxabs < 100:
            print(f'  end_offset={off_from_end}: valid! max|v|={maxabs:.4f}, mean={vecs.mean():.4f}, std={vecs.std():.4f}')
            print(f'  vec[0][:5]={vecs[0,:5]}')

    # Try reading from the body (start of file after header)
    # but at offsets that are NOT 4-byte aligned from file start
    # (maybe there's padding)
    body_end = 24 + struct.unpack_from('<I', raw, 16)[0]
    print(f'Scanning from body_end={body_end} with offset sweep:')
    for off in [0, 1, 2, 3, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 64, 128, 256, 512]:
        start = body_end + off
        if start + vec_bytes * 10 > fsize:
            continue
        # Read just 100 vectors for testing
        n = min(100, (fsize - start) // vec_bytes)
        vec_data = raw[start:start + n * vec_bytes]
        try:
            vecs = np.frombuffer(vec_data, dtype=np.float32).reshape(n, dim)
        except:
            continue
        n_nan = np.isnan(vecs).sum()
        n_inf = np.isinf(vecs).sum()
        maxabs = np.abs(vecs).max()
        if n_nan == 0 and n_inf == 0 and maxabs < 100:
            print(f'  off={off}: {n} vectors, max|v|={maxabs:.4f}, mean={vecs.mean():.4f}')

    # Try to find event headers in the body (after JSON)
    print('Looking for nested event headers in body after JSON:')
    body_start = 24
    body_size = struct.unpack_from('<I', raw, 16)[0]
    body = raw[body_start:body_start + body_size]

    # Find JSON end
    json_end = 0
    for i in range(len(body) - 30):
        if body[i:i+1] == b'{' and b'original_size' in body[i:i+300]:
            for j in range(i+1, min(i+500, len(body))):
                if body[j:j+1] == b'}':
                    json_end = j + 1
                    break
            break
    print(f'  JSON ends at body offset {json_end}')
    print(f'  Body[{json_end}:{json_end}+40] hex: {body[json_end:json_end+40].hex()}')

    # From json_end, try parsing nested events
    off = json_end
    event_count = 0
    total_vecs = 0
    while off + 20 <= len(body) and event_count < 5:
        ts = struct.unpack_from('<Q', body, off)[0]
        tc = struct.unpack_from('<I', body, off+8)[0]
        el = struct.unpack_from('<I', body, off+12)[0]
        np_ = struct.unpack_from('<I', body, off+16)[0]
        bstart = off + 20
        bend = bstart + el

        print(f'  Nested evt{event_count} @body[{off}]: ts={ts}, type=0x{tc:08X}, len={el}, next={np_}')

        if 0 < el <= 1000000 and bend <= len(body):
            nested_body = body[bstart:bend]
            if len(nested_body) >= 4:
                rc = struct.unpack_from('<I', nested_body, 0)[0]
                exp = 4 + rc * dim * 4
                print(f'    row_count={rc}, body_size={len(nested_body)}, expected_vec={exp}')
                if 0 < rc < 100000 and len(nested_body) >= exp:
                    vec_data = nested_body[4:4+rc*dim*4]
                    vecs = np.frombuffer(vec_data, dtype=np.float32).reshape(rc, dim)
                    n_nan = np.isnan(vecs).sum()
                    n_inf = np.isinf(vecs).sum()
                    maxabs = np.abs(vecs).max()
                    print(f'    VECTORS: {rc}, NaN={n_nan}, Inf={n_inf}, max|v|={maxabs:.4f}')
                    if n_nan == 0 and n_inf == 0:
                        total_vecs += rc
            if 0 < np_ < len(body) and np_ > off:
                off = np_
            else:
                off = bend
        else:
            off += 4
        event_count += 1
    print(f'  Total nested vectors: {total_vecs}')

# Explore both files
explore('d:/milvus_data/data/insert_log/465904386316723908/465904386316723909/465965052976661014/109/465965052976661038',
        64, 'timbre_1')
explore('d:/milvus_data/data/insert_log/466105304765141848/466105304765141849/466107168793686194/104/466107168793686205',
        768, 'image_1')
