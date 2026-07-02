"""Debug: examine binlog structure byte-by-byte."""
import struct

path = 'd:/milvus_data/data/insert_log/465904386316723908/465904386316723909/465965052976661014/109/465965052976661038'
with open(path, 'rb') as f:
    raw = f.read()

fsize = len(raw)
print(f'File size: {fsize}')
print()

# Print first 200 bytes in detail
print('Byte-by-byte analysis of first 200 bytes:')
print('Offset  Hex      uint32_LE   float32    Notes')
print('-' * 70)
for i in range(0, min(200, fsize), 4):
    chunk = raw[i:i+4]
    u32 = struct.unpack_from('<I', raw, i)[0]
    f32 = struct.unpack_from('<f', raw, i)[0]
    note = ''
    if i == 0:
        note = 'MAGIC? 0x{:08X}'.format(u32)
    elif i == 4:
        note = 'timestamp[0:4]'
    elif i == 8:
        note = 'timestamp[4:8]'
    elif i == 12:
        note = 'type? 0x{:04X} (or field_2b)'.format(u32)
    elif i == 16:
        note = 'evt_len? {} (0x{:08X})'.format(u32, u32)
    elif i == 20:
        note = 'next_pos?'
    elif i == 24:
        note = 'body start?'
    elif 84 <= i <= 112:
        chunk_str = chunk.decode('latin-1', errors='replace')
        note = f'ASCII: {chunk_str!r}'

    print(f'{i:6d}  {chunk.hex():10s} {u32:12d}  {f32:12.6e}  {note}')

# Also check with the approach used in diagnose_binlog5.py
print()
offset = 4
print(f'Using diagnose_binlog5 approach (field_2b + reserved_2b + evt_len + next_pos):')
raw_hex = raw[offset:offset+20]
print(f'  raw[{offset}:{offset+20}] = {raw_hex.hex()}')
field_2b = struct.unpack_from('<H', raw, offset+8)[0]
reserved_2b = struct.unpack_from('<H', raw, offset+10)[0]
evt_len = struct.unpack_from('<I', raw, offset+12)[0]
next_pos = struct.unpack_from('<I', raw, offset+16)[0]
print(f'  field_2b = {field_2b} (0x{field_2b:04X})')
print(f'  reserved_2b = {reserved_2b} (0x{reserved_2b:04X})')
print(f'  evt_len = {evt_len} (0x{evt_len:08X})')
print(f'  next_pos = {next_pos} (0x{next_pos:08X})')
