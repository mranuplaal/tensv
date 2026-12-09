#!/usr/bin/env python3
"""Generate a .safetensors fixture in pure Python (no deps) + expected stats.
Independent implementation used to cross-check the JS core in the HTML app."""
import json, math, random, struct

random.seed(7)
tensors = []  # (name, dtype, shape, raw_bytes, decoded_values)

def f32(x): return struct.pack('<f', x)
def dec_f32(b): return struct.unpack('<f', b)[0]

def add(name, dtype, shape, raw, values):
    tensors.append((name, dtype, shape, raw, values))

# F32 matrix
vals = [random.gauss(0, 0.05) for _ in range(64 * 33)]
raw = b''.join(f32(v) for v in vals)
add('model.layers.0.attn.q_proj.weight', 'F32', [64, 33], raw, [dec_f32(raw[i*4:i*4+4]) for i in range(len(vals))])

# F64
vals = [random.gauss(1, 3) for _ in range(35)]
raw = b''.join(struct.pack('<d', v) for v in vals)
add('model.layers.0.mlp.gate.weight', 'F64', [7, 5], raw, list(struct.unpack('<35d', raw)))

# F16 (Python struct 'e' = IEEE half, independent of JS decoder)
vals = [random.gauss(0, 0.1) for _ in range(128 * 17)]
raw = b''.join(struct.pack('<e', v) for v in vals)
add('model.embed_tokens.weight', 'F16', [128, 17], raw, list(struct.unpack('<%de' % len(vals), raw)))

# BF16: truncate f32 to top 16 bits; decode independently via f32 bit assembly
vals = [random.gauss(0, 0.2) for _ in range(40 * 24)]
raw = b''.join(struct.pack('<H', struct.unpack('<I', f32(v))[0] >> 16) for v in vals)
dec = [struct.unpack('<f', b'\x00\x00' + raw[i*2:i*2+2])[0] for i in range(len(vals))]
add('model.layers.1.mlp.up_proj.weight', 'BF16', [40, 24], raw, dec)

# integers
iv = [-(2**40), 2**53 - 1, 0, 123456789, -7, 2**31, 42, -1, 999999999999, 1]
add('model.position_ids', 'I64', [10], b''.join(struct.pack('<q', v) for v in iv), iv)
uv = list(range(256))
add('buf.u8', 'U8', [256], bytes(uv), uv)
i8v = [-128, -1, 0, 1, 127, -55, 33, 2, -2, 64, -64, 100, -100, 5, -5, 0]
add('buf.i8', 'I8', [16], b''.join(struct.pack('<b', v) for v in i8v), i8v)
i16v = [-32768, 32767, 0, -1234, 5678, 1, -1, 300, -300]
add('buf.i16', 'I16', [9], b''.join(struct.pack('<h', v) for v in i16v), i16v)
i32v = [-2**31, 2**31 - 1, 0, 123456789, -987654321]
add('buf.i32', 'I32', [5], b''.join(struct.pack('<i', v) for v in i32v), i32v)
bv = [1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0]
add('mask.bool', 'BOOL', [20], bytes(bv), bv)

# F8 reference byte patterns (values from the OCP FP8 spec)
e4m3_bytes = [0x38, 0x7E, 0x08, 0x01, 0xB8, 0x00, 0x7F, 0x40]   # 1, 448, 2^-6, 2^-9, -1, 0, NaN, 2
e4m3_vals  = [1.0, 448.0, 2**-6, 2**-9, -1.0, 0.0, float('nan'), 2.0]
add('fp8.e4m3', 'F8_E4M3', [8], bytes(e4m3_bytes), e4m3_vals)
e5m2_bytes = [0x3C, 0x7B, 0x7C, 0x01, 0xBC, 0x00, 0x7D, 0x40]   # 1, 57344, +Inf, 2^-16, -1, 0, NaN, 2
e5m2_vals  = [1.0, 57344.0, float('inf'), 2**-16, -1.0, 0.0, float('nan'), 2.0]
add('fp8.e5m2', 'F8_E5M2', [8], bytes(e5m2_bytes), e5m2_vals)

# scalar, empty, zeros, nan/inf mix
add('scalar.temp', 'F32', [], f32(0.6931471805599453), [dec_f32(f32(0.6931471805599453))])
add('empty.none', 'F32', [0, 4], b'', [])
zv = [0.0] * 50 + [random.gauss(0, 1) for _ in range(50)]
raw = b''.join(f32(v) for v in zv)
add('sparse.bias', 'F32', [100], raw, [dec_f32(raw[i*4:i*4+4]) for i in range(100)])
nv = [1.0, float('nan'), float('inf'), float('-inf'), 0.0, -2.0]
add('special.vals', 'F32', [6], b''.join(f32(v) for v in nv), nv)

# ---- assemble file ----
header = {'__metadata__': {'format': 'pt', 'test': 'fixture'}}
blob = b''
expected = {}
for name, dtype, shape, raw, values in tensors:
    header[name] = {'dtype': dtype, 'shape': shape, 'data_offsets': [len(blob), len(blob) + len(raw)]}
    finite = [v for v in values if not math.isnan(v) and not math.isinf(v)]
    n = len(finite)
    mean = sum(finite) / n if n else None
    std = math.sqrt(sum((v - mean) ** 2 for v in finite) / n) if n else None
    expected[name] = {
        'dtype': dtype, 'shape': shape, 'numel': math.prod(shape), 'bytes': len(raw),
        'begin': header[name]['data_offsets'][0], 'end': header[name]['data_offsets'][1],
        'finite': n, 'zeros': sum(1 for v in finite if v == 0),
        'nans': sum(1 for v in values if math.isnan(v)),
        'infs': sum(1 for v in values if math.isinf(v)),
        'min': min(finite) if n else None, 'max': max(finite) if n else None,
        'mean': mean, 'std': std,
    }
    blob += raw
hj = json.dumps(header)
while len(hj) % 8: hj += ' '
hb = hj.encode()
with open('fixture.safetensors', 'wb') as f:
    f.write(struct.pack('<Q', len(hb))); f.write(hb); f.write(blob)
with open('expected.json', 'w') as f:
    json.dump(expected, f, indent=1)
print('fixture.safetensors:', 8 + len(hb) + len(blob), 'bytes,', len(tensors), 'tensors')