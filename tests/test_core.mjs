// Cross-check the app's core (extracted from the HTML) against the Python fixture.
import { readFileSync, writeFileSync } from 'node:fs';

const html = readFileSync(new URL('../safetensors-explorer.html', import.meta.url), 'utf8');

// 1) syntax-check the FULL inline script
const fullScript = html.split('<script>')[1].split('</script>')[0];
writeFileSync(new URL('./_full_script.js', import.meta.url), fullScript);

// 2) extract + eval the pure core
const core = html.split('/*__CORE_START__*/')[1].split('/*__CORE_END__*/')[0];
const C = new Function(core + '\nreturn {DTYPES,parseHeader,readHeader,decodeBuffer,computeStats,histogram,sampleValues,buildDemoSafetensors,numelOf};')();

let pass = 0, fail = 0;
const ok = (cond, msg) => { if (cond) { pass++; } else { fail++; console.error('  FAIL:', msg); } };
const close = (a, b, tol = 1e-6) => {
  if (a == null && b == null) return true;
  if (a == null || b == null || Number.isNaN(a) !== Number.isNaN(b)) return false;
  if (Number.isNaN(a) && Number.isNaN(b)) return true;
  return Math.abs(a - b) <= tol + tol * Math.abs(b);
};

// ---- fixture round-trip ----
const bytes = readFileSync(new URL('./fixture.safetensors', import.meta.url));
const file = new File([bytes], 'fixture.safetensors');
const H = await C.readHeader(file);
const expected = JSON.parse(readFileSync(new URL('./expected.json', import.meta.url), 'utf8'));

ok(H.warnings.length === 0, 'no header warnings, got: ' + JSON.stringify(H.warnings));
ok(H.tensors.length === Object.keys(expected).length, 'tensor count');
ok(H.metadata && H.metadata.format === 'pt', 'metadata parsed');
ok(H.tensors.every((t, i) => i === 0 || H.tensors[i-1].begin <= t.begin), 'sorted by offset');

for (const t of H.tensors) {
  const e = expected[t.name];
  ok(!!e, 'expected entry for ' + t.name);
  if (!e) continue;
  ok(t.dtype === e.dtype && JSON.stringify(t.shape) === JSON.stringify(e.shape), t.name + ' dtype/shape');
  ok(t.begin === e.begin && t.end === e.end && t.bytes === e.bytes && t.numel === e.numel, t.name + ' offsets/sizes');
  if (t.numel === 0) continue;
  const buf = bytes.buffer.slice(bytes.byteOffset + H.dataStart + t.begin, bytes.byteOffset + H.dataStart + t.end);
  const vals = C.decodeBuffer(buf, t.dtype);
  ok(vals && vals.length === t.numel, t.name + ' decoded length');
  const s = C.computeStats(vals);
  ok(s.finite === e.finite && s.zeros === e.zeros && s.nans === e.nans && s.infs === e.infs,
     `${t.name} counts: got fin=${s.finite} z=${s.zeros} nan=${s.nans} inf=${s.infs}, want fin=${e.finite} z=${e.zeros} nan=${e.nans} inf=${e.infs}`);
  ok(close(s.min, e.min) && close(s.max, e.max), `${t.name} min/max: got ${s.min}/${s.max}, want ${e.min}/${e.max}`);
  ok(close(s.mean, e.mean) && close(s.std, e.std), `${t.name} mean/std: got ${s.mean}/${s.std}, want ${e.mean}/${e.std}`);
  const h = C.histogram(vals, s, 60);
  if (h) ok([...h.counts].reduce((a, b) => a + b, 0) === s.finite, t.name + ' histogram total');
}

// spot-check exact decoded values
const byName = Object.fromEntries(H.tensors.map(t => [t, t.name]));
const get = (name) => {
  const t = H.tensors.find(t => t.name === name);
  const buf = bytes.buffer.slice(bytes.byteOffset + H.dataStart + t.begin, bytes.byteOffset + H.dataStart + t.end);
  return C.decodeBuffer(buf, t.dtype);
};
const pos = get('model.position_ids');
ok(pos[0] === -(2**40) && pos[1] === 2**53 - 1 && pos[8] === 999999999999, 'I64 exact values');
const e4 = get('fp8.e4m3');
ok(e4[0] === 1 && e4[1] === 448 && e4[3] === 2**-9 && Number.isNaN(e4[6]) && !Number.isFinite(e4[1]) === false, 'E4M3 reference values');
const e5 = get('fp8.e5m2');
ok(e5[0] === 1 && e5[1] === 57344 && e5[2] === Infinity && e5[3] === 2**-16 && Number.isNaN(e5[6]), 'E5M2 reference values');
const sc = get('scalar.temp');
ok(Math.abs(sc[0] - 0.6931471805599453) < 1e-7, 'scalar value');

// ---- demo builder round-trip ----
const demoBuf = C.buildDemoSafetensors();
const demoFile = new File([demoBuf], 'demo.safetensors');
const D = await C.readHeader(demoFile);
ok(D.warnings.length === 0, 'demo: no warnings ' + JSON.stringify(D.warnings));
ok(D.tensors.length === 4 * 10 + 4, 'demo tensor count = ' + D.tensors.length);
ok(D.metadata && D.metadata.format === 'pt', 'demo metadata');
let allFinite = true, totalElems = 0;
for (const t of D.tensors) {
  const buf = demoBuf.slice(D.dataStart + t.begin, D.dataStart + t.end);
  const vals = C.decodeBuffer(buf, t.dtype);
  ok(vals && vals.length === t.numel, 'demo decode ' + t.name);
  totalElems += t.numel;
  if (t.dtype !== 'BOOL' && t.name !== 'model.position_ids') {
    const s = C.computeStats(vals);
    if (s.nans || s.infs || !Number.isFinite(s.mean)) { allFinite = false; console.error('  non-finite demo tensor:', t.name); }
  }
}
ok(allFinite, 'demo weights all finite');
const dpos = (() => { const t = D.tensors.find(t => t.name === 'model.position_ids'); return C.decodeBuffer(demoBuf.slice(D.dataStart + t.begin, D.dataStart + t.end), t.dtype); })();
ok(dpos.length === 256 && dpos[0] === 0 && dpos[255] === 255, 'demo position_ids sequence');
console.log('demo model:', D.tensors.length, 'tensors,', totalElems.toLocaleString(), 'params,', demoBuf.byteLength, 'bytes');

// ---- error handling ----
let threw = false;
try { await C.readHeader(new File([new Uint8Array(64)], 'junk.safetensors')); } catch { threw = true; }
ok(threw, 'rejects junk file');
threw = false;
try { await C.readHeader(new File([new Uint8Array(4)], 'tiny')); } catch { threw = true; }
ok(threw, 'rejects tiny file');

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);