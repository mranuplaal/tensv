// UI smoke test: run the real page in jsdom with a stubbed 2D canvas context.
import { readFileSync } from 'node:fs';
import { JSDOM, VirtualConsole } from 'jsdom';

const html = readFileSync(new URL('../safetensors-explorer.html', import.meta.url), 'utf8');
const errors = [];
const vc = new VirtualConsole();
vc.on('jsdomError', (e) => errors.push('jsdomError: ' + e.message));
vc.on('error', (...a) => errors.push('console.error: ' + a.join(' ')));

const dom = new JSDOM(html, {
  runScripts: 'dangerously',
  pretendToBeVisual: true,
  virtualConsole: vc,
  beforeParse(window){
    const noopCtx = () => new Proxy({}, {
      get(t, p){
        if (p === 'createImageData') return (w, h) => ({ data: new Uint8ClampedArray(w * h * 4), width: w, height: h });
        if (p === 'canvas') return { width: 300, height: 150 };
        return () => {};
      },
      set(){ return true; },
    });
    window.HTMLCanvasElement.prototype.getContext = noopCtx;
  },
});
const { window } = dom;
const { document } = window;
window.onerror = (msg) => errors.push('window.onerror: ' + msg);

let pass = 0, fail = 0;
const ok = (c, m) => { if (c) pass++; else { fail++; console.error('  FAIL:', m); } };
const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
async function waitFor(fn, what, timeout = 5000){
  const t0 = Date.now();
  while (Date.now() - t0 < timeout){
    if (fn()) return true;
    await sleep(25);
  }
  fail++; console.error('  FAIL: timeout waiting for', what);
  return false;
}

// --- demo load ---
$('btnDemo2').click();
await waitFor(() => $('tbody').children.length > 0, 'demo table rows');
ok(!$('app').hidden, 'app visible after demo load');
ok($('drop').style.display === 'none', 'dropzone hidden');
ok($('filelist').children.length === 1, 'one file in sidebar');
ok($('tbody').children.length === 44, '44 tensor rows, got ' + $('tbody').children.length);
ok($('stats').children.length === 5, 'stats strip rendered');
ok($('legend').children.length > 0, 'legend rendered');
ok($('summary').textContent.includes('Parameters'), 'summary rendered');
ok($('metadata').textContent.includes('format'), 'metadata rendered');
ok($('dtypes').textContent.includes('BF16'), 'dtype breakdown');

// --- select a 2D BF16 tensor -> stats + histogram + heatmap ---
const rows = [...$('tbody').children];
const embedRow = rows.find(r => r.textContent.includes('model.embed_tokens.weight'));
embedRow.click();
await waitFor(() => document.querySelectorAll('#detailBody .scell').length >= 6, 'detail stats');
ok($('dname').textContent === 'model.embed_tokens.weight', 'detail name');
ok(document.querySelectorAll('#hist rect').length > 0, 'histogram bars drawn');
ok($('heat') !== null, 'heatmap canvas present');
await waitFor(() => $('heatDims') && $('heatDims').textContent.includes('of 512×128'), 'heatmap dims label');
ok($('detailBody').textContent.includes('shape'), 'shape chip');

// --- 1D tensor -> sparkline ---
const posRow = [...$('tbody').children].find(r => r.textContent.includes('model.position_ids'));
posRow.click();
await waitFor(() => $('spark') !== null, 'sparkline');
ok(document.querySelectorAll('#spark path').length > 0, 'sparkline path drawn');

// --- tree tab ---
document.querySelector('.tab[data-tab=tree]').click();
ok(!$('tab-tree').hidden, 'tree tab visible');
ok(document.querySelectorAll('#tree details').length > 0, 'tree branches');
// expand the collapsed "norm" branch (lazy-built on toggle)
const normDet = [...document.querySelectorAll('#tree details')].find(d => d.querySelector(':scope > summary .seg').textContent === 'norm');
ok(!!normDet, 'norm branch exists');
normDet.open = true;
normDet.dispatchEvent(new window.Event('toggle'));
const leaf = [...document.querySelectorAll('#tree .leaf')].find(b => b.dataset.name === 'model.norm.weight');
ok(!!leaf, 'tree leaf exists after expanding branch');
if (leaf){
  leaf.click();
  await waitFor(() => $('dname') && $('dname').textContent === 'model.norm.weight', 'tree selection');
  ok(leaf.classList.contains('sel'), 'tree leaf highlighted');
}

// --- filters + sorting ---
document.querySelector('.tab[data-tab=table]').click();
$('search').value = 'mlp\\.gate';
$('search').dispatchEvent(new window.Event('input'));
ok($('tbody').children.length === 4, 'regex filter -> 4 gate tensors, got ' + $('tbody').children.length);
$('search').value = '';
$('search').dispatchEvent(new window.Event('input'));
$('dtypeFilter').value = 'F32';
$('dtypeFilter').dispatchEvent(new window.Event('change'));
ok($('tbody').children.length === 9, 'F32 filter -> 9 norm tensors, got ' + $('tbody').children.length);
$('dtypeFilter').value = '';
$('dtypeFilter').dispatchEvent(new window.Event('change'));
document.querySelector('#tbl th[data-k=bytes]').click();
const sizes = [...$('tbody').children].map(r => r.children[4].textContent);
ok(sizes[0].includes('KB') && sizes[0] === '128 KB', 'sorted by size desc, first = ' + sizes[0]);

// --- fixture file end-to-end (FP8 NaN handling in UI) ---
const fx = readFileSync(new URL('./fixture.safetensors', import.meta.url));
await window.loadFiles([new window.File([fx], 'fixture.safetensors')]);
await waitFor(() => $('filelist').children.length === 2, 'second file loaded');
ok($('tbody').children.length === 16, 'fixture rows = 16, got ' + $('tbody').children.length);
const e4row = [...$('tbody').children].find(r => r.textContent.includes('fp8.e4m3'));
e4row.click();
await waitFor(() => document.querySelectorAll('#detailBody .scell').length >= 6, 'fp8 detail');
ok($('detailBody').textContent.includes('1 / 0'), 'NaN/Inf cell shows 1 / 0');
const emptyRow = [...$('tbody').children].find(r => r.textContent.includes('empty.none'));
emptyRow.click();
await waitFor(() => $('dContent') && $('dContent').textContent.includes('Empty tensor'), 'empty tensor note');

// --- reset ---
$('btnReset').click();
ok($('app').hidden && $('drop').style.display !== 'none', 'reset restores dropzone');

ok(errors.length === 0, 'no runtime errors: ' + errors.join(' | '));
console.log(`\nUI smoke: ${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);