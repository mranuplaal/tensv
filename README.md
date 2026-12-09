# Safetensors Explorer

A web-based explorer for inspecting `.safetensors` files (PyTorch weight files) directly in the browser.

[![Demo](https://img.shields.io/badge/demo-online-blue?logo=github)](https://mranuplaal.github.io/tensv/)

## Features

- **Client-side only** — your weights never leave your computer
- **Zero dependencies** — pure JavaScript, no Python or external tools
- **Rich visualization**:
  - Memory layout map (interactive byte offsets)
  - Weight histograms and distribution plots
  - Matrix heatmaps for 2D weight matrices
  - Sparklines for 1D tensors
- **Dtype support**:
  - F64, F32, F16, BF16
  - F8 (E4M3, E5M2)
  - I64, I32, I16, I8, U64, U32, U16, U8
  - BOOL
- **Tensor exploration**:
  - Sort and filter tensors by name, dtype, shape, size
  - Module tree view
  - Exact byte range and offset information
  - Statistics: mean, std, min, max, NaN/Inf counts

## Quick Start

#### Local Usage (Recommended)

1. **Download** the file:
   ```bash
   curl -L "https://raw.githubusercontent.com/mranuplaal/tensv/main/safetensors-explorer.html" -o safetensors-explorer.html
   ```
2. **Open** `safetensors-explorer.html` in any modern browser (Chrome, Firefox, Edge, Safari)
3. Click "Choose files…" or drag & drop `.safetensors` files
4. Explore tensors, shapes, dtype breakdown, and weight distributions

**Note:** GitHub serves raw `.html` files as `text/plain`, so you need to download and open locally, or use a web server to view it properly.

#### Online Usage (GitHub Pages)

Open in your browser: https://mranuplaal.github.io/tensv/

No download or local setup required!

#### Alternative: Download from Release

https://github.com/mranuplaal/tensv/releases/tag/v1.0.0

## File Format Support

The tool supports the [safetensors file format](https://huggingface.co/docs/safetensors/index):
- Header: 8-byte length prefix + JSON metadata (padded to 8-byte alignment)
- Data: Raw tensor bytes in row-major order
- Sharded models: Drop multiple files at once

## Development

### Testing

The project includes comprehensive tests for the core parsing and decoding logic:

```bash
cd tests
npm install
node test_core.mjs
node test_ui.mjs
```

### Regenerating Test Fixtures

```bash
cd tests
python3 make_fixture.py
```

This generates `fixture.safetensors` and `expected.json` for testing.

## Project Structure

```
├── safetensors-explorer.html  # Main application (single-file, self-contained)
├── sample.safetensors         # Sample file for testing
├── tests/                     # Test suite
│   ├── test_core.mjs          # Unit tests for parsing/decoding
│   ├── test_ui.mjs            # UI integration tests
│   ├── make_fixture.py        # Fixture generator
│   ├── expected.json          # Expected test values
│   └── package.json
└── serve/                     # Alternative location (mirrors root)
```

## API Reference (Core Functions)

The core logic is exposed as pure functions that can be reused:

- `readHeader(file)` — Parse safetensors header, return tensors and metadata
- `decodeBuffer(buffer, dtype)` — Decode raw bytes to Float64Array values
- `computeStats(vals)` — Compute mean, std, min, max, NaN/Inf counts
- `histogram(vals, stats, bins)` — Generate distribution histogram
- `sampleValues(vals, cap)` — Sample large arrays
- `buildDemoSafetensors()` — Generate a demo model in memory

## License

MIT — feel free to use, modify, and distribute

## Acknowledgments

- [safetensors](https://github.com/huggingface/safetensors) — the file format
- Inspired by Hugging Face's safetensors viewer and other model inspection tools