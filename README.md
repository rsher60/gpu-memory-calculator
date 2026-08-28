# GPU Memory & KV Cache Calculator

A single self-contained HTML page that estimates how much GPU VRAM an LLM deployment actually needs — starting from a naive back-of-envelope estimate, then layering in how [vLLM](https://github.com/vllm-project/vllm)'s PagedAttention actually allocates memory: block-based KV cache paging, internal fragmentation, fixed CUDA/framework overhead, and the prefill activation spike that's usually the real ceiling on batch size, not the steady-state KV cache pool.

**Live demo:** enable GitHub Pages on this repo (Settings → Pages → Deploy from branch → `main` / `root`) and it'll be served at `https://rsher60.github.io/gpu-memory-calculator/`.

## What it does

1. **Model config** — pick a known model (auto-fills layers, attention heads, KV heads, head dim from its published Hugging Face `config.json`) or enter your own; handles dense and Mixture-of-Experts models separately.
2. **Naive memory estimate** — weights + a straight, unpaged KV cache. The number most people size a GPU deployment against.
3. **vLLM / PagedAttention breakdown** — paged KV cache, internal fragmentation from block rounding, fixed engine overhead, and the prefill activation spike — giving both steady-state and peak VRAM.
4. **Scaling insights** — blocks per sequence, max concurrent batch size, and GPUs required (peak-aware).

Every number on the page shows the formula that produced it.

## Usage

It's a static page with no dependencies and no backend — open `index.html` in a browser, or serve it from anywhere (GitHub Pages, any static host, or just double-click the file locally). Nothing you type ever leaves your browser.

## Background

Built while working through GPU memory sizing for a vLLM multi-model serving project — the naive weights-plus-KV-cache math kept looking safe right up until real batched prefill traffic proved it wasn't. Full write-up on the formulas (and the same worked example this repo ships with) on Substack — link added once published.

## License

MIT — see [LICENSE](LICENSE).
