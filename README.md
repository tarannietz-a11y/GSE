# GSE — Game Systems Environment

GSE is a Python-based environment for inspecting compute resources, benchmarking game-oriented workloads, and running local development tools in Google Colab or regular Linux.

> **Scope:** GSE does not turn Google Colab into a publicly exposed remote desktop or cloud-gaming host. Colab is used for development, hardware inspection, and permitted benchmarks. Public game streaming requires a separately provisioned host whose provider permits that workload.

## Quickstart

```bash
git clone https://github.com/tarannietz-a11y/GSE.git
cd GSE
uv sync
uv run gse doctor
uv run gse benchmark
```

## Commands

- `gse doctor` — report Python, OS, CPU, RAM, GPU, CUDA and display capabilities.
- `gse benchmark` — run a small CPU benchmark and optional PyTorch GPU benchmark.
- `gse serve` — start a localhost-only development status page.

## Principles

- CPU-first; no GPU required for core features.
- GPU-optional; detect accelerators without requiring CUDA.
- Minimal base dependencies; standard library only.
- Portable between Colab and ordinary Linux.
- Explicitly distinguish detected hardware from usable capabilities.

## Colab

Open `notebooks/colab.ipynb` in Google Colab. It clones this repository and installs it with `uv`.

## Development

```bash
uv sync --dev
uv run pytest
uv run gse doctor --json
```

## Status

Early development — initial diagnostics and benchmark foundation.
