"""Small diagnostic benchmarks; not a substitute for game-specific profiling."""
from __future__ import annotations
import math
import time
from typing import Any

def run_cpu_benchmark(iterations: int = 1_000_000) -> dict[str, Any]:
    if iterations < 1:
        raise ValueError("iterations must be greater than zero")
    start = time.perf_counter()
    accumulator = 0.0
    for i in range(1, iterations + 1):
        accumulator += math.sqrt(i) * 0.5
    elapsed = time.perf_counter() - start
    return {
        "name": "cpu_sqrt_accumulate", "iterations": iterations,
        "elapsed_seconds": elapsed,
        "operations_per_second": iterations / elapsed if elapsed else None,
        "checksum": accumulator,
    }

def run_gpu_benchmark(size: int = 1024, repeats: int = 5) -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "PyTorch is not installed"}
    if not torch.cuda.is_available():
        return {"available": False, "reason": "PyTorch CUDA is not available"}
    if size < 1 or repeats < 1:
        raise ValueError("size and repeats must be greater than zero")
    device = torch.device("cuda")
    a, b = torch.rand((size, size), device=device), torch.rand((size, size), device=device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        c = a @ b
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "available": True, "device": torch.cuda.get_device_name(0),
        "matrix_size": size, "repeats": repeats, "elapsed_seconds": elapsed,
        "average_seconds": elapsed / repeats, "checksum": float(c[0, 0].item()),
    }
