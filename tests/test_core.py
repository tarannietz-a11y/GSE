from gse.benchmark import run_cpu_benchmark
from gse.hardware import collect_diagnostics

def test_diagnostics_has_expected_sections():
    result = collect_diagnostics()
    assert "python" in result
    assert "cpu_logical_cores" in result
    assert "gpu" in result
    assert "display" in result

def test_cpu_benchmark_returns_metrics():
    result = run_cpu_benchmark(iterations=100)
    assert result["iterations"] == 100
    assert result["elapsed_seconds"] >= 0
    assert result["checksum"] > 0
