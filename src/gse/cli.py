"""Command-line interface for GSE."""
from __future__ import annotations
import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from gse import __version__
from gse.benchmark import run_cpu_benchmark, run_gpu_benchmark
from gse.hardware import collect_diagnostics

def _format_bytes(value: int | None) -> str:
    if value is None:
        return "Unknown"
    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if amount < 1024 or unit == "TiB":
            return f"{amount:.1f} {unit}"
        amount /= 1024
    return "Unknown"

def _print_diagnostics(data: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(data, indent=2))
        return
    print(f"GSE {__version__} — system diagnostics")
    print(f"Python:        {data['python']}")
    print(f"Platform:      {data['platform']}")
    print(f"CPU:           {data['cpu']}")
    print(f"Logical cores: {data['cpu_logical_cores']}")
    print(f"RAM:           {_format_bytes(data['memory_total_bytes'])}")
    gpu = data["gpu"]
    print(f"NVIDIA GPUs:   {', '.join(gpu['nvidia']) or 'Not detected'}")
    print(f"PyTorch:       {gpu['pytorch_version'] or 'Not installed'}")
    print(f"CUDA usable:   {'Yes' if gpu['cuda_available'] else 'No'}")
    display = data["display"]
    print(f"DISPLAY:       {display['display_env'] or 'Not set'}")
    print(f"Wayland:       {display['wayland_display'] or 'Not set'}")

def command_doctor(args: argparse.Namespace) -> int:
    _print_diagnostics(collect_diagnostics(), args.json)
    return 0

def command_benchmark(args: argparse.Namespace) -> int:
    result = {
        "cpu": run_cpu_benchmark(args.iterations),
        "gpu": run_gpu_benchmark(args.gpu_size, args.gpu_repeats),
    }
    print(json.dumps(result, indent=2))
    return 0

class StatusHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path not in ("/", "/health"):
            self.send_error(404)
            return
        body = ("<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
                "<title>GSE status</title><h1>GSE development status</h1>"
                "<p>The local development service is running.</p>"
                "<p>This is a status page, not a game-streaming endpoint.</p>").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[gse-http] {fmt % args}")

def command_serve(args: argparse.Namespace) -> int:
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("The GSE development status server only binds to localhost.", file=sys.stderr)
        return 2
    server = ThreadingHTTPServer((args.host, args.port), StatusHandler)
    print(f"GSE status page: http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping GSE.")
    finally:
        server.server_close()
    return 0

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gse", description="Game Systems Environment")
    parser.add_argument("--version", action="version", version=f"GSE {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="inspect system capabilities")
    doctor.add_argument("--json", action="store_true")
    doctor.set_defaults(func=command_doctor)
    bench = commands.add_parser("benchmark", help="run CPU and optional GPU tests")
    bench.add_argument("--iterations", type=int, default=1_000_000)
    bench.add_argument("--gpu-size", type=int, default=1024)
    bench.add_argument("--gpu-repeats", type=int, default=5)
    bench.set_defaults(func=command_benchmark)
    serve = commands.add_parser("serve", help="run localhost development status page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.set_defaults(func=command_serve)
    return parser

def main() -> None:
    args = build_parser().parse_args()
    raise SystemExit(args.func(args))

if __name__ == "__main__":
    main()
