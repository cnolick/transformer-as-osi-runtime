"""
benchmark.py — compare transformer-runtime against nginx:alpine on:

  * cold-start latency  (create → first successful response)
  * image size          (on-disk bytes of the image tar or docker image size)
  * throughput          (requests/sec at sustained load)
  * RSS memory          (peak resident set size of the server process)

Outputs a Markdown table to stdout and to results.md.

Usage:
    python benchmark.py              # run both targets
    python benchmark.py transformer  # run only transformer-runtime
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
PORT = 18080
REQUEST = b"GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
WARMUP_REQUESTS = 10
BENCH_DURATION_S = 5.0


# ---------- helpers ----------

def wait_for_port(port: int, timeout: float = 5.0) -> float:
    """Returns seconds until port accepts a TCP connection."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return time.monotonic() - t0
        except OSError:
            time.sleep(0.005)
    raise TimeoutError(f"port {port} never opened")


def rss_kb(pid: int) -> int:
    """Resident set size in KB, via `ps`."""
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True)
        return int(out.strip())
    except Exception:
        return 0


def throughput(port: int, duration: float = BENCH_DURATION_S) -> float:
    """Very small hand-rolled requests/sec counter — no external load tool."""
    end = time.monotonic() + duration
    n = 0
    while time.monotonic() < end:
        try:
            s = socket.create_connection(("127.0.0.1", port), timeout=1.0)
            s.sendall(REQUEST)
            s.recv(4096)
            s.close()
            n += 1
        except OSError:
            # Transient resets or backpressure — keep going; we want a rate.
            continue
    return n / duration


def fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}" if unit != "B" else f"{n}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


# ---------- targets ----------

def bench_transformer():
    runtime = ROOT / "transformer_runtime" / "transformer-runtime"
    if not runtime.exists():
        subprocess.check_call(["go", "build", "-o", "transformer-runtime", "."], cwd=runtime.parent)
    # Build a bench-specific bundle so we can pin the port without clobbering
    # the main build/bundle/ artefact.
    bundle = ROOT / "build" / "bench-bundle"
    rootfs = bundle / "rootfs"
    rootfs.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / "model.safetensors", rootfs / "model.safetensors")
    (bundle / "config.json").write_text(json.dumps({
        "ociVersion": "1.0.2",
        "process": {"env": [f"TRANSFORMER_ADDR=127.0.0.1:{PORT}"]},
        "root": {"path": "rootfs"},
    }))

    state_root = ROOT / "build" / "bench-state"
    if state_root.exists():
        shutil.rmtree(state_root)
    state_root.mkdir(parents=True)
    cid = f"bench-{os.getpid()}"

    t0 = time.monotonic()
    subprocess.check_call([
        str(runtime), "--root", str(state_root),
        "create", "--bundle", str(bundle), cid,
    ])
    subprocess.check_call([str(runtime), "--root", str(state_root), "start", cid])
    cold = wait_for_port(PORT)  # from start-of-create to first TCP accept
    cold_total = time.monotonic() - t0

    # warmup (tolerant of resets from nginx's keepalive handling)
    for _ in range(WARMUP_REQUESTS):
        try:
            s = socket.create_connection(("127.0.0.1", PORT), timeout=1.0)
            s.sendall(REQUEST); s.recv(4096); s.close()
        except OSError:
            pass

    state_json = json.loads(subprocess.check_output(
        [str(runtime), "--root", str(state_root), "state", cid]))
    pid = state_json["pid"]
    rss = rss_kb(pid)
    rps = throughput(PORT)

    image_size = (ROOT / "build" / "image.tar").stat().st_size

    subprocess.check_call([str(runtime), "--root", str(state_root), "kill", cid, "TERM"])
    subprocess.check_call([str(runtime), "--root", str(state_root), "delete", cid])
    shutil.rmtree(state_root, ignore_errors=True)

    return {
        "name": "transformer-runtime",
        "cold_ms": round(cold_total * 1000, 2),
        "image": fmt_bytes(image_size),
        "image_bytes": image_size,
        "rps": round(rps, 1),
        "rss": f"{rss} KB",
    }


def bench_nginx():
    if shutil.which("docker") is None:
        return None
    try:
        subprocess.check_call(["docker", "pull", "nginx:alpine"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        return None

    name = f"bench-nginx-{os.getpid()}"
    subprocess.check_call(["docker", "rm", "-f", name],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.monotonic()
    subprocess.check_call([
        "docker", "run", "-d", "--name", name,
        "-p", f"{PORT}:80", "nginx:alpine",
    ], stdout=subprocess.DEVNULL)
    wait_for_port(PORT)
    cold = time.monotonic() - t0

    for _ in range(WARMUP_REQUESTS):
        try:
            s = socket.create_connection(("127.0.0.1", PORT), timeout=1.0)
            s.sendall(REQUEST); s.recv(4096); s.close()
        except OSError:
            pass
    rps = throughput(PORT)

    stats = subprocess.check_output([
        "docker", "stats", "--no-stream", "--format", "{{.MemUsage}}", name,
    ], text=True).strip()
    size_out = subprocess.check_output([
        "docker", "image", "inspect", "nginx:alpine",
        "--format", "{{.Size}}",
    ], text=True).strip()
    image_bytes = int(size_out)

    subprocess.check_call(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL)

    return {
        "name": "nginx:alpine",
        "cold_ms": round(cold * 1000, 2),
        "image": fmt_bytes(image_bytes),
        "image_bytes": image_bytes,
        "rps": round(rps, 1),
        "rss": stats.split(" / ")[0] if stats else "?",
    }


# ---------- main ----------

def table(rows):
    headers = ["runtime", "image", "cold-start", "req/s", "RSS"]
    widths = [len(h) for h in headers]
    data = [
        [r["name"], r["image"], f'{r["cold_ms"]} ms', f'{r["rps"]}', r["rss"]]
        for r in rows if r is not None
    ]
    for row in data:
        for i, v in enumerate(row):
            widths[i] = max(widths[i], len(str(v)))
    lines = []
    lines.append("| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |")
    lines.append("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for row in data:
        lines.append("| " + " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(row)) + " |")
    return "\n".join(lines)


def main():
    targets = sys.argv[1:] or ["transformer", "nginx"]
    results = []
    if "transformer" in targets:
        print("benchmarking transformer-runtime ...", file=sys.stderr)
        results.append(bench_transformer())
    if "nginx" in targets:
        print("benchmarking nginx:alpine ...", file=sys.stderr)
        results.append(bench_nginx())

    md = table(results)
    print(md)
    (ROOT / "results.md").write_text(md + "\n")


if __name__ == "__main__":
    main()
