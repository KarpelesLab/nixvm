#!/usr/bin/env python3
"""Exercise live updates with one busy TCP connection on Linux x86-64."""

import argparse
import csv
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
VM = os.environ.get("NIXVM", "target/release/nixvm")


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def next_line(log, prefix, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = log.readline()
        if line.startswith(prefix):
            return line.strip()
        if not line:
            time.sleep(0.005)
    raise TimeoutError(f"waiting for {prefix!r} in {log.name}")


def resources(pid):
    proc = Path("/proc") / pid
    fields = dict(line.split(":", 1) for line in (proc / "status").read_text().splitlines())
    return fields["PPid"].strip(), len(list((proc / "fd").iterdir())), int(fields["VmRSS"].split()[0])


def measure(sock, commands, log, iterations):
    def ctl(*args):
        text = subprocess.check_output([VM, "ctl", "--control", sock, *args],
                                       text=True, timeout=150)
        return dict(line.split(" ", 1) for line in text.splitlines())

    next_line(log, "Ready for updates", timeout=180)
    owner = prev = ctl("status")["host-pid"]
    last = 0
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["update", "pause_us", "request_us", "tcp_rounds", "supervisor",
                     "worker", "supervisor_fds", "worker_fds", "supervisor_kib", "worker_kib"])
    pauses, totals, sizes = [], [], []
    for i in range(1, iterations + 1):
        start = time.monotonic_ns()
        reply = ctl("update", "restart")
        total = (time.monotonic_ns() - start) // 1000
        pid = reply["host-pid"]
        require(pid != prev and reply["supervisor-pid"] == owner, reply)
        require(reply["ram-transfer"] == "shared", reply)
        commands.write(b"p")
        commands.flush()
        n = int(next_line(log, "round ").split()[1])
        require(n > last, "TCP connection stalled")
        last = n
        # The previous worker sends its control reply before exiting.
        deadline = time.monotonic() + 10
        if prev != owner:
            while Path("/proc", prev).exists():
                require(time.monotonic() < deadline, f"worker {prev} was never reaped")
                time.sleep(0.005)
        prev = pid
        parent, fds, rss = resources(pid)
        require(parent == owner, f"worker {pid} belongs to {parent}, expected {owner}")
        children = set()
        for listing in Path("/proc", owner, "task").glob("*/children"):
            try:
                children.update(listing.read_text().split())
            except FileNotFoundError:
                pass  # A transient supervisor thread finished.
        require(children == {pid}, f"unexpected workers {children}")
        _, pfds, prss = resources(owner)
        if i <= 2:
            baseline = pfds, fds  # First handoff also tears down the original VM.
        require(pfds <= baseline[0] + 2 and fds <= baseline[1] + 2, "descriptor growth")
        pauses.append(int(reply["pause-us"]))
        totals.append(total)
        sizes.append((prss, rss))
        output.writerow([i, pauses[-1], total, n, owner, pid, pfds, fds, prss, rss])
        sys.stdout.flush()
    commands.write(b"q")
    commands.flush()
    next_line(log, "load verified")
    # Compare averages after startup to avoid counting pages still mapped
    # during initial teardown, or failing due to one large resident sample.
    if iterations >= 30:
        for index, role in enumerate(("supervisor", "worker")):
            before = statistics.median(s[index] for s in sizes[5:15])
            after = statistics.median(s[index] for s in sizes[-10:])
            require(after <= before + 65536, f"{role} RSS grew {after-before} KiB")
    p95 = sorted(pauses)[math.ceil(iterations * .95) - 1]
    print(f"{iterations} handoffs, {last} TCP round trips, median pause "
          f"{statistics.median(pauses)/1000:.2f} ms, p95 {p95/1000:.2f} ms, "
          f"median request {statistics.median(totals)/1000:.2f} ms, "
          f"supervisor and worker RSS (KiB) {sizes[0]} to {sizes[-1]}", file=sys.stderr)


def run(args, tmp):
    guest = tmp / "update-load"
    subprocess.run(["gcc", "-static", "-O2", ROOT / "tests/guest/update_load.c",
                    "-o", guest], check=True)
    if args.docker:
        env = dict(os.environ, NIXVM_DOCKER_MEMORY=args.memory,
                   NIXVM_DOCKER_CPUS=str(args.cpus), NIXVM_DOCKER_RESTARTS=str(args.iterations),
                   NIXVM_DOCKER_BENCHMARK=str(guest), NIXVM_BENCH_MIB=str(args.touch_mib))
        subprocess.run(["bash", ROOT / "scripts/docker-in-nixvm.sh", args.docker, "--restart"],
                       check=True, env=env)
        return
    sock = tmp / "ctl"
    with (tmp / "out").open("wb") as output, (tmp / "out").open() as log:
        cmd = [VM, "run", "--empty-root", "--control", sock, "--no-network", "--mem", args.memory,
               "--cpus", str(args.cpus), "--workdir", tmp, "--", "/work/update-load",
               str(args.touch_mib)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=output, start_new_session=True)
        try:
            measure(sock, proc.stdin, log, args.iterations)
            require(proc.wait(timeout=30) == 0, "load failed")
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--memory", default="1G")
    parser.add_argument("--touch-mib", type=int, default=64)
    parser.add_argument("--docker", type=Path, metavar="ALPINE_TAR_GZ")
    parser.add_argument("--attached", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.iterations, args.cpus, args.touch_mib) < 1:
        parser.error("counts and working set must be positive")
    if args.attached:
        sock, fifo, output = args.attached
        with open(fifo, "wb") as commands, open(output) as log:
            measure(sock, commands, log, args.iterations)
    else:
        with tempfile.TemporaryDirectory(prefix="nixvm-load-") as tmp:
            run(args, Path(tmp))


if __name__ == "__main__":
    main()
