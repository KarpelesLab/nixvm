# Live update benchmark

Run this check on x86-64 Linux with KVM, Python 3, GCC and static libc.
It uses the running binary's [local restart](control.md#update-a-running-vm)
path. Release downloads and installation are outside the measurement.

```sh
cargo build --locked --release --features fstool,vnc --bin nixvm
python3 scripts/benchmark-updates.py --iterations 100 > updates.csv
```

To run the load inside a container, install the
[Docker test prerequisites](docker.md#try-it-on-x86-64-linux) and use
the Alpine archive from that guide. The daemon runs inside the VM. The
test leaves two other containers running, one frozen with its cgroup
limits changed. After the last update it resumes that container and
checks the limits, network isolation and cleanup.

```sh
archive=alpine-minirootfs-3.20.10-x86_64.tar.gz
python3 scripts/benchmark-updates.py --docker "$archive" \
    --memory 1G --cpus 4 --touch-mib 64 --iterations 100 > docker-updates.csv
```

## What the test measures

* Two guest processes exchange increasing sequence numbers and their
  complements on one TCP loopback connection. The listener closes after
  accepting once. Every update must be followed by a new, correct reply.
  This workload runs offline. The CLI test
  `tcp_across_rollback_and_replacement` separately exercises a host-backed
  TCP socket through two failed transfers and a successful takeover.
* The guest writes each page of the requested working set, updates it
  during the run, verifies a counter in a sparse file at every handoff,
  and checks every page again at exit. Leave room in the VM for the
  kernel, processes, page tables and any Docker workloads.
* Each CSV row includes the supervisor and worker PIDs, open descriptor
  counts and resident set sizes from Linux procfs. The worker must be
  the supervisor's only child, and the preceding worker must exit. The
  check allows two extra descriptors after startup. For runs of 30 or
  more updates it also limits median RSS growth to 64 MiB per process,
  comparing samples 6–15 with the last ten. Shared pages count toward
  RSS when mapped into a process's resident set. The first sample can
  include the original VM during teardown.
* `pause_us` covers the final stop of the source CPUs through publication
  of the restored state immediately before scheduling. `request_us`
  includes the controller process, spawning the replacement, reaching a
  safe stopping point, the handoff and the reply. Remote application
  latency and time to the next guest instruction can differ from both.
  The summary on stderr reports medians and the nearest-rank 95th
  percentile for the pause.

## Example measurements

On a Linux KVM host with a Ryzen Threadripper 9970X, four guest vCPUs,
Docker Engine 29.5.2 and overlay2, a 1 GiB VM with a 64 MiB load
completed 100 updates and 3,952 TCP round trips. Median pause was
67.14 ms, p95 was 73.39 ms and median request time was 80.67 ms.
The active worker had 93 open descriptors after each update. The
supervisor settled at six. These are example runs on a shared machine.

The following table shows median pause time in milliseconds. Each row
uses ten handoffs with a fixed working set and three handoffs with a
larger working set. Docker and the other containers consume additional
memory in both cases.

| VM RAM | 64 MiB touched | Half of VM RAM touched |
|---:|---:|---:|
| 1 GiB | 63.40 | 100.35 |
| 2 GiB | 61.94 | 143.57 |
| 4 GiB | 64.46 | 213.19 |
| 8 GiB | 68.71 | 428.09 |
| 16 GiB | 72.71 | 755.63 |

Sharing the backing descriptors avoids copying page contents. Walking
the mappings and reconstructing each process's page tables still costs
time as the resident working set grows.

Run one size at a time and choose sizes that fit the available host
memory. The largest run touches 8 GiB in addition to Docker's own data.

```sh
for gib in 1 2 4 8 16; do
    python3 scripts/benchmark-updates.py --docker "$archive" --memory "${gib}G" \
        --touch-mib 64 --iterations 10 > "fixed-$gib.csv"
    python3 scripts/benchmark-updates.py --docker "$archive" --memory "${gib}G" \
        --touch-mib "$((gib * 512))" --iterations 3 > "resident-$gib.csv"
done
```
