# Software CPUs in nixvm

Every build uses [rsemu](https://github.com/rsemu/rsemu) for software
execution. This includes the CLI, embedded VMs, WebAssembly and builds
with `--no-default-features`.

| Guest | Software core | Native acceleration |
| --- | --- | --- |
| x86-64 and i386 compatibility mode | `rsemu-cpu-x86` | KVM on Linux x86-64 |
| AArch64 | `rsemu-cpu-arm` A64 | Hypervisor.framework on macOS arm64 |
| ARMv7 and ARMv6 programs in an AArch64 guest | `rsemu-cpu-arm` A-profile | None |

The VM picks one backend at startup. It prefers hardware when available
for the guest architecture. An initial 32-bit ARM program selects rsemu
automatically. For a mixed ARM workload that starts with a 64-bit program,
use `--interp`, `NIXVM_INTERP=1` or `SandboxBuilder::prefer_interp`.

The old `NIXVM_INTERP=nixvm` and `NIXVM_INTERP=rsemu` settings both force
software execution. The Cargo features `interp` and `rsemu` remain accepted
for existing manifests. The runtime backend name is now `rsemu` on every
software path. Existing Rust constructor names resolve to the same backend.

## Responsibilities

The CPU crates decode and execute instructions, maintain architectural
state and exit to nixvm for system calls and exceptions. nixvm supplies
the guest ABI, memory mappings, scheduling, signal delivery, debugger
interfaces and [snapshots](snapshot.md). It derives guest capabilities
from the configured cores. Snapshot compatibility depends on the features
the guest could have seen, including when migrating from older builds.

AArch64 and x86 use `rsemu-core`'s host-backed RAM store over the same
physical pool used for live handoff. Their MMUs walk the guest page
tables directly. AArch32 uses a 32-bit address window into this pool.
Its adapter resolves different virtual aliases to the same physical
frame for exclusive accesses across host threads.

The x86 core runs the x86-64-v3 model with direct FS and GS base writes
disabled. The ARM core runs with pointer authentication disabled. Darwin
arm64e programs still require HVF.

## Validation

Run the CPU and guest tests with the default build.

```sh
cargo test --lib vcpu::
cargo test --test guest_conformance
cargo test --test snapshot --test snapshot_cli
cargo test --no-default-features --lib vcpu::
```

The x86 and AArch64 differential tests compare instructions with Rosetta
and native Apple silicon respectively. They report known differences
separately. Set `NIXVM_DIFF_STRICT=1` to fail on those differences too.
On Linux x86-64, `NIXVM_X86_DIFF_ORACLE=native` selects native execution.
Host CPU features and implementation-defined results can differ.

```sh
NIXVM_DIFF_STRICT=1 cargo test --test aarch64_diff --test x86_diff --no-fail-fast -- --nocapture
cargo test --release --lib rsemu::parity::speed -- --ignored --nocapture
```

### Upstream reports

| Area | Status |
| --- | --- |
| 32-bit AAA and AAS carry and borrow | [#260](https://github.com/rsemu/rsemu/issues/260) fixed in x86 0.4.5. The full compatibility guest runs in CI. |
| Invalid x86 LOCK and SIMD prefixes | [#261](https://github.com/rsemu/rsemu/issues/261) |
| ARM SIMD and FP16 instructions that trap | [#262](https://github.com/rsemu/rsemu/issues/262) |
| ARM input denormal flag | [#263](https://github.com/rsemu/rsemu/issues/263) |
| x87 rounding flag | [#266](https://github.com/rsemu/rsemu/issues/266) |
