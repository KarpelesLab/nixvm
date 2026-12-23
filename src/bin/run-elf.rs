//! `run-elf` — a development harness: load a host static ELF and run it on the
//! software interpreter, printing the exit status, any fault, and the
//! unsupported-syscall ledger. Used to bring up real binaries (Alpine busybox).
//!
//! ```text
//! cargo run --bin run-elf -- <host-elf> [guest-argv...]
//! ```

use std::path::PathBuf;

use nixvm::abi::Arch;
use nixvm::fs::{DevFs, MountTable, Overlay, Passthrough, ProcFs, SysFs, TmpFs};
use nixvm::kernel::Kernel;
use nixvm::loader::{ProcessSpec, interp_path, load_dynamic_for_cpu, load_static_for_cpu};
use nixvm::vcpu::GuestMemory;
use nixvm::vcpu::mem::PAGE_SIZE;

const MEM_BYTES: u64 = 512 * 1024 * 1024;

fn main() {
    // The library reads no environment itself: hand it our NIXVM_* settings.
    nixvm::env::Env::from_process().install();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(host) = args.first() else {
        eprintln!("usage: run-elf <host-elf> [guest-argv...]");
        std::process::exit(2);
    };
    let elf = match std::fs::read(host) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("run-elf: cannot read {host}: {e}");
            std::process::exit(2);
        }
    };

    let argv: Vec<String> = if args.len() > 1 {
        args[1..].to_vec()
    } else {
        vec![basename(host)]
    };
    let envp = vec![
        "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin".to_string(),
        "HOME=/root".to_string(),
        "TERM=xterm".to_string(),
        "PWD=/work".to_string(),
    ];

    // Build the mount table first so the loader can read the dynamic linker
    // (PT_INTERP → ld-musl) out of the guest root.
    let mut mounts = MountTable::new();
    // NIXVM_ROOT points `/` at a host Alpine rootfs (read-only lower) with a
    // tmpfs upper (copy-on-write) — the real multi-instance layout.
    if let Ok(root) = std::env::var("NIXVM_ROOT") {
        let lower = Box::new(Passthrough::read_only(root));
        mounts.mount("/", Box::new(Overlay::new(lower, Box::new(TmpFs::new()))));
    } else {
        mounts.mount("/", Box::new(TmpFs::new()));
    }
    mounts.mount("/tmp", Box::new(TmpFs::new()));
    mounts.mount("/dev", Box::new(DevFs::new()));
    mounts.mount("/proc", Box::new(ProcFs::new(1)));
    mounts.mount("/sys", Box::new(SysFs::new(1)));
    mounts.mount(
        "/sys/fs/cgroup",
        Box::new(nixvm::fs::CgroupFs::new(
            nixvm::fs::CgroupTree::shared(),
            nixvm::fs::cgroupfs::ROOT,
        )),
    );
    if let Ok(cwd) = std::env::current_dir() {
        // NIXVM_PROTECT=a:b/c keeps those paths under /work read-only (see
        // `Passthrough::protect`).
        let protect = std::env::var("NIXVM_PROTECT").unwrap_or_default();
        let paths: Vec<&str> = protect.split(':').filter(|p| !p.is_empty()).collect();
        if !paths.is_empty() {
            eprintln!("{}: protecting {paths:?} in /work", env!("CARGO_BIN_NAME"));
        }
        mounts.mount("/work", Box::new(Passthrough::new(cwd).protect(paths)));
    }

    // The address space every embedder gets (`Sandbox`, `Vm`), over a
    // `MEM_BYTES` pool of RAM.
    let mut mem = GuestMemory::with_default_layout(MEM_BYTES);
    // arm64 page tables: what HVF's MMU walks (the interpreter reads either).
    mem.set_guest_arch(Arch::Aarch64)
        .expect("a fresh pool takes any format");
    let spec = ProcessSpec::new(argv, envp);
    // Hardware (HVF, in a codesigned build with the `hvf` feature) when there is
    // some, the interpreter otherwise or with NIXVM_INTERP=1. Chosen before
    // the program is loaded: its hwcaps describe the CPU it runs on, as
    // those of the programs it execs and `/proc/cpuinfo` do.
    let backend = nixvm::vcpu::select(Arch::Aarch64).unwrap();
    let cpu = backend.cpu_features();
    let loaded = if let Some(interp) = interp_path(&elf) {
        eprintln!("run-elf: dynamic executable, interpreter {interp}");
        let Some(interp_elf) = mounts.read_file(&interp) else {
            eprintln!("run-elf: interpreter {interp} not found in the root");
            std::process::exit(1);
        };
        load_dynamic_for_cpu(&mut mem, &elf, &interp_elf, &spec, &cpu)
    } else {
        load_static_for_cpu(&mut mem, &elf, &spec, &cpu)
    };
    let img = match loaded {
        Ok(i) => i,
        Err(e) => {
            eprintln!("run-elf: load failed: {e}");
            std::process::exit(1);
        }
    };
    eprintln!(
        "run-elf: entry={:#x} sp={:#x} brk={:#x}",
        img.entry, img.stack_pointer, img.program_break
    );

    let mid = page_down(img.program_break + (img.stack_bottom - img.program_break) / 2);

    eprintln!("run-elf: backend {}", backend.name());
    let vcpu = backend.new_vcpu(img.entry, img.stack_pointer).unwrap();

    let mut kernel = Kernel::new(Arch::Aarch64, mounts);
    kernel.set_cpu_features(cpu);
    kernel.set_guest_cpu(backend.name(), backend.guest_cpu());
    kernel.set_notice_sink(nixvm::kernel::notice::stderr_sink());
    // `/proc/self/exe`: the program as the guest sees it, when it's in the
    // guest's root (as the conformance programs are).
    if let Ok(root) = std::env::var("NIXVM_ROOT")
        && let Ok(rel) = std::path::Path::new(host).strip_prefix(&root)
    {
        kernel.set_exe(format!("/{}", rel.display()));
    }
    // NIXVM_CPUS=N runs guest compute on N host worker threads (SMP); default 1.
    if let Some(n) = std::env::var("NIXVM_CPUS")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        eprintln!("run-elf: ncpus={n}");
        kernel.set_ncpus(n);
    }
    kernel.set_cwd("/work");
    kernel.set_heap(img.program_break, mid);
    kernel.set_mmap_area(img.stack_bottom, mid);

    let result = kernel.run(vcpu, mem);
    eprintln!("\nrun-elf: result = {result:?}");
    let unsupported = kernel.unsupported();
    if unsupported.is_empty() {
        eprintln!("run-elf: no unsupported syscalls");
    } else {
        eprintln!("run-elf: unsupported syscalls (raw nr -> count):");
        for (nr, count) in unsupported {
            eprintln!("    {nr:>4} x{count}");
        }
    }
    match result {
        Ok(code) => std::process::exit(code & 0xff),
        Err(_) => std::process::exit(1),
    }
}

fn basename(p: &str) -> String {
    PathBuf::from(p)
        .file_name()
        .map_or_else(|| p.to_string(), |n| n.to_string_lossy().into_owned())
}

fn page_down(v: u64) -> u64 {
    v - v % PAGE_SIZE
}
