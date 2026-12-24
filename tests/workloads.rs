//! Sustained real workloads in official images, on KVM, over host egress,
//! each on one CPU and on four: an `npm install` and `npm ci` with `node`
//! running the result, a `pip install` that compiles C extensions, a .NET
//! `restore`/`build`/`run` with NuGet packages, and a Bun program with
//! workers, an install and a bundler run.
//!
//! They pull a few hundred megabytes of images (by digest, into the image
//! cache) and download packages from npm, PyPI and NuGet, so they are
//! skipped unless `NIXVM_WORKLOAD_TESTS=1`. With it set, whatever is missing
//! (KVM, the build's image features, the network) fails the test instead of
//! skipping it. To run them, a release build being what the times printed
//! are about:
//!
//! ```text
//! NIXVM_WORKLOAD_TESTS=1 cargo test --release --features oci,fetch,oci-net \
//!     --test workloads -- --nocapture
//! ```
//!
//! One VM runs at a time, whatever `--test-threads` says, so the times
//! printed (`workload <name> on <n> CPUs: <seconds>`) are each run's own.

/// Whether the workloads were asked for, saying so when not.
fn enabled() -> bool {
    let on = std::env::var_os("NIXVM_WORKLOAD_TESTS").is_some_and(|v| v == "1");
    if !on {
        eprintln!("NIXVM_WORKLOAD_TESTS not set; skipping the workload tests");
    }
    on
}

/// Asked for where they can't run: that's a failure, not a skip.
#[cfg(not(all(
    feature = "oci",
    feature = "fetch",
    target_os = "linux",
    target_arch = "x86_64"
)))]
#[test]
fn the_workloads_need_image_pulls_and_kvm() {
    assert!(
        !enabled(),
        "NIXVM_WORKLOAD_TESTS=1 needs a build with --features oci,fetch,oci-net \
         on an x86-64 Linux host with KVM"
    );
}

#[cfg(all(
    feature = "oci",
    feature = "fetch",
    target_os = "linux",
    target_arch = "x86_64"
))]
mod on_kvm {
    use std::sync::Mutex;
    use std::time::{Duration, Instant};

    use nixvm::Sandbox;
    use nixvm::sandbox::Capture;

    use super::enabled;

    /// The official images, by digest (linux/amd64): Docker Hub's through
    /// Google's mirror first, which doesn't rate-limit.
    const NODE: &[&str] = &[
        "mirror.gcr.io/library/node:22-alpine@sha256:b68355f52e69a1401b0dfa53f8655f4fe906cf92729e6a5a4b25966de109c975",
        "docker.io/library/node:22-alpine@sha256:b68355f52e69a1401b0dfa53f8655f4fe906cf92729e6a5a4b25966de109c975",
    ];
    const PYTHON: &[&str] = &[
        "mirror.gcr.io/library/python:3.13-bookworm@sha256:639364d4a5f8ea3f1385367ce81264561e3c007813f5a4f637a5ff6387341571",
        "docker.io/library/python:3.13-bookworm@sha256:639364d4a5f8ea3f1385367ce81264561e3c007813f5a4f637a5ff6387341571",
    ];
    const DOTNET: &[&str] = &[
        "mcr.microsoft.com/dotnet/sdk:9.0@sha256:a7fb5b71681767dd094e6ddddb37a17bceaf08db27e6033a9945ef071afc5a76",
    ];
    const BUN: &[&str] = &[
        "mirror.gcr.io/oven/bun:1-alpine@sha256:bea4cd5490fe87a19d533a163a6aa58f94c99c62362df050bed12b6503e1e4d1",
        "docker.io/oven/bun:1-alpine@sha256:bea4cd5490fe87a19d533a163a6aa58f94c99c62362df050bed12b6503e1e4d1",
    ];

    /// One VM at a time.
    static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

    /// Every script starts with this: the CPUs the guest sees, and `lap`,
    /// which prints how long the step before it took.
    const PRELUDE: &str = r#"
set -e
echo "CPUS=$(nproc)"
last=$(date +%s)
lap() { now=$(date +%s); echo "LAP $1 $((now - last))s"; last=$now; }
"#;

    /// The first of `names` that can be pulled.
    fn pull(names: &[&str]) -> String {
        let mut said = Vec::new();
        for name in names {
            match nixvm::oci::pull(name, nixvm::Arch::X86_64) {
                Ok(_) => return (*name).to_string(),
                Err(e) => said.push(format!("{name}: {e}")),
            }
        }
        panic!("can't pull the image:\n{}", said.join("\n"));
    }

    /// Run `script` in the image on `cpus` CPUs with the host's network,
    /// for at most `limit`, and return what it printed. It has to run on
    /// KVM, see `cpus` CPUs and exit with 0.
    fn workload(
        what: &str,
        image: &[&str],
        cpus: usize,
        env: &[&str],
        script: &str,
        limit: Duration,
    ) -> Option<String> {
        nixvm::env::Env::from_process().install();
        if !enabled() {
            return None;
        }
        let _one = ONE_AT_A_TIME
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let image = pull(image);
        let out = Capture::new();
        let mut b = Sandbox::builder()
            .image(image)
            .no_work_dir()
            .network(nixvm::Network::Host)
            .ncpus(cpus)
            .wall_time(limit)
            .stdout(out.writer())
            .stderr(out.writer())
            .command(["/bin/sh", "-c", &format!("{PRELUDE}{script}")]);
        for kv in env {
            b = b.env(*kv);
        }
        let started = Instant::now();
        let ran = b.build().execute();
        let took = started.elapsed();
        let text = out.text();
        let ran = ran.unwrap_or_else(|e| panic!("{what} on {cpus} CPUs: {e}\n{text}"));
        assert_eq!(
            ran.backend, "kvm",
            "{what}: these workloads are recorded on KVM, and this ran on {}",
            ran.backend
        );
        assert!(
            ran.limit.is_none(),
            "{what} on {cpus} CPUs hit a limit after {took:.1?}: {:?}\n{text}",
            ran.limit
        );
        assert_eq!(ran.exit_code, 0, "{what} on {cpus} CPUs:\n{text}");
        assert!(
            text.lines().any(|l| l == format!("CPUS={cpus}")),
            "{what}: the guest doesn't see {cpus} CPUs:\n{text}"
        );
        let laps: Vec<&str> = text
            .lines()
            .filter_map(|l| l.strip_prefix("LAP "))
            .collect();
        eprintln!(
            "workload {what} on {cpus} CPUs: {:.1}s ({})",
            took.as_secs_f64(),
            laps.join(", ")
        );
        Some(text)
    }

    /// How many of `text`'s lines are `line`.
    fn count(text: &str, line: &str) -> usize {
        text.lines().filter(|l| *l == line).count()
    }

    // ---- npm ----

    /// A project with a few dependencies (77 packages with theirs):
    /// `npm install` writes the lock file, `npm ci` installs from it again,
    /// and `node` runs the result each time, an express server answering
    /// one request.
    const NPM: &str = r#"
mkdir /app && cd /app
cat > package.json <<'EOF'
{
  "name": "workload",
  "version": "1.0.0",
  "private": true,
  "dependencies": {
    "lodash": "4.17.21",
    "chalk": "4.1.2",
    "semver": "7.6.3",
    "express": "4.21.2"
  }
}
EOF
cat > index.js <<'EOF'
const _ = require('lodash');
const semver = require('semver');
const chalk = require('chalk');
const express = require('express');
const app = express();
app.get('/', (req, res) => res.json({ sum: _.sum([1, 2, 3]), ok: semver.satisfies('1.2.3', '^1.0.0') }));
const server = app.listen(0, '127.0.0.1', () => {
  const { port } = server.address();
  require('http').get({ host: '127.0.0.1', port, path: '/' }, (res) => {
    let body = '';
    res.on('data', (chunk) => (body += chunk));
    res.on('end', () => {
      const got = JSON.parse(body);
      console.log('RESULT', res.statusCode, got.sum, got.ok, typeof chalk.green);
      server.close();
    });
  });
});
EOF
npm install --no-audit --no-fund
lap install
node index.js
test -f package-lock.json
rm -rf node_modules
npm ci --no-audit --no-fund
lap ci
node index.js
ls node_modules | wc -l | sed 's/^/MODULES=/'
lap node
"#;

    fn npm(cpus: usize) {
        let Some(text) = workload("npm", NODE, cpus, &[], NPM, Duration::from_mins(10)) else {
            return;
        };
        assert_eq!(count(&text, "RESULT 200 6 true function"), 2, "{text}");
        assert!(text.matches("\nadded ").count() >= 2, "{text}");
        let modules = text
            .lines()
            .find_map(|l| l.strip_prefix("MODULES="))
            .and_then(|n| n.trim().parse::<u32>().ok());
        assert!(modules.is_some_and(|n| n >= 60), "{text}");
    }

    #[test]
    fn npm_install_and_ci_on_one_cpu() {
        npm(1);
    }

    #[test]
    fn npm_install_and_ci_on_four_cpus() {
        npm(4);
    }

    // ---- pip ----

    /// Two packages with C extensions, built from their source
    /// distributions (`--no-binary :all:`, so their build tools are too):
    /// gcc compiles them, and Python imports what it made.
    const PIP: &str = r#"
gcc --version | head -1
pip install --no-cache-dir --disable-pip-version-check --root-user-action ignore \
    --no-binary :all: markupsafe==3.0.2 psutil==6.1.0
lap install
python - <<'EOF'
import markupsafe, markupsafe._speedups as speedups, psutil, psutil._psutil_linux as native
print("BUILT", speedups.__file__.endswith(".so"), native.__file__.endswith(".so"))
print("IMPORT-OK", markupsafe.escape("<a>"), psutil.cpu_count(), psutil.Process().pid > 0)
EOF
lap import
"#;

    fn pip(cpus: usize) {
        let Some(text) = workload("pip", PYTHON, cpus, &[], PIP, Duration::from_mins(15)) else {
            return;
        };
        assert!(text.contains("Building wheel for psutil"), "{text}");
        assert!(text.contains("Building wheel for markupsafe"), "{text}");
        assert_eq!(count(&text, "BUILT True True"), 1, "{text}");
        assert_eq!(
            count(&text, &format!("IMPORT-OK &lt;a&gt; {cpus} True")),
            1,
            "{text}"
        );
    }

    #[test]
    fn pip_install_with_native_builds_on_one_cpu() {
        pip(1);
    }

    #[test]
    fn pip_install_with_native_builds_on_four_cpus() {
        pip(4);
    }

    // ---- .NET ----

    /// A console project with five NuGet packages: restored over TLS from
    /// nuget.org, built by MSBuild and Roslyn, and run.
    const DOTNET_APP: &str = r#"
mkdir /app && cd /app
dotnet new console --no-restore > /dev/null
lap new
cat > app.csproj <<'EOF'
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net9.0</TargetFramework>
    <Nullable>enable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
  </PropertyGroup>
  <ItemGroup>
    <PackageReference Include="Newtonsoft.Json" Version="13.0.3" />
    <PackageReference Include="Humanizer.Core" Version="2.14.1" />
    <PackageReference Include="Serilog.Sinks.Console" Version="6.0.0" />
    <PackageReference Include="Microsoft.Extensions.Hosting" Version="9.0.0" />
    <PackageReference Include="Polly" Version="8.5.0" />
  </ItemGroup>
</Project>
EOF
cat > Program.cs <<'EOF'
using Newtonsoft.Json;
using Humanizer;
var o = new { answer = 42, words = 3.ToWords() };
Console.WriteLine("RESULT " + JsonConvert.SerializeObject(o) + " cpus=" + Environment.ProcessorCount);
EOF
dotnet restore
lap restore
dotnet build --no-restore
lap build
dotnet run --no-build
lap run
"#;

    fn dotnet(cpus: usize) {
        let env = ["DOTNET_CLI_TELEMETRY_OPTOUT=1", "DOTNET_NOLOGO=1"];
        let limit = Duration::from_mins(15);
        let Some(text) = workload("dotnet", DOTNET, cpus, &env, DOTNET_APP, limit) else {
            return;
        };
        assert!(text.contains("Restored /app/app.csproj"), "{text}");
        assert!(text.contains("Build succeeded"), "{text}");
        let result = format!(r#"RESULT {{"answer":42,"words":"three"}} cpus={cpus}"#);
        assert_eq!(count(&text, &result), 1, "{text}");
    }

    #[test]
    fn dotnet_restore_build_and_run_on_one_cpu() {
        dotnet(1);
    }

    #[test]
    fn dotnet_restore_build_and_run_on_four_cpus() {
        dotnet(4);
    }

    // ---- Bun ----

    /// `bun install` of five packages, then a program run from source and
    /// again bundled (`bun build --minify`): eight workers at a time, three
    /// times over, each churning through allocations, JSON, regular
    /// expressions and schema checks, counting in shared memory, writing
    /// and hashing files, asking the main thread's HTTP server, and
    /// starting subprocesses. What it prints is the same whatever the
    /// timing: a sum over every worker's work and the shared count.
    const BUN_APP: &str = r#"
mkdir -p /app/src && cd /app
cat > package.json <<'EOF'
{ "name": "workload", "private": true, "dependencies": { "lodash": "4.17.21", "zod": "3.23.8", "date-fns": "3.6.0", "preact": "10.24.3", "hono": "4.6.10" } }
EOF
bun install
lap install
cat > src/worker.ts <<'EOF'
import _ from "lodash";
import { z } from "zod";
declare var self: Worker;
const schema = z.object({ k: z.string(), v: z.array(z.number()) });
self.onmessage = async (e: MessageEvent) => {
  const { id, n, port, sab } = e.data;
  const shared = new Int32Array(sab);
  let h = 0;
  for (let i = 0; i < n; i++) {
    const o = { k: "key" + i, v: _.range(i % 50) };
    const s = JSON.stringify([o, o, o]);
    const back = JSON.parse(s)[1];
    schema.parse(back);
    h = (h * 31 + s.replace(/\d+/g, (d) => String(d.length)).length + back.v.length) >>> 0;
    Atomics.add(shared, 0, 1);
    if (i % 200 === 0) {
      const path = `/tmp/w${id}-${i}.txt`;
      await Bun.write(path, s.repeat(20));
      const text = await Bun.file(path).text();
      const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text)));
      h = (h + digest[0] + digest[31]) >>> 0;
      const res = await fetch(`http://127.0.0.1:${port}/echo?x=${i}`);
      h = (h + (await res.text()).length) >>> 0;
      if (i % 1000 === 0) {
        const p = Bun.spawn(["echo", String(i)], { stdout: "pipe" });
        h = (h + (await new Response(p.stdout).text()).length) >>> 0;
        await p.exited;
      }
    }
  }
  postMessage({ id, h });
};
EOF
cat > src/main.ts <<'EOF'
import _ from "lodash";
import { Hono } from "hono";
const app = new Hono();
app.get("/echo", (c) => c.text("x=" + c.req.query("x")));
const server = Bun.serve({ port: 0, hostname: "127.0.0.1", fetch: app.fetch });
const sab = new SharedArrayBuffer(16);
const shared = new Int32Array(sab);
const ext = import.meta.url.endsWith(".ts") ? "ts" : "js";
let sum = 0;
for (let round = 0; round < 3; round++) {
  const results = await Promise.all(
    _.range(8).map(
      (id) =>
        new Promise<number>((resolve, reject) => {
          const w = new Worker(new URL(`./worker.${ext}`, import.meta.url).href);
          w.onmessage = (e) => { w.terminate(); resolve(e.data.h); };
          w.onerror = (e) => reject(new Error(e.message));
          w.postMessage({ id, n: 4000, port: server.port, sab });
        }),
    ),
  );
  sum = (sum + _.sum(results)) >>> 0;
}
server.stop(true);
console.log("RESULT", sum, Atomics.load(shared, 0), navigator.hardwareConcurrency);
EOF
bun run src/main.ts
lap workers
bun build src/main.ts src/worker.ts --outdir dist --target bun --minify
lap bundle
bun dist/main.js
lap bundled
"#;

    fn bun(cpus: usize) {
        let Some(text) = workload("bun", BUN, cpus, &[], BUN_APP, Duration::from_mins(15)) else {
            return;
        };
        assert!(text.contains("5 packages installed"), "{text}");
        assert_eq!(
            count(&text, &format!("RESULT 4189844296 96000 {cpus}")),
            2,
            "{text}"
        );
    }

    #[test]
    fn bun_workers_install_and_bundle_on_one_cpu() {
        bun(1);
    }

    #[test]
    fn bun_workers_install_and_bundle_on_four_cpus() {
        bun(4);
    }
}
