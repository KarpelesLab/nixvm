// Save a shell session of the browser's terminal and carry it on from the
// bytes, in node: the wasm module the page loads, with no browser around it.
//
//   wasm-pack build --target nodejs --out-dir <pkg> --no-default-features --features wasm
//   node scripts/snapshot-check.mjs --pkg <pkg> --shell <snap_vmsh, a static ELF>
//   node scripts/snapshot-check.mjs --pkg <pkg> --rootfs <Alpine minirootfs .tar.gz> --busybox
//   node scripts/snapshot-check.mjs --pkg <pkg> --dir <dir shared with the native test>
//
// The session is the one tests/snapshot/vm.rs types at a native `Vm`: a note
// in /tmp, a file over the root, a background job counting ten times a
// second, the shell asleep in a foreground `sleep`, and two lines typed that
// nothing has read. `Terminal.save_snapshot()` is taken there; the machine it
// was taken of goes on; `Terminal.restore()` carries the bytes on (what was
// typed ahead is read first, the files are there, the job still counts), and
// that machine is saved and restored once more. Then what must be refused
// is: another root, a snapshot cut short, a machine with a display. With
// `--shell`, the guest's network too: restored, its link is down.
//
// `--shell` takes tests/guest/snap_vmsh.c built static for x86-64 or aarch64
// (`gcc -static -O1 -o snap_vmsh tests/guest/snap_vmsh.c`) and makes the root
// of it; `--rootfs ... --busybox` types the session at busybox `sh`.
//
// `--dir` crosses to and from a native nixvm (`NIXVM_VM_SNAPSHOT_DIR=<dir>
// cargo test --features fstool --test snapshot a_vm_session_crosses`, run
// before and after this): the root is `<dir>/root.tar`, `<dir>/native.nxs`
// (a native `Vm::snapshot`) is carried on here, and the snapshot taken here
// is left in `<dir>/wasm.nxs` for the native side to carry on.
//
// Exits 0 saying what it checked, non-zero at the first thing that differs.

import assert from "node:assert/strict";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import Module, { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { gunzipSync, gzipSync } from "node:zlib";

const here = dirname(fileURLToPath(import.meta.url));
const { values: opt } = parseArgs({
  options: {
    pkg: { type: "string" },
    shell: { type: "string" },
    rootfs: { type: "string" },
    busybox: { type: "boolean", default: false },
    dir: { type: "string" },
  },
});
if (!opt.pkg || !(opt.shell || opt.rootfs || opt.dir)) {
  console.error("usage: snapshot-check.mjs --pkg <dir> (--shell <elf> | --rootfs <root.tar.gz> [--busybox] | --dir <dir>)");
  process.exit(2);
}

// The module's two host imports, which the page resolves with an import map:
// the page's own files.
const shims = {
  purecrypto: await import(join(here, "../public/purecrypto.js")),
  pktkit: await import(join(here, "../public/pktkit.js")),
};
const load = Module._load;
Module._load = function (request, ...rest) {
  return shims[request] ?? load.call(this, request, ...rest);
};
const { Terminal } = createRequire(import.meta.url)(resolve(opt.pkg, "nixvm.js"));

const enc = new TextEncoder();
const dec = new TextDecoder();
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// A ustar archive of `entries` ([path, bytes]; a path ending in `/` is a
// directory), as tests/snapshot/vm.rs makes it.
function tarOf(entries) {
  const blocks = [];
  for (const [path, data] of entries) {
    const h = Buffer.alloc(512);
    h.write(path, 0);
    h.write("0000755\0", 100);
    h.write("0000000\0", 108);
    h.write("0000000\0", 116);
    h.write(data.length.toString(8).padStart(11, "0") + "\0", 124);
    h.write("00000000000\0", 136);
    h.fill(" ", 148, 156);
    h.write(path.endsWith("/") ? "5" : "0", 156);
    h.write("ustar\x0000", 257, "latin1");
    const sum = h.reduce((a, b) => a + b, 0);
    h.write(sum.toString(8).padStart(6, "0") + "\0 ", 148);
    blocks.push(h, data, Buffer.alloc((512 - (data.length % 512)) % 512));
  }
  blocks.push(Buffer.alloc(1024));
  return Buffer.concat(blocks);
}

// The contents of `name` in an uncompressed tar.
function tarFile(tar, name) {
  for (let at = 0; at + 512 <= tar.length && tar[at] !== 0; ) {
    const field = (o, n) => tar.subarray(at + o, at + o + n).toString("latin1").replace(/\0.*$/s, "");
    const size = parseInt(field(124, 12).trim() || "0", 8);
    const path = (field(345, 155) ? field(345, 155) + "/" : "") + field(0, 100);
    if (path.replace(/^\.\//, "") === name) return tar.subarray(at + 512, at + 512 + size);
    at += 512 + Math.ceil(size / 512) * 512;
  }
  throw new Error(`no ${name} in the root`);
}

const ISSUE = "the root's own\n";
const VMSH = {
  argv: ["/bin/vmsh"],
  prompt: "$ ",
  job: "job /tmp/ticks",
  jobs: ["jobs", "jobs: 1\n"],
  issue: ["/etc/issue", ISSUE],
};
const shellRoot = (elf) =>
  tarOf([
    ["bin/", Buffer.alloc(0)],
    ["bin/vmsh", elf],
    ["etc/", Buffer.alloc(0)],
    ["etc/issue", Buffer.from(ISSUE)],
    ["tmp/", Buffer.alloc(0)],
    ["dev/", Buffer.alloc(0)],
    ["proc/", Buffer.alloc(0)],
    ["sys/", Buffer.alloc(0)],
    ["run/", Buffer.alloc(0)],
  ]);

let shell = VMSH;
let rootfs;
if (opt.dir) {
  rootfs = gzipSync(readFileSync(join(opt.dir, "root.tar")));
} else if (opt.shell) {
  rootfs = gzipSync(shellRoot(readFileSync(opt.shell)));
} else {
  rootfs = readFileSync(opt.rootfs);
  if (opt.busybox) {
    const release = tarFile(gunzipSync(rootfs), "etc/alpine-release").toString();
    shell = {
      argv: ["/bin/busybox", "sh"],
      prompt: "",
      job: "(n=0; while :; do n=$((n+1)); echo $n > /tmp/ticks.new; mv /tmp/ticks.new /tmp/ticks; sleep 0.1; done) &",
      jobs: ["jobs | grep -c Running", "1\n"],
      issue: ["/etc/alpine-release", release],
    };
  }
}

// A terminal being typed at, with what it has printed.
class Session {
  constructor(term, what) {
    this.term = term;
    this.what = what;
    this.out = "";
  }

  pump() {
    this.out += dec.decode(this.term.pump());
  }

  // Pump until `done` says so of what it has printed.
  async until(done) {
    const start = Date.now();
    for (;;) {
      this.pump();
      if (done(this.out)) return;
      if (!this.term.is_running() || Date.now() - start > 180_000) {
        throw new Error(`${this.what}: got nowhere (exit ${this.term.exit_code()}) after ${JSON.stringify(this.out)}`);
      }
      if (!this.term.is_busy()) await sleep(2);
    }
  }

  // Type `line` and pump until it has printed `want` and its prompt again.
  async run(line, want) {
    this.out = "";
    this.term.write_stdin(enc.encode(line + "\n"));
    const all = want + shell.prompt;
    await this.until((out) => out.length >= all.length);
    assert.equal(this.out, all, `${this.what}: after ${JSON.stringify(line)}`);
  }

  // The number its background job has counted to.
  async ticks() {
    this.out = "";
    this.term.write_stdin(enc.encode("cat /tmp/ticks\n"));
    await this.until((out) => out.endsWith("\n" + shell.prompt));
    const n = Number(this.out.slice(0, this.out.length - shell.prompt.length).trim());
    assert.ok(Number.isInteger(n), `${this.what}: ticks: ${JSON.stringify(this.out)}`);
    return n;
  }

  async exit(code) {
    this.term.write_stdin(enc.encode(`exit ${code}\n`));
    const start = Date.now();
    while (this.term.is_running()) {
      this.pump();
      assert.ok(Date.now() - start < 180_000, `${this.what}: it doesn't exit`);
      if (!this.term.is_busy()) await sleep(2);
    }
    assert.equal(this.term.exit_code(), code, this.what);
    this.term.free();
  }
}

// Bring a booted session to where it is saved: what its job had counted to.
async function sessionToSave(s) {
  await s.until((out) => out === shell.prompt);
  await s.run("echo kept > /tmp/note", "");
  await s.run("echo over the root > /etc/new", "");
  await s.run(shell.job, "");
  let ticks;
  while ((ticks = await s.ticks()) < 2);
  await asleepWithInputTyped(s);
  return ticks;
}

// Asleep in the foreground, with two lines typed that nothing has read.
async function asleepWithInputTyped(s) {
  s.out = "";
  s.term.write_stdin(enc.encode("sleep 0.5\n"));
  // Until it sleeps: every task waits, and not for input.
  do s.pump();
  while (s.term.is_busy());
  assert.equal(s.out, "", s.what);
  assert.ok(!s.term.awaiting_input(), `${s.what}: asleep, not reading`);
  s.term.write_stdin(enc.encode("echo typed ahead\ncat /tmp/note\n"));
}

// What a session does after `sessionToSave`, saved in between or not: it
// wakes, reads what was typed ahead, has its files, and its job counts on
// from no earlier than `ticks`. Returns what the job has counted to.
async function sessionCarriesOn(s, ticks) {
  const p = shell.prompt;
  const want = `${p}typed ahead\n${p}kept\n${p}`;
  await s.until((out) => out.length >= want.length);
  assert.equal(s.out, want, `${s.what}: what was typed ahead`);
  await s.run("cat /etc/new", "over the root\n");
  await s.run(`cat ${shell.issue[0]}`, shell.issue[1]);
  await s.run(...shell.jobs);
  const first = await s.ticks();
  assert.ok(first >= ticks, `${s.what}: its job went back, ${first} < ${ticks}`);
  let now;
  while ((now = await s.ticks()) < first + 2);
  await s.run("echo typed after", "typed after\n");
  return now;
}

// `f` throws, saying what `re` matches.
const refused = (what, f, re) => {
  let said;
  try {
    f();
  } catch (e) {
    said = String(e.message ?? e);
  }
  assert.ok(said !== undefined, `${what}: not refused`);
  assert.match(said, re, what);
  console.log(`refused, ${what}: ${said}`);
};

const t0 = Date.now();
const first = new Session(new Terminal(rootfs, shell.argv), "booted");
const ticks = await sessionToSave(first);
const snap = first.term.save_snapshot();
console.log(`saved ${snap.length} bytes ${Date.now() - t0} ms after boot`);
if (opt.dir) writeFileSync(join(opt.dir, "wasm.nxs"), snap);

// The machine it was taken of goes on.
await sessionCarriesOn(first, ticks);
await first.exit(3);

// Carried on from the bytes; saved again where it stands; carried on again.
const second = new Session(Terminal.restore(snap, rootfs), "restored");
const later = await sessionCarriesOn(second, ticks);
await asleepWithInputTyped(second);
const again = second.term.save_snapshot();
await sessionCarriesOn(second, later);
await second.exit(4);
const third = new Session(Terminal.restore(again, rootfs), "restored twice");
const last = await sessionCarriesOn(third, later);
console.log(`a session saved, restored, saved and restored again (${again.length} bytes; its job at ${ticks}, ${later}, ${last})`);

// A native machine's snapshot, carried on here.
if (opt.dir && existsSync(join(opt.dir, "native.nxs"))) {
  const native = readFileSync(join(opt.dir, "native.nxs"));
  const s = new Session(Terminal.restore(native, rootfs), "a native snapshot, restored");
  await sessionCarriesOn(s, 2);
  await s.exit(6);
  console.log(`a native snapshot (${native.length} bytes) carried on`);
}

// Its network: no link until the page brings one up.
if (shell === VMSH) {
  await third.run("connect 203.0.113.7 443", "connect: errno 101\n");
  console.log("restored, the link is down: connect fails with ENETUNREACH");
}

// What is refused.
const other = gzipSync(tarOf([["bin/", Buffer.alloc(0)], ["bin/vmsh", Buffer.from("not it")]]));
refused("another root", () => Terminal.restore(snap, other), /isn't what the restore was given/);
refused("cut short", () => Terminal.restore(snap.subarray(0, snap.length >> 1), rootfs), /^bad snapshot: /);
refused("not a snapshot", () => Terminal.restore(enc.encode("not a snapshot"), rootfs), /^bad snapshot: /);
third.term.enable_display(64, 64);
refused("with a display", () => third.term.save_snapshot(), /a display is attached/);
await third.exit(5);

console.log("ok");
