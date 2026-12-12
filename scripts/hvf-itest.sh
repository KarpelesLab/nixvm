#!/usr/bin/env bash
# Run integration tests on Hypervisor.framework (macOS/arm64).
#
# scripts/hvf-test.sh covers the lib's own HVF tests; this builds the chosen
# integration test binaries, ad-hoc signs each with tests/hvf.entitlements
# (HVF needs `com.apple.security.hypervisor`, which `cargo test` can't give a
# binary) and runs them with NIXVM_HVF=1, which adds HVF to the backends the
# snapshot and resize tests enumerate.
#
# The aarch64 guest programs are C, and a Mac has no aarch64 Linux cross gcc:
# they are built by Apple's clang over an Alpine aarch64 musl sysroot
# (scripts/alpine-arm-sysroot.py --arch aarch64, fetched once into
# target/hvf-itest/) linked by the rust toolchain's lld, through a small
# wrapper this script writes and names in NIXVM_AARCH64_CC. The same lld lets
# the armv7 guests build too (clang over Alpine's armv7 sysroot).
#
# Usage: scripts/hvf-itest.sh [--features F] [test ...] [-- <test filter/args>]
#   test     integration test names (default: snapshot resize guest_conformance)
#   F        cargo features (default: rsemu, for the rsemu cases)
# Examples:
#   scripts/hvf-itest.sh                                   # all three
#   scripts/hvf-itest.sh snapshot -- arm::quiescing        # one test
#   scripts/hvf-itest.sh --features rsemu,cli snapshot
#   scripts/hvf-itest.sh --features fstool,targz alpine_boot  # fetches Alpine
#
# Each binary's output goes to target/hvf-itest/<test>.log as well; a line
# saying "skipping" there means a case did not run. Exits non-zero if any
# binary fails.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "$(uname -sm)" != "Darwin arm64" ]]; then
  echo "HVF tests only run on macOS/arm64 (this is $(uname -sm))." >&2
  exit 1
fi

features=rsemu
tests=()
filter=()
seen_sep=0
while [[ $# -gt 0 ]]; do
  a=$1
  shift
  if [[ $seen_sep == 1 ]]; then filter+=("$a"); continue; fi
  case "$a" in
    --) seen_sep=1 ;;
    --features) features=$1; shift ;;
    --features=*) features=${a#--features=} ;;
    *) tests+=("$a") ;;
  esac
done
if [[ ${#tests[@]} == 0 ]]; then tests=(snapshot resize guest_conformance); fi

out=target/hvf-itest
mkdir -p "$out"

# The guests' toolchain.
sysroot="$PWD/$out/alpine-aarch64-sysroot"
python3 -I scripts/alpine-arm-sysroot.py --arch aarch64 "$sysroot" >/dev/null
gcc_ld="$(rustc --print sysroot)/lib/rustlib/aarch64-apple-darwin/bin/gcc-ld"
if [[ ! -x "$gcc_ld/ld.lld" ]]; then
  echo "no ld.lld in the rust toolchain ($gcc_ld)" >&2
  exit 1
fi
cc="$PWD/$out/aarch64-linux-musl-cc"
lib="$sysroot/usr/lib"
cat >"$cc" <<EOF
#!/bin/sh
# Written by scripts/hvf-itest.sh: a static aarch64 Linux (musl) C compiler.
for a in "\$@"; do
  if [ "\$a" = --version ]; then exec clang --version; fi
done
PATH="$gcc_ld:\$PATH" exec clang --target=aarch64-alpine-linux-musl -fuse-ld=lld \\
  -nostdlib --sysroot="$sysroot" "$lib/crt1.o" "$lib/crti.o" "\$@" \\
  -lc "$lib/libclang_rt.builtins-aarch64.a" "$lib/crtn.o"
EOF
chmod +x "$cc"
export NIXVM_AARCH64_CC="$cc"
# For the armv7 guests: clang links them with `-fuse-ld=lld`.
export PATH="$gcc_ld:$PATH"

# alpine_boot boots Alpine's aarch64 minirootfs: the one CI pins, by digest
# (.github/workflows/ci.yml), unless NIXVM_ALPINE_TAR names another.
if [[ " ${tests[*]} " == *" alpine_boot "* && -z "${NIXVM_ALPINE_TAR:-}" ]]; then
  alpine_version=3.20.10
  alpine_sha256=61ac877fdbcee6914731bc22a4ed5668ea3470f201f97a7078931c48b71bbeec
  targz="$out/alpine-minirootfs-$alpine_version-aarch64.tar.gz"
  if [[ ! -f "$targz" ]]; then
    curl -fsSL --retry 5 -o "$targz.part" \
      "https://dl-cdn.alpinelinux.org/alpine/v${alpine_version%.*}/releases/aarch64/alpine-minirootfs-$alpine_version-aarch64.tar.gz"
    mv "$targz.part" "$targz"
  fi
  echo "$alpine_sha256  $targz" | LC_ALL=C shasum -a 256 -c - >/dev/null
  gzip -dc "$targz" >"$out/alpine-aarch64.tar"
  export NIXVM_ALPINE_TAR="$PWD/$out/alpine-aarch64.tar"
  export NIXVM_ALPINE_TARGZ="$PWD/$targz"
fi

failed=()
for t in "${tests[@]}"; do
  echo "==> building --test $t (features: $features)"
  cargo test --test "$t" --features "$features" --no-run --message-format=json \
    >"$out/$t.build.json"
  bin=$(python3 -c "import sys,json
for line in sys.stdin:
    try: o=json.loads(line)
    except Exception: continue
    if o.get('profile',{}).get('test') and o.get('target',{}).get('name')=='$t' and o.get('executable'):
        print(o['executable'])" <"$out/$t.build.json" | head -1)
  if [[ -z "${bin:-}" || ! -x "$bin" ]]; then
    echo "could not locate the $t test binary" >&2
    exit 1
  fi
  echo "==> codesigning $bin"
  codesign --sign - --force --entitlements tests/hvf.entitlements "$bin"
  # The binaries some tests start (guest_conformance's run-elf, `nixvm
  # restore`), which cargo built alongside.
  for runner in $(python3 -c "import sys,json
for line in open(sys.argv[1]):
    try: o=json.loads(line)
    except Exception: continue
    if 'bin' in o.get('target',{}).get('kind',[]) and o.get('executable'):
        print(o['executable'])" "$out/$t.build.json"); do
    codesign --sign - --force --entitlements tests/hvf.entitlements "$runner"
  done
  echo "==> running $t (NIXVM_HVF=1)"
  if NIXVM_HVF=1 "$bin" --nocapture ${filter[@]+"${filter[@]}"} 2>&1 | tee "$out/$t.log"; then
    :
  else
    failed+=("$t")
  fi
  if grep -i "skipping" "$out/$t.log" | sort | uniq -c; then
    echo "(the lines above are cases of $t that did not run)"
  fi
done

if [[ ${#failed[@]} != 0 ]]; then
  echo "FAILED: ${failed[*]}" >&2
  exit 1
fi
echo "all passed: ${tests[*]}"
