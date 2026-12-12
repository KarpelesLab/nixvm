#!/usr/bin/env python3
"""Lay out a small armv7 (or aarch64) musl sysroot from Alpine's official
packages, for building the guest conformance programs as 32-bit ARM ones
with clang (tests/guest_conformance.rs) — and, with `--arch aarch64`, the
aarch64 guests on a host with no aarch64 Linux cross gcc (a Mac:
scripts/hvf-itest.sh).

    scripts/alpine-arm-sysroot.py [--arch armv7|aarch64] <output-dir>

Fetches Alpine v3.22's APKINDEX for the architecture, checks its RSA signature against the
Alpine key pinned below (`openssl` does the RSA), then fetches each package,
checks its control segment against the index's SHA-1 (`C:`) and its data
segment against the SHA-256 the control segment names (`datahash`), and
extracts it. Nothing is installed or run from the packages: they are headers,
crt objects and static libraries for the cross linker. Prints the directory
when done; a directory with a `.complete` mark is reused as it is. Only the
Python standard library and the `openssl` command are needed.
"""

import base64
import hashlib
import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zlib

MIRRORS = {
    "armv7": "https://dl-cdn.alpinelinux.org/alpine/v3.22/main/armv7",
    "aarch64": "https://dl-cdn.alpinelinux.org/alpine/v3.22/main/aarch64",
}
MIRROR = MIRRORS["armv7"]
PACKAGES = ["musl-dev", "linux-headers", "compiler-rt"]
# What of compiler-rt is kept: the builtins (__aeabi_* and friends, the
# 128-bit float helpers), which the static programs link with instead of
# libgcc.
BUILTINS_BY_ARCH = {
    "armv7": "libclang_rt.builtins-armhf.a",
    "aarch64": "libclang_rt.builtins-aarch64.a",
}
BUILTINS = BUILTINS_BY_ARCH["armv7"]

# Alpine's keys that sign the armv7 and aarch64 indexes (alpinelinux.org/keys/,
# also in every Alpine image's /etc/apk/keys).
KEYS = {
    "alpine-devel@lists.alpinelinux.org-616adfeb.rsa.pub": """\
-----BEGIN PUBLIC KEY-----
MIICIjANBgkqhkiG9w0BAQEFAAOCAg8AMIICCgKCAgEAq0BFD1D4lIxQcsqEpQzU
pNCYM3aP1V/fxxVdT4DWvSI53JHTwHQamKdMWtEXetWVbP5zSROniYKFXd/xrD9X
0jiGHey3lEtylXRIPxe5s+wXoCmNLcJVnvTcDtwx/ne2NLHxp76lyc25At+6RgE6
ADjLVuoD7M4IFDkAsd8UQ8zM0Dww9SylIk/wgV3ZkifecvgUQRagrNUdUjR56EBZ
raQrev4hhzOgwelT0kXCu3snbUuNY/lU53CoTzfBJ5UfEJ5pMw1ij6X0r5S9IVsy
KLWH1hiO0NzU2c8ViUYCly4Fe9xMTFc6u2dy/dxf6FwERfGzETQxqZvSfrRX+GLj
/QZAXiPg5178hT/m0Y3z5IGenIC/80Z9NCi+byF1WuJlzKjDcF/TU72zk0+PNM/H
Kuppf3JT4DyjiVzNC5YoWJT2QRMS9KLP5iKCSThwVceEEg5HfhQBRT9M6KIcFLSs
mFjx9kNEEmc1E8hl5IR3+3Ry8G5/bTIIruz14jgeY9u5jhL8Vyyvo41jgt9sLHR1
/J1TxKfkgksYev7PoX6/ZzJ1ksWKZY5NFoDXTNYUgzFUTOoEaOg3BAQKadb3Qbbq
XIrxmPBdgrn9QI7NCgfnAY3Tb4EEjs3ON/BNyEhUENcXOH6I1NbcuBQ7g9P73kE4
VORdoc8MdJ5eoKBpO8Ww8HECAwEAAQ==
-----END PUBLIC KEY-----
""",
    "alpine-devel@lists.alpinelinux.org-616ae350.rsa.pub": """\
-----BEGIN PUBLIC KEY-----
MIICIjANBgkqhkiG9w0BAQEFAAOCAg8AMIICCgKCAgEAyduVzi1mWm+lYo2Tqt/0
XkCIWrDNP1QBMVPrE0/ZlU2bCGSoo2Z9FHQKz/mTyMRlhNqTfhJ5qU3U9XlyGOPJ
piM+b91g26pnpXJ2Q2kOypSgOMOPA4cQ42PkHBEqhuzssfj9t7x47ppS94bboh46
xLSDRff/NAbtwTpvhStV3URYkxFG++cKGGa5MPXBrxIp+iZf9GnuxVdST5PGiVGP
ODL/b69sPJQNbJHVquqUTOh5Ry8uuD2WZuXfKf7/C0jC/ie9m2+0CttNu9tMciGM
EyKG1/Xhk5iIWO43m4SrrT2WkFlcZ1z2JSf9Pjm4C2+HovYpihwwdM/OdP8Xmsnr
DzVB4YvQiW+IHBjStHVuyiZWc+JsgEPJzisNY0Wyc/kNyNtqVKpX6dRhMLanLmy+
f53cCSI05KPQAcGj6tdL+D60uKDkt+FsDa0BTAobZ31OsFVid0vCXtsbplNhW1IF
HwsGXBTVcfXg44RLyL8Lk/2dQxDHNHzAUslJXzPxaHBLmt++2COa2EI1iWlvtznk
Ok9WP8SOAIj+xdqoiHcC4j72BOVVgiITIJNHrbppZCq6qPR+fgXmXa+sDcGh30m6
9Wpbr28kLMSHiENCWTdsFij+NQTd5S47H7XTROHnalYDuF1RpS+DpQidT5tUimaT
JZDr++FjKrnnijbyNF8b98UCAwEAAQ==
-----END PUBLIC KEY-----
""",
}


def fail(msg):
    sys.exit(f"alpine-arm-sysroot: {msg}")


def fetch(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except OSError as e:
            if attempt == 3:
                fail(f"{url}: {e}")


def members(data):
    """Split an apk (concatenated gzip streams) into its streams' bytes."""
    out = []
    while data:
        d = zlib.decompressobj(31)
        d.decompress(data)
        if not d.eof:
            fail("truncated gzip stream")
        end = len(data) - len(d.unused_data)
        out.append(data[:end])
        data = d.unused_data
    return out


def untar(stream):
    return tarfile.open(fileobj=io.BytesIO(zlib.decompress(stream, 31)))


def verify_signature(sig_stream, signed, tmp):
    """`sig_stream` holds `.SIGN.RSA.<key>`: PKCS#1 v1.5 over SHA-1 of the
    streams after it."""
    tar = untar(sig_stream)
    entry = next((m for m in tar.getmembers() if m.name.startswith(".SIGN.RSA.")), None)
    if entry is None:
        fail("index has no RSA signature")
    key = KEYS.get(entry.name[len(".SIGN.RSA."):])
    if key is None:
        fail(f"index signed by an unknown key: {entry.name}")
    paths = {n: os.path.join(tmp, n) for n in ("key", "sig", "data")}
    for name, content in (
        ("key", key.encode()),
        ("sig", tar.extractfile(entry).read()),
        ("data", signed),
    ):
        with open(paths[name], "wb") as f:
            f.write(content)
    ok = subprocess.run(
        ["openssl", "dgst", "-sha1", "-verify", paths["key"], "-signature", paths["sig"], paths["data"]],
        capture_output=True,
    )
    if ok.returncode != 0:
        fail(f"bad index signature: {ok.stdout.decode()}{ok.stderr.decode()}")


def index(tmp):
    """`{package: (version, control SHA-1)}` from the signed index."""
    streams = members(fetch(f"{MIRROR}/APKINDEX.tar.gz"))
    if len(streams) < 2:
        fail("unsigned index")
    verify_signature(streams[0], b"".join(streams[1:]), tmp)
    text = untar(b"".join(streams[1:])).extractfile("APKINDEX").read().decode()
    out = {}
    for record in text.split("\n\n"):
        fields = dict(line.split(":", 1) for line in record.splitlines() if ":" in line)
        if "P" in fields and "V" in fields and fields.get("C", "").startswith("Q1"):
            out[fields["P"]] = (fields["V"], base64.b64decode(fields["C"][2:]))
    return out


def install(name, version, control_sha1, root):
    streams = members(fetch(f"{MIRROR}/{name}-{version}.apk"))
    # signature, control, data
    if len(streams) != 3:
        fail(f"{name}: {len(streams)} streams in the package, not 3")
    _, control, data = streams
    if hashlib.sha1(control).digest() != control_sha1:
        fail(f"{name}: control segment doesn't match the index")
    info = untar(control).extractfile(".PKGINFO").read().decode()
    datahash = next(
        (l.split("=", 1)[1].strip() for l in info.splitlines() if l.startswith("datahash")),
        None,
    )
    if datahash is None or hashlib.sha256(data).hexdigest() != datahash:
        fail(f"{name}: data segment doesn't match its datahash")
    tar = untar(data)
    keep = []
    for m in tar.getmembers():
        if not (m.isfile() or m.isdir() or m.issym()):
            continue
        if name == "compiler-rt" and not (m.isfile() and m.name.endswith(BUILTINS)):
            continue
        if m.name.startswith(".") or m.name.endswith(".so"):
            continue
        if name == "compiler-rt":
            # Flat, where the harness looks for it.
            m.name = f"usr/lib/{BUILTINS}"
        keep.append(m)
    tar.extractall(root, members=keep, filter="data")


def main():
    global MIRROR, BUILTINS
    args = sys.argv[1:]
    if len(args) == 3 and args[0] == "--arch" and args[1] in MIRRORS:
        MIRROR, BUILTINS = MIRRORS[args[1]], BUILTINS_BY_ARCH[args[1]]
        args = args[2:]
    if len(args) != 1:
        sys.exit(__doc__)
    out = args[0]
    if os.path.exists(os.path.join(out, ".complete")):
        print(out)
        return
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    with tempfile.TemporaryDirectory() as tmp:
        idx = index(tmp)
        for name in PACKAGES:
            if name not in idx:
                fail(f"{name} not in the index")
            version, sha1 = idx[name]
            install(name, version, sha1, out)
    open(os.path.join(out, ".complete"), "w").close()
    print(out)


if __name__ == "__main__":
    main()
