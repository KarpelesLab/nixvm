# nixvm browser demo

A Vue 3 + Vite app that boots a real Alpine Linux minirootfs into the nixvm
wasm sandbox and drives an interactive `busybox sh` session in an
[xterm.js](https://xtermjs.org/) terminal, entirely client-side. This is what
`.github/workflows/pages.yml` builds and deploys to GitHub Pages.

## How it's wired together

This directory is a self-contained Vite project (`package.json`,
`vite.config.js`, `index.html`, `src/`). It does **not** contain the two
biggest pieces the app needs at runtime — neither is a JS/npm artifact:

- **`pkg/`** — the wasm-bindgen output of `wasm-pack build --target web
  --no-default-features --features wasm,gpu`, run against `../src/wasm.rs`
  at the repo root. This is `nixvm.js` + `nixvm_bg.wasm`, plus
  `snippets/` (the GPU backend's JS, `src/gpu/webgl.js`, which `nixvm.js`
  imports).
- **`rootfs-aarch64.tar.gz` / `rootfs-x86_64.tar.gz`** — upstream Alpine
  minirootfs tarballs (one per guest architecture the page offers),
  downloaded as-is (nothing repacked).

At runtime the app fetches/imports both **same-origin, next to the built
`index.html`**: `./pkg/nixvm.js` (dynamic `import()`) and the
`./rootfs-<arch>.tar.gz` matching the arch picked in the toolbar (`fetch`;
nixvm gunzips it in-process via the `compcol` crate).
Neither path is known to Vite at build time (they don't exist in this
source tree), so `vite.config.js` sets `base: './'` and the app resolves
both via `import.meta.env.BASE_URL` at runtime rather than as bundled
imports/assets.

In CI (`.github/workflows/pages.yml`), both are copied into `web/dist/`
*after* `vite build` runs, so they land alongside `index.html` and the
built JS/CSS bundle in the final Pages artifact.

## Networking

The guest has internet access through an IP-packet tunnel. nixvm terminates
guest sockets in pktkit's userspace TCP/IP stack (`src/tunnel.rs`); the page
fetches a token from `https://ws.atonline.com/_special/rest/Network:jwt`,
opens `wss://grouterd.atonline.com/tunnel/<token>`, and relays packets: the
first text message is a JSON hello with the leased addresses and MTU, and
every binary message after that (either way) is one IP packet. The toolbar's
`net:` button shows the link state and turns it off/on.

The page owns the link (a wasm `Network`) and the guest boots on it. With
`?image=<name>` (say `?image=python:3.12-alpine`, plus `&cmd=sh` to replace
the image's command) the page first brings the link up, pulls that
Docker/OCI image over it — nixvm doing DNS, TLS and HTTP itself, so CORS
doesn't apply — and boots it instead of the bundled Alpine.

On wasm32 the pktkit crate reads its clock from `pktkit.now_ms` /
`pktkit.unix_ms` imports, which the wasm-bindgen glue imports from the bare
specifier `pktkit`. `index.html` maps that to `public/pktkit.js` with an
import map, and maps `purecrypto` to `public/purecrypto.js`: the purecrypto
crate's browser entropy source, `random_get`, filled from
`crypto.getRandomValues` — where the guest's `getrandom(2)`, `/dev/urandom`,
stack-canary seed and `RDRAND` come from, and the TLS that pulls images.

## Local dev

```sh
npm install
npm run dev
```

This starts the Vite dev server, but **the app will fail to boot** unless
`pkg/` and the `rootfs-<arch>.tar.gz` images are also reachable at the site root — Vite's
`public/` directory is served as-is at `/`, so the easiest way to get a
fully working `npm run dev` is to build those two artifacts once yourself
and drop them into `public/` (already gitignored — see `.gitignore`):

```sh
# from the repo root
rustup target add wasm32-unknown-unknown
cargo install wasm-pack
wasm-pack build --target web --no-default-features --features wasm,gpu
cp -r pkg/nixvm.js pkg/nixvm_bg.wasm pkg/snippets web/public/pkg/  # mkdir -p web/public/pkg first

# any Alpine minirootfs works for local testing (fetch one per arch you
# want the picker to offer); e.g.:
curl -sSL -o web/public/rootfs-aarch64.tar.gz \
  https://dl-cdn.alpinelinux.org/alpine/v3.20/releases/aarch64/alpine-minirootfs-3.20.3-aarch64.tar.gz
curl -sSL -o web/public/rootfs-x86_64.tar.gz \
  https://dl-cdn.alpinelinux.org/alpine/v3.20/releases/x86_64/alpine-minirootfs-3.20.3-x86_64.tar.gz
```

With those in place, `npm run dev` serves a fully working demo at
`http://localhost:5173/`.

## Production build

```sh
npm run build
```

Produces `web/dist/` (plain static files: `index.html`, hashed JS/CSS
assets). This is the command CI runs; CI additionally copies `pkg/` and
the rootfs images into `web/dist/` afterwards (see
`.github/workflows/pages.yml`) — running `npm run build` alone does **not**
produce a bootable site unless `web/public/pkg` and the
`web/public/rootfs-<arch>.tar.gz` images were already populated as above, in which case
Vite copies them into `dist/` automatically as static assets.

## Browser requirements

- `WebAssembly.instantiateStreaming` + ES modules (wasm-pack's `--target
  web` output).
- Top-level `await` (Vite `build.target: 'esnext'`).
All are supported by current Chrome, Edge, Firefox, and Safari; no
extra polyfills are included.

## UX notes

`busybox sh` is run under nixvm in interactive mode but is **not** attached
to a real TTY — no line editor, no local echo. `src/components/NixTerm.vue`
does that job itself: it echoes typed characters, buffers the current line,
and only calls into the guest (`write_stdin` + `pump`) on Enter, Ctrl-C, or
Ctrl-D-on-an-empty-line. `pump()` runs the guest synchronously to
completion of that input, so a long-running command briefly freezes the
tab — expected, and called out in the page's footer note.

## Graphical display

nixvm has a built-in Wayland compositor (`src/display/`), and the demo can
show it on a `<canvas>` next to the terminal. It is off unless asked for:
open the page with `?display=1`, or press the toolbar's **display** button
before Start (after boot it takes effect at the next Reboot). It works with
`?image=…` too (`?image=<name>&display=1`).

With the display on, the guest boots with `WAYLAND_DISPLAY=/tmp/wayland-0`
and a private `XDG_RUNTIME_DIR` (`/run/user/<uid>`, mode 0700), so Wayland
clients started from the shell find it. The lightest real client in
Alpine's repositories is `havoc`, a small Wayland terminal emulator (1.4 MB
with its dependencies: no cairo, no mesa). Over the demo's network tunnel:

```sh
apk add havoc   # about a minute on the interpreter
havoc &         # its window shows up within a second; click it and type
```

`wev` (`apk add wev`, about as small) opens a window and prints every input
event it receives, which is handy to check the key and pointer mapping.

(`weston-clients`' `weston-simple-shm` is the classic test client, but the
package drags in mesa and cairo — about 10 MB to download.)

How it's wired:

- `Terminal.display_env()` is the environment to boot with (passed as
  `new_on`'s / `from_image_on`'s `env`), and `enable_display(w, h)`, right
  after construction, attaches the compositor to the guest. While a display
  is attached `has_pending_work()` stays true, so the page keeps pumping the
  guest (every 20 ms when idle) and its clients stay live.
- `src/components/NixDisplay.vue` calls `display_frame()` each animation
  frame — it returns RGBA pixels only when the frame changed, and is also
  what fires the clients' frame callbacks — and paints them with
  `putImageData`, one display pixel per CSS pixel. The display is resized to
  its pane (`display_resize`, debounced).
- Input goes to the guest while the canvas has the focus (click it): keys
  as Linux evdev codes from `KeyboardEvent.code` (`src/keymap.js`; the
  clients repeat held keys themselves, so DOM auto-repeat is dropped), mouse
  buttons as `BTN_*`, the wheel as pixel scrolling, pointer positions scaled
  to display pixels. Keys still held when the canvas loses the focus are
  released. Otherwise the terminal keeps the keyboard.

## GPU acceleration

The guest can also get a GPU: a virtio-gpu render node
(`/dev/dri/renderD128`) that stock Mesa drives with its `virgl` driver, and
that nixvm replays on **WebGL2** in the page (`src/gpu/`, the `gpu` feature;
see ROADMAP.md, "GPU acceleration"). It is off unless asked for: open the
page with `?gpu=1`, or press the toolbar's **gpu** button before Start (after
boot, at the next Reboot). The boot banner names the WebGL renderer, or says
why there is no GPU (a build without `gpu`, or no WebGL2).

```sh
apk add mesa-dri-gallium mesa-utils   # ~70 MB: about 5 minutes on the interpreter
eglinfo -B -p surfaceless             # "virgl (nixvm GLES 3.0)", OpenGL ES 3.0
```

Mesa offers OpenGL ES 3.0 and desktop GL 3.2 core/compatibility (3.3
where the browser has `WEBGL_blend_func_extended`). With the display on as well
(`?display=1&gpu=1`), Wayland EGL clients show there: `apk add mesa-demos`,
then `es2gears_wayland &` (about 35 frames/s in headless Chromium on
SwiftShader).

How it's wired: `Terminal.attach_webgl2(gl)`, right after construction,
gives the guest the device. With the display on, `NixTerm.vue` makes that
context on the display pane's own canvas (`NixDisplay.vue`'s `glCanvas()`,
remade at each boot since a canvas keeps the first kind of context it
gets): nixvm then composites the guest's windows on the GPU too, and each
animation frame `display_present()` blits the frame onto the canvas — no
pixels are read back or cross into JS (`display_frame()` + `putImageData`
remain the path without a GPU). Without the display the context is on a
canvas that is never shown (1×1, no depth/stencil: the guest renders into
its own textures). Every GL call runs synchronously on the page's thread,
through `src/gpu/webgl.js` (shipped in `pkg/snippets/`). A lost context is
reported in the terminal; GL then fails until a Reboot.

### Checking it without a GPU

`scripts/gpu-check.mjs` boots a root in headless Chromium (WebGL2 on
SwiftShader), runs `tests/guest/gpu_triangle.c`, `gpu_scene.c` and
`gpu_gl33.c` (desktop GL 3.x core) there and compares their pictures with
references rendered natively (`NIXVM_GPU=egl nixvm run …`); `--cmd` runs
anything else instead, `--progs` picks the programs, and `--no-gpu` leaves
the GPU off (llvmpipe, in the same browser). SwiftShader's WebGL2 has no
dual-source blending, so the guest gets GL 3.2 there and `gpu_gl33` runs as
`GL32=1`, compared with `refs/gpu_gl33.gl32.ppm`. It needs a root with Mesa
and the programs in `/opt` (built with `gcc … -lEGL -lGLESv2` (`-lGL` for
gpu_gl33) in an Alpine root with `mesa-dev`), and a wasm-pack build with
`gpu`:

```sh
npm install                       # playwright-core
npx playwright-core install chromium   # or point $CHROME at one
node scripts/gpu-check.mjs --pkg ../pkg --rootfs root-with-mesa.tar.gz --ref refs/
```

`scripts/display-check.mjs` does the same for the display: it boots a root
with the display on a canvas sized like the pane, runs a Wayland client
(`es2gears_wayland` by default, `--cmd` otherwise), shows its frames as
the page does — `display_present` on the GPU's canvas, or
`display_frame` + `putImageData` with `--no-gpu` (or `--2d`: GPU on, frames
copied out) — and prints how many frames were shown and what showing one
cost, saving the canvas with `--out`. `--resize`, `--pointer` and
`--interactive` (type the command into a shell, as on the page) cover
what the page adds:

```sh
node scripts/display-check.mjs --pkg ../pkg --rootfs root-with-mesa.tar.gz --out gears.png
```

## Saving a session

The terminal's machine can be saved to bytes and carried on from them, in
the same page, after a reload or in another browser
([docs/snapshot.md](../docs/snapshot.md), § 5):

```js
const bytes = term.save_snapshot();            // a Uint8Array, between two pump()s
const again = Terminal.restore(bytes, rootfs); // the same root .tar.gz it booted from
```

The snapshot holds the guest — its processes, what it wrote over the root
and in `/tmp`, what was typed and not read yet — and neither the root image
(the page has it; another is refused) nor anything of the network link:
restored, the guest's connections to the outside are reset and its link is
down until `net_up` (or `Terminal.restore_on(bytes, rootfs, network)` for a
`Network` the page already drives). A machine with a display or a GPU, or
booted from an image, isn't saved: `save_snapshot` throws, naming it. The
demo page has no button for it yet.

`scripts/snapshot-check.mjs` checks it on the wasm module itself, in node
(no browser, no `npm install`): it types a shell session, saves it with a
background job running and input typed ahead, carries it on from the
bytes, twice, and checks what must be refused is. It takes a wasm-pack
build for node and `tests/guest/snap_vmsh.c` built static, or an Alpine
root for busybox `sh`:

```sh
wasm-pack build --target nodejs --out-dir /tmp/nixvm-node --no-default-features --features wasm
gcc -static -O1 -o /tmp/snap_vmsh tests/guest/snap_vmsh.c
node web/scripts/snapshot-check.mjs --pkg /tmp/nixvm-node --shell /tmp/snap_vmsh
node web/scripts/snapshot-check.mjs --pkg /tmp/nixvm-node --rootfs rootfs-x86_64.tar.gz --busybox
```

With `--dir` it crosses a session to a native nixvm and back (see the
script's header).
