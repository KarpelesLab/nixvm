# Graphics snapshots and live updates

A guest can drive the virtual DRM/KMS card with its own display server
(`--kms 1280x720`), or connect Wayland clients to nixvm's built-in
software compositor (`--display 1280x720`). Both modes support machine
snapshots, restore and live updates. Use one mode per VM.

## Keep a viewer connected

Start a managed VM with the `vnc` feature and a dedicated listener.
This example assumes your guest root contains a Wayland client at
`/usr/bin/foot`.

```sh
nixvm run --root ./root --display 1280x720 --control "$HOME/vm.sock" \
  --vnc 127.0.0.1:5900 --vnc-password-file "$HOME/vnc.password" -- /usr/bin/foot
```

Connect a viewer and run these commands in another terminal.

```sh
nixvm ctl --control "$HOME/vm.sock" snapshot-status
nixvm update --control "$HOME/vm.sock" --restart
nixvm ctl --control "$HOME/vm.sock" console
```

`--restart` exercises handoff using the current binary. A release update
uses the same path. The original CLI process keeps the listener, existing
viewers, authentication state and compression streams. A private Unix
socket carries frame requests, keyboard and pointer events, clipboard
updates and resize requests to the active VM. The worker finishes the
current request before capture. Subsequent requests wait for the new VM
to take over or the original VM to resume after a failed transfer.
Successive replacements take the same socket endpoint. The CLI also
keeps saving pictures requested with `--display-png` or `--kms-png`.

A long transfer can exceed a viewer's timeout. A `nixvm ctl ... vnc`
session uses the management connection itself. Reopen it after takeover
on a pathname control socket. Finish streams before requesting an update
on an inherited control descriptor. See the [control protocol](control.md).

VNC authentication is weak and the transport is unencrypted. Keep the
listener local and use an SSH tunnel to reach it remotely. A TCP listener
given no password gets a random one for the run, printed on stderr.
`--vnc-no-password` serves a loopback address without one: any local user
can then connect.

## Control the listener

The same control socket starts, stops and reconfigures the listener while
the VM runs, before and after updates. A VM with a screen and a control
socket needs no `--vnc` for it.

```sh
nixvm ctl --control "$HOME/vm.sock" vnc enable 127.0.0.1:5900
nixvm ctl --control "$HOME/vm.sock" vnc password set --file "$HOME/vnc.password"
nixvm ctl --control "$HOME/vm.sock" vnc disconnect
nixvm ctl --control "$HOME/vm.sock" vnc disable
```

The original CLI process owns the listener and its settings. Workers relay
these commands to it. See [the VNC listener](control.md#the-vnc-listener)
for the full command set and rules. Connected viewers keep their session
when the password changes; `vnc disconnect` drops them.

## Restore from a file

```sh
nixvm snapshot take --control "$HOME/vm.sock" --stop vm.nvm
nixvm restore --control "$HOME/vm.sock" --vnc 127.0.0.1:5900 \
  --vnc-password-file "$HOME/vnc.password" vm.nvm
```

A file restore starts a fresh listener only when requested, with the
restore's own `--vnc`, `--vnc-password[-file]` and `--vnc-no-password`
options, or later with `vnc enable`. Reconnect
the viewer. The snapshot contains the guest's display and input state.
Host listener settings, viewer connections and VNC credentials stay
outside the file. The snapshot can contain sensitive pixels, clipboard
data and queued keystrokes. Protect it like the running VM.

Embedders can get the restored console from `RestoredSandbox::console()`
before running the guest, or use `Controller::console()` while it runs.

## What travels

* **KMS and input** include the current mode, connector and hotplug
  state, primary and cursor planes, dumb buffers and their mappings,
  PRIME exports, file handles, pending flips, vblank waits and unread
  DRM events. The memory table stores each buffer's pages once. Keyboard,
  pointer and virtual terminal descriptors, evdev grabs, held keys,
  repeat delays and per-open input queues resume with the guest.
* **The built-in display** preserves the Wayland listener and connected
  clients, protocol objects and queued messages, shared-memory pools and
  buffers, pending surface changes, focus, stacking, cursor, frame
  callbacks, clipboard state and input queues. The software compositor
  saves its own copy of committed pixels because a client may already
  have reused its buffer.

The optional critical `GRAPHICS` chunk has kind 50 and compatibility
level 1. It uses the same 64 MiB uncompressed record limit as other
snapshot chunks. KMS buffer pages are separate. The built-in compositor's
copies of committed pixels count toward the limit.

GPU-backed rendering and imported GPU buffers, NVIDIA passthrough,
nixvm's Xwayland integration (`--x11`), sound, multiple displays and
unsupported host services prevent capture. Retry after pending clipboard
pipe transfers finish. Other [snapshot restrictions](snapshot.md) apply.
