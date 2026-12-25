# Managing a running nixvm

Use a control connection to manage a guest from a supervisor, open a shell
inside the same guest, or move the machine to another process. Management
is opt-in. Both `run` and `restore` accept one of these options.

* `--control PATH` listens on a new Unix stream socket, mode 0600. It
  checks peer credentials against the socket owner's UID and removes the
  path on exit. Use a private directory outside the guest filesystem.
  `nixvm ctl --control PATH` likewise refuses a socket served by another
  UID.
* `--control-fd N` takes ownership of a connected Unix stream descriptor
  inherited from the launcher, such as one end of a socket pair. Use an
  fd of at least 3. This option trusts the launcher to choose the peer.
  The connection can carry multiple requests and streams simultaneously.

**Give this access only to trusted controllers.** The peer can inspect
guest data, run guest programs, enable host networking, read the console,
stop or snapshot the machine and install a nixvm update. No further password is requested,
including when opening a VNC session through this connection.

## Try it

In one terminal, start a guest with room for CPU and RAM growth. This
example assumes an Alpine root at `./alpine`.

```sh
nixvm run --root ./alpine --control "$HOME/vm.sock" --no-network \
    --cpus 1 --max-cpus 4 --mem 256M --max-mem 1G -- /bin/sleep 3600
```

In another terminal, inspect and change the same run.

```sh
vmctl() { nixvm ctl --control "$HOME/vm.sock" "$@"; }
vmctl capabilities
vmctl status
vmctl pause
vmctl set-cpus 2
vmctl set-memory 512M
vmctl network allow example.org '*.example.org'
vmctl resume
vmctl shell
```

`shell` runs a fresh `/bin/sh` with its own controlling terminal. Exit
the shell to return to the host. **Ctrl-]** leaves it running and prints
its PID. Reconnect with `vmctl attach PID`. Use `vmctl sessions` to
find available sessions, including ones carried over by a VM snapshot.

```sh
vmctl exec -t -- /bin/sh -l
printf 'some input\n' | vmctl exec -T -- /bin/cat
vmctl exec -d -t -- /bin/sh
vmctl sessions
vmctl processes
vmctl network none
vmctl snapshot-status
nixvm snapshot take --control "$HOME/vm.sock" --digest vm.nxs
```

`exec` takes an argument vector. For shell syntax invoke `/bin/sh -c`
explicitly. It launches with PID 1's working directory, credentials,
limits and namespaces, and the guest launch environment. The process
gets separate stdin and combined stdout/stderr. The client exits with
the guest command's status. With terminal stdin the client uses a PTY
and forwards window size changes. Force a PTY with `-t` or binary pipes
with `-T`. `-d` starts the command detached and reports its PID. An
unplanned disconnect cancels an attached command. Detached commands can
block when their output buffer fills, and only live sessions can be
reattached. Each session has at most one attached client.

## Commands

All commands below follow `nixvm ctl --control PATH`. Both `ctl` and
`snapshot take` can also use `--control-fd N` on a **fresh** connection.
Use the wire protocol below to reuse a descriptor across commands.

| Command | Result |
|---|---|
| `capabilities` | Protocol version, commands, network subcommands and availability of the console and VNC. `vnc-control` among the commands means the `vnc` subcommands below can control a listener. |
| `status` | Running and paused flags, online and maximum CPUs, current and maximum RAM, free and available bytes, host PID and nixvm version |
| `update [check\|restart]` | [Update a running VM](#update-a-running-vm), check for a release, or transfer to another process running the current executable |
| `pause`, `resume` | Park all guest CPUs or let them run again. Aliases are `freeze` and `thaw`. Host clocks and I/O continue. Management remains available. |
| `set-cpus N`, `set-memory SIZE` | Increase or decrease within boot limits. RAM sizes accept bytes or binary K/M/G suffixes. A failed shrink leaves RAM size unchanged. |
| `processes` or `ps` | Tab-separated PID, PPID, process group, session ID, UID, state and command in the initial PID namespace |
| `signal PID SIGNUM` | Signal a positive guest PID. Use 0 to check whether it exists. |
| `exec [-d] [-t\|-T] [--] PROGRAM [ARG...]`, `shell` | Run a guest command or open a shell |
| `sessions`, `attach PID` | List managed sessions or take over a detached terminal or pipe |
| `network [ARGS...]` | Inspect or set access, host allowlists, DNS, link addresses and MTU. See [live network control](network.md). |
| `snapshot-status` | Report known blockers as `available no` and `reason ...`, or `available yes`. State can change before the snapshot. |
| `disks`, `disk-snapshot MOUNT` | With `fstool`, inspect writable qcow2 volumes or freeze a disk layer and report the parent's host path. The running guest writes to a new child. |
| `console` | Screen dimensions and availability of input, clipboard, audio in and audio out |
| `console frame`, `console resize W H` | Write a binary PPM screenshot to stdout or request a new viewport in pixels |
| `console key CODE down\|up`, `console button CODE down\|up` | Send Linux evdev key or button codes in decimal |
| `console move X Y`, `console scroll DX DY`, `console leave` | Move the pointer, scroll in pixels, or leave the screen |
| `console clipboard get`, `console clipboard set TEXT` | Read or write UTF-8 clipboard contents |
| `vnc` | Serve one RFB session over stdin/stdout. Requires the `vnc` feature and a screen configured at boot, such as `--display 1024x768` or `--kms 1024x768`. No separate listener is needed. For connected viewers that should survive live updates, use [a dedicated VNC listener](graphics.md). |
| `vnc status` | `listening yes\|no`, `address`, `auth password\|none\|unset`, `viewers N` and `control yes\|no`. See [the VNC listener](#the-vnc-listener). |
| `vnc enable [ADDR]`, `vnc disable` | Start the VNC listener (at ADDR, else the last address, else `127.0.0.1:5900`), or stop it and hang up on its viewers |
| `vnc password set [--file PATH]` | Read a password from stdin, or the first line of PATH, for new viewers |
| `vnc password none`, `vnc password generate` | Let new viewers in without a password, or make up a random one and print it |
| `vnc disconnect` | Hang up on every viewer and keep listening |
| `events` | Print management notifications until the connection closes |
| `stop` | End the run |

Use `nixvm snapshot take --control PATH [--stop] [--zstd] [--digest] [--image-digests] FILE`
for machine snapshots. A paused guest stays paused after a live snapshot.
Use `--stop` to end the source run on success and `nixvm restore --control
PATH FILE` to start another run. A machine snapshot can refer to external
files, including frozen qcow2 backing layers. Keep them available to the
restoring machine. See [snapshot limitations](snapshot.md) for unsupported
devices and platforms.

## The VNC listener

A CLI built with the `vnc` feature keeps the listener of `--vnc` in the
original foreground process and lets the control connection change it while
the VM runs. A VM started with `--control` and a screen (`--display`, `--kms`
or `--vnc`) can do so even without `--vnc`. One with no screen reports
`control no` in `vnc status`, and other `vnc` subcommands fail. Embedders of
the library get the same answer: there is no listener to control unless the
host installs one.

```sh
vmctl vnc enable 127.0.0.1:5901    # listening yes, address, password XXXXXXXX
vmctl vnc status
printf 'secret\n' | vmctl vnc password set
vmctl vnc password set --file "$HOME/vnc.password"
vmctl vnc password generate        # password XXXXXXXX
vmctl vnc disconnect
vmctl vnc disable
vmctl vnc enable                   # the last address, the same password
```

`vnc enable` follows the rules of `--vnc`. An address other machines can
reach needs a password. A TCP listener with no password chosen gets a
random one, printed in the reply as `password XXXXXXXX` rather than on
stderr, and kept for later listeners. A Unix socket path is mode 0600,
lets in only its owner's UID and needs no password. `vnc password none`
is the explicit opt-out, like `--vnc-no-password`. It is refused while the
listener is on an address other machines can reach, and its reply warns
that any local user can connect to a TCP listener. `vnc status` reports
`auth unset` while nothing is listening and no password was chosen.

A password change applies to viewers connecting afterwards. Connected
viewers stay connected, so follow it with `vnc disconnect` to make every
viewer authenticate again. A viewer still in the handshake when the password
changes is turned away. VNC passwords are 8 bytes; a longer one is cut, and
the reply says so.

The password travels on the control connection as a request parameter
(`vnc password set\0TEXT` on the wire, like `console clipboard set`),
never as a word of the command. `nixvm ctl` reads it from stdin or `--file`,
so it is not in the process list. That is safe because the control socket
is mode 0600 and checks its peer's UID. VNC itself stays weak and
unencrypted: see [graphics](graphics.md).

The listener, its viewers and its settings (address, password, enabled
or not) live in the original process. After the first [update](#update-a-running-vm)
that process is the supervisor, and the worker serving the control socket
relays each `vnc` command to it over their private channel, so the settings
carry over every later update. A worker started by an older supervisor
reports `control no`. A [file restore](graphics.md#restore-from-a-file) takes
its settings from its own `--vnc` options. The `vnc enable`, `disable`,
`disconnect` and `password` commands are reported as events without the
password.

## Update a running VM

Start with a Unix CLI build that advertises `update` in `capabilities`.
An older server needs a one-time manual upgrade before it can accept
this command. For the example above, run

```sh
nixvm update --control "$HOME/vm.sock" --check
nixvm update --control "$HOME/vm.sock"
nixvm ctl --control "$HOME/vm.sock" status
```

The running server checks the latest GitHub release for its own platform.
`--check` reports `version` and `latest` without installing anything.
An update to a newer release requires an official build and a writable
installation directory. Protect that directory and the server's launch
environment, including any `NIXVM_UPDATE_API` override. The controller
cannot specify an executable or download URL. The command affects one
running VM and the binary on disk. Other running VMs continue as before.

To try the transfer offline, including on a source build, run
`nixvm update --control "$HOME/vm.sock" --restart`. This launches the
current executable again. A successful replacement reports its `version`
and `host-pid` (the worker executing the guest). The `supervisor-pid`
identifies the original foreground command. All three fields are also
in `status`. The update reply tells you how RAM moved.

* `ram-transfer shared` means the replacement mapped the same physical
  RAM pool. On Linux and macOS, `run` and `restore` automatically request
  this backing when started with `--control` or `--control-fd`. The
  backing is an anonymous Linux memfd or an unlinked macOS shared memory
  object. The update sends frame offsets and sharing information.
* `ram-transfer streamed` means the running VM used private memory.
  This happens if the host could not create shared RAM at startup.
  Reserve space for both copies of the guest's resident memory in this
  case. The replacement will try to use shared backing for future updates.

1. The server stages the archive, checks it against the release's
   `SHA256SUMS`, verifies the candidate's version and launches it. The
   guest keeps running through the initial handshake.
2. The server parks all vCPUs and streams checksummed VM state over a
   private Unix socket. It passes the control socket, [live network
   descriptors](snapshot.md#network-area-network), display bridge and
   [shared RAM and tmpfs descriptors](snapshot.md#memory-area-memory)
   over the same channel.
   The transfer needs no snapshot file. Keep external mounts and backing
   images available.
3. After the new process restores the machine and reports readiness,
   the server atomically installs the staged binary and gives the new
   process permission to run. A paused guest stays paused. Standard
   streams, network policy and exit snapshot settings carry over.

The `pause-us` field measures microseconds from the final stop of all
vCPUs through the replacement's acknowledgement just before scheduling.
It excludes download, startup and the wait to reach a safe stopping
point. A paused VM stays paused. If the acknowledgement is lost, the
value ends at the sender's authorization to run.

The pause includes walking page mappings, transferring filesystem
and device state, and rebuilding page tables. Allow memory for those
structures in both processes. Remote peers can still time out.
[Snapshot restrictions](snapshot.md#6-what-state-exists-and-how-each-kind-is-saved)
apply. Unsupported devices or sockets can prevent an update. If setup,
transfer or installation fails, the original VM keeps its sockets and
returns to its previous running or paused state. If the channel fails
between installation and the final signal, the binary on disk may already
be newer. Once the replacement takes over, the old VM is discarded.

After its first update the original CLI supervises the guest. It starts
each new worker as a direct child, reaps replaced workers and returns the
final guest exit code. Send SIGINT, SIGHUP or SIGTERM to the stable
`supervisor-pid` to forward the signal to the VM. A worker killed by a
signal produces exit code 128 plus the signal number. The supervisor
also keeps existing [VNC connections](graphics.md) alive. A VM started
by an older CLI gains a supervisor at the first worker supporting this
protocol. Earlier CLI processes continue waiting as before.

The equivalent `ctl` commands and protocol v1 request bodies are `update`,
`update check` and `update restart`. For a pathname socket, reconnect at
the same path after takeover. Use `sessions` and `attach PID` to reconnect
to a guest shell. With `--control-fd N`, finish or detach streams,
unsubscribe from events and wait for all replies before requesting the
update. Wait for its reply before sending the next request. Keep the
same connection and increase the request ID without a second `hello`.

## A supervisor using a socket pair

Here is a minimal Python example. The same handshake works on a pathname
socket. The server may still be starting when the socket first appears,
so check `running` before sending commands that require a guest.

```python
import socket
import subprocess
import time

parent, child = socket.socketpair()
fd = child.fileno()
vm = subprocess.Popen(
    ["nixvm", "run", "--root", "./alpine", "--control-fd", str(fd),
     "--", "/bin/sleep", "3600"],
    pass_fds=(fd,),
)
child.close()
with parent, parent.makefile("rb") as reader:
    parent.sendall(b"hello 1\n")
    assert reader.readline() == b"nixvm 1\n"

    def request(number, command):
        body = command.encode()
        parent.sendall(f"{number} request {len(body)}\n".encode() + body)
        ident, kind, size = reader.readline().split()
        reply = reader.read(int(size))
        assert int(ident) == number and kind == b"ok", reply
        return reply

    for number in range(1, 101):
        if b"running yes\n" in request(number, "status"):
            break
        time.sleep(0.05)
    print(request(number + 1, "capabilities").decode())
    request(number + 2, "stop")
vm.wait()
```

## Wire protocol v1

The original [one-line commands](snapshot.md#5-api)
remain available. For a persistent session send the ASCII bytes
`hello 1\n` and require the response `nixvm 1\n`. Both sides then use
the same framing. Rust implementations can use
[`sandbox::control::wire`](../src/sandbox/control/wire.rs).

```text
ID KIND LENGTH\n
```

Exactly LENGTH payload bytes follow the header. There is **no trailing
delimiter**. Headers are at most 64 bytes including LF. LENGTH is a
decimal byte count from 0 to 65536. ID is an unsigned decimal 64-bit
integer. Start each new `request` with an ID greater than all previous
request IDs. ID 0 is reserved for events. Reuse a command's ID for all
its stream messages. Malformed framing or ID reuse ends the connection.

For example, send `1 request 6\nstatus` then `2 request 5\npause`.
A successful pause replies `2 ok 0\n`. Ordinary request bodies are
UTF-8 command lines without a trailing newline. Replies use `ok`
with UTF-8 output or `error` with a diagnostic. Large or binary results
arrive as zero or more `data` frames followed by `ok`. Discard partial
results on `error` or disconnect. Multiplex by ID because data and
events may arrive between replies.

* `subscribe` enables `0 event` frames. `unsubscribe` disables new events.
  Events report completed management operations on this listener, such
  as `pause`, `resume`, `set-cpus 2`, `set-memory 512M`, `network`,
  `signal 42 15`, `disk-snapshot`, `snapshot`, `stop` and `shutdown`.
  Their ordering relative to a command reply is unspecified. Query
  current state after reconnecting. A subscriber falling more than 64
  notifications behind can be disconnected.
* `snapshot [stop] [zstd] [digest] [image-digests]` streams the snapshot
  as `data`. The optional `image-digests` hashes entire backing images.
  Snapshot generation serializes other requests on this connection.
* `exec [detached] [tty COLS ROWS]\0PROGRAM\0ARG...` uses literal NUL
  separators. Spaces, empty arguments and newlines are preserved. For
  example, `exec tty 80 24\0/bin/sh`. Omit the `tty` clause for pipes.
  A detached start replies `ok` with `pid N\n`.
* `attach PID` and a foreground `exec` open a bidirectional stream.
  Wait for `ready` with `pid N\nmode tty\n` or `pid N\nmode pipe\n`.
  The terminal `ok` includes `exit CODE\n` on exit, or `detached PID\n`
  on an explicit `detach` input frame.
* `vnc` opens a bidirectional stream with an empty `ready` payload.
  Carry the RFB byte stream inside `data` frames.
* For each bidirectional stream, consume output `data` continuously.
  Send stdin as `data`, waiting for an empty `ack` after each input
  packet before sending more. Send an empty `eof` to close stdin or
  type Ctrl-D on a PTY. A `resize` body is ASCII `COLS ROWS`. End a
  command or viewer with an empty `cancel` frame, or leave a process
  running with an empty `detach` frame. The server bounds simultaneous
  streams to 16 per connection and queues at most eight incoming frames
  per stream. A blocked guest stream permits independent management
  requests, including `resume`, on the same connection.
* `console clipboard set\0TEXT` and `vnc password set\0TEXT` use one
  literal NUL before the text.
  `console frame` streams PPM data.

The Rust entry points are [`Controller`](../src/sandbox/control.rs),
[`ControlSocket::bind` and `ControlConnection::serve`](../src/sandbox/control/socket.rs).
Dropping the server guard closes its clients.
