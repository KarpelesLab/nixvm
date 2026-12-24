# Published ports and connections from outside

By default nothing outside a VM can connect to anything in it: a guest
that listens is reached from inside the VM only, and nixvm listens on
nothing. Two things open a way in, each only when asked for:

* **A published port**, `nixvm run -p` or `SandboxBuilder::publish`: a TCP
  port of the host whose connections go to a port the guest listens on.
* **The embedder's handle**, `nixvm::kernel::Ingress`: a program that
  embeds nixvm opens a connection to a guest port itself, with no host
  socket involved (this is also what exists in a browser).

Both are TCP only. A published port gives the outside a path to that one
guest port and to nothing else, and gives the guest nothing: see
[what it does not change](#what-it-does-not-change).

```sh
# The guest's port 8000 on the host's loopback, port 8080.
nixvm run -p 8080:8000 -- sh -c 'echo hello from the guest | nc -l -p 8000'
nc 127.0.0.1 8080                 # from another terminal: hello from the guest

# A port the system chooses; nixvm says which.
nixvm run -p 8000 -- nc -l -p 8000
# nixvm: published 127.0.0.1:41873 -> 8000/tcp
# nixvm: published [::1]:41873 -> 8000/tcp
```

## `-p [host_ip:][host_port:]guest_port`

The syntax is `docker run -p`'s for one TCP port (`/tcp` may follow; an
IPv6 address goes in brackets, `[::1]:8080:80`). `-p` (`--publish`) is
repeatable.

| Written | Host side | Guest port |
| --- | --- | --- |
| `80` | a port the system chooses, on `127.0.0.1` and `::1` | 80 |
| `8080:80` | port 8080 on `127.0.0.1` and `::1` | 80 |
| `127.0.0.1:8080:80` | `127.0.0.1:8080` only | 80 |
| `127.0.0.1::80` | a port the system chooses on `127.0.0.1` | 80 |
| `0.0.0.0:8080:80` | port 8080 on every IPv4 address of the host | 80 |
| `[::]:8080:80` | port 8080 on every address the host's `::` socket takes | 80 |

**The default host address is the loopback, not every address.** This
differs from Docker, where `-p 8080:80` publishes to the whole network. A
guest's port is reachable from other machines only when the port names an
address they can reach (`0.0.0.0`, `::`, a LAN address). With no address,
the port is bound on both loopback addresses with one port number; a host
without IPv6 gets `127.0.0.1` alone.

Each bound address is printed on stderr before the guest starts
(`nixvm: published HOST -> PORT/tcp`), which is how a port the system
chose is learned. A port that cannot be bound (in use, not an address of
this host, a privileged port) fails the start with a message naming it,
before anything of the guest is loaded. When the run ends, however it
ends, the host's sockets are closed: nothing is left listening.

Not supported, and refused with a message: UDP (`53/udp`), port ranges
(`8000-8010:8000-8010`), host names in place of an address.

From Rust:

```rust
use nixvm::sandbox::{Publish, Sandbox};

let sandbox = Sandbox::builder()
    .root_dir("/srv/alpine")
    .publish(Publish::tcp(80).on_port(8080))      // or "8080:80".parse()?
    .shell("echo hello | nc -l -p 80")
    .build();
for port in sandbox.publish_ports()? {            // bound now, before the run
    println!("{port}");                           // 127.0.0.1:8080 -> 80/tcp
}
sandbox.run()?;
```

`Sandbox::publish_ports` binds the ports ahead of the run and returns
where each listens; without it the run binds them as it starts. Host
ports exist on Unix hosts only: elsewhere (a browser) a sandbox with
published ports fails to start, and `Ingress` is the way in.

## What the guest sees

An ordinary incoming connection on its listening socket: `accept` returns
it, and it reads, writes, half-closes (`shutdown`), lingers and resets
(`SO_LINGER`) as a connection the guest made to the outside does.

* **Which listener.** One in the VM's first network namespace, bound to
  the port on the wildcard address (`0.0.0.0`, `::`) or on the loopback
  (`127.0.0.1`, `::1`), as with `ssh -L`. A connection that arrived over
  IPv4 goes to an IPv4 listener, else to a dual-stack `::` one, else to
  an IPv6-only one; one that arrived over IPv6 goes to an IPv6 listener,
  else to an IPv4 one. A listener on another address (`127.0.0.2`, a
  bridge address) or in another network namespace (a container's of the
  guest's own) is not reached.
* **The peer address** (`getpeername`, `accept`): the real peer, with its
  port, when the socket's family can name it and the guest cannot mistake
  it for part of its own world; otherwise the VM's gateway, `10.0.2.2` or
  `fd00:6e78::2`, with the peer's port. The gateway stands in for a peer
  on the host's own loopback (so every connection through a port
  published on the loopback), for an address the guest holds or routes
  inside the VM, for an IPv6 peer of an IPv4 listener and the reverse. An
  outside peer is never shown as a loopback address, since programs
  trust those. Docker's userland proxy likewise shows the bridge gateway.
* **The local address** (`getsockname`): the address the guest listened
  on; for a wildcard listener, the guest's address on its link
  (`10.0.2.15`, `fd00:6e78::15`) when the VM has a network, else the
  loopback address.
* **Before the guest listens**, when the listener's backlog is full (the
  number it gave `listen`, counted as Linux counts it), or at the VM's
  limit of inbound connections, a connection is refused. Through a
  published port that is a reset right after the connection is made
  (`ECONNRESET`, from the first read or from `connect` itself) rather
  than `ECONNREFUSED`: the host's port is open from the start. A client
  that starts before the server retries, as it would against Docker's
  proxy.

## What is bounded

What arrives on a published port comes from an adversary, and so may the
guest be. Nothing grows with what either sends.

* A published port's connection is the host's TCP socket itself, read and
  written by the guest's socket calls: nixvm keeps no buffer of its own
  between them. A guest that stops reading fills the host's socket
  buffers and the peer's writes stall; a peer that stops reading stalls
  the guest's `write` (or gives it `EAGAIN`).
* An `Ingress` stream holds at most 64 KiB each way
  (`GuestStream::CAPACITY`), charged to the VM when it is opened.
* **Inbound connections at once**: 1024 for a VM, waiting for `accept` or
  accepted and not closed (`NIXVM_LIMIT_INBOUND_CONNECTIONS`,
  `Ingress::set_limit`). One more is refused. Each is also charged to the
  VM's kernel memory (`NIXVM_LIMIT_KERNEL_MEMORY`), counts as an open file
  of the guest once accepted, and holds one descriptor of the host
  process: on a host with a low `ulimit -n`, lower the limit to match.
* A closed connection's slot in the socket table is used again, so the
  table does not grow with the number of connections a peer makes.

## What it does not change

* **The guest cannot open, see or choose any of it.** It cannot make
  nixvm listen anywhere, cannot learn which host port leads to it, and
  has no call that publishes a port.
* **Egress is what it was.** With `--no-network` a published port still
  works: it is a way in only, and the guest still cannot connect out
  (not to the peer's address, not to the gateway). With an allowlist or
  the host's network, the same checks apply to what the guest sends, and a
  change of policy on a running VM (`nixvm ctl network …`) resets its
  outgoing connections and leaves inbound ones alone.
* **Only the named guest port is reachable**, and only through a listener
  in the first network namespace.

## Snapshots and live updates

* A VM with published ports **cannot be snapshotted or updated in
  place**: `nixvm snapshot take` and `nixvm update --restart` (and
  `Controller::snapshot`) are refused with a message naming the published
  ports, and the machine runs on. The ports are not recorded in a
  snapshot, and their sockets are not handed to a successor process, yet.
  For the same reason `-p` with `--snapshot-on-exit`,
  `--snapshot-on-failure` or `--snapshot-on-process-failure` fails the
  start, rather than leaving no snapshot when its time comes.
* A VM reached only through `Ingress` snapshots as usual. A connection
  from outside is saved like any connection to the outside: what the guest
  had not read comes first, then the restored guest finds it reset. Its
  listeners are restored, and `RestoredSandbox::ingress` opens new
  connections to them.

## The embedder's handle

```rust
let sandbox = Sandbox::builder().inbound() /* … */ .build();
let ctl = sandbox.controller();
std::thread::spawn(move || sandbox.execute());
// … once ctl.is_running():
let way_in = ctl.ingress()?;
let mut stream = way_in.connect(8080)?;     // Err(Refused::NotListening) until the guest listens
stream.write_all(b"GET / HTTP/1.0\r\n\r\n")?;
```

`Ingress::connect` gives a `GuestStream` (`Read` + `Write`, blocking or
not, `shutdown_write` for a half-close); `connect_from` names the peer the
guest should see; `offer` hands over a connection of the embedder's own (a
`HostConn`). `listening(port)` and `connections()` report, `set_limit`
bounds. `SandboxBuilder::inbound` tells the run that connections will come
this way, so that a guest with nothing to do but wait for one is not taken
for deadlocked. With `Kernel` directly, `Kernel::ingress()`; with a pumped
`Vm` (the browser), `Vm::ingress()`, used between pumps. When the VM ends,
open streams read what the guest had written and then the end, and new
connections are refused.

## Not there yet

UDP ports; port ranges; adding or removing a published port on a running
VM (no control-socket command, no `nixvm port`); holding a connection
that arrives before the guest listens instead of resetting it; recording
published ports in a snapshot and carrying their sockets across a live
update; `-p` on `nixvm restore`.

One thing a server in the guest may notice: `poll` and `epoll` report a
connection from outside (as one to the outside) writable even while its
peer is not reading. A blocked `write` waits as it should; a non-blocking
server that waits for `POLLOUT` before sending more to a stalled peer
spins instead of sleeping until the peer reads.
