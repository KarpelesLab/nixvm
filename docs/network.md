# Live network control

The [management connection](control.md) can inspect or change the active
sandbox, including while it is paused. Each change takes effect between
guest CPU slices, with all CPUs stopped. The same operations are available
from Rust through `Controller::network_command(&["allow", "example.org"])`.
Omit the initial `network` word in the Rust call.

```sh
nixvm ctl --control /run/nixvm.sock network
nixvm ctl --control /run/nixvm.sock network allow example.org '*.example.org'
nixvm ctl --control /run/nixvm.sock network dns 9.9.9.9 1.1.1.1
nixvm ctl --control /run/nixvm.sock network link 1450 10.7.0.3/24 fd00::3/64
nixvm ctl --control /run/nixvm.sock network none
nixvm ctl --control /run/nixvm.sock network host
```

None of this opens a way in: connections from outside the VM exist only
through [published ports](publish.md) (`nixvm run -p`), which are fixed
for the run. A change of policy here resets the guest's connections to
the outside and leaves the ones that came in through a published port
alone, and `network none` does not close a published port.

## Commands

| Request | Effect |
| --- | --- |
| `network` or `network status` | Show the current policy, host patterns, link and DNS servers. |
| `network none` | Disable external access. Local sockets, including guest loopback, remain available. |
| `network host` | Enable native host egress and remove any host-name allowlist. The built-in destination guard always applies. |
| `network allow [--by-address] NAME...` | Replace the entire allowlist and enable native egress. By default the checks match `nixvm run --allow-host`. |
| `network dns IP [IP [IP]]` | Replace the guest’s `/etc/resolv.conf` with one to three public or guest-loopback resolver addresses. Under an allowlist, the guest's DNS may then reach only these. |
| `network dns default` | Restore the sandbox’s default resolver file for the current policy, and the default resolvers an allowlist permits. |
| `network link MTU CIDR [CIDR]` | Set the guest-visible `tun0` MTU and addresses, one per family. |
| `network link default` | Use the backend’s link settings again. |

The policy changes above replace the backend. The built-in packet tunnel
reports `network pktkit`. Other embedder backends report `network custom`.
Selecting `host` or
`allow` switches it to native host networking. The management connection
can grant access even to a guest booted offline, so give it only to a
trusted supervisor.

## What changes in the guest

An exact name permits only that name. `*.example.org` covers subdomains
and excludes the bare `example.org`. Quote patterns on the invoking shell.
Disallowed DNS lookups return NXDOMAIN. The allowlist requires an allowed
name to resolve to the destination, checks TLS SNI or HTTP/1.x Host and
restricts UDP to DNS. See [NameAllowlist](../src/kernel/egress/allow.rs)
for details, including limits on what can be checked inside encrypted
connections. The optional `--by-address` also permits TCP protocols that
send no host name to an address learned for an allowed name. This grants
access to other services sharing that address. A connection naming a
disallowed host still fails. So does a TLS ClientHello or HTTP/1.x request
that is malformed or ambiguous, such as two `Host` headers, an absolute URL
naming another host, a bare line feed or two server names.

Under an allowlist, DNS over UDP or TCP port 53 goes only to the resolvers
nixvm gave the guest. These are `1.1.1.1` and `8.8.8.8` by default, or the
list from the latest `network dns`, which a snapshot keeps. A query to any
other server fails: `EPERM` over UDP, `ECONNREFUSED` over TCP. This applies
to a guest that rewrites `/etc/resolv.conf`, and to a root that ships its own
file naming other servers. Use `network dns` to permit those. A query
leaves rebuilt from its header and question, with at most a bare EDNS `OPT`
record. The guest's other bytes never leave. Only answers to queries in
flight come back, and the rest are dropped. Over UDP, an answer must come
from the server and port the query went to. Host and custom-backend modes
without an allowlist leave DNS unrestricted. The [destination guard](../src/kernel/egress.rs) keeps
loopback inside the guest and rejects private, link-local, shared and
reserved destinations even in host mode.

Changing policy or the active link resets external TCP streams, including
pending connects. The guest can still read bytes already buffered in the
VM. Existing UDP and ICMP sockets lose their old host endpoints. A pending
receive or `SO_ERROR` can report `ENETRESET` once. Future sends on the
same descriptor are subject to the new configuration. An invalid request
leaves the policy intact. Reapplying the same native policy leaves current
connections alone.

Changing connectivity updates the generated resolver file if its contents
still match the previous default and it is writable. A custom resolver file
survives policy changes. Explicit `network dns` replaces all contents,
including any search domains or options. It edits a regular file of at
most 4 KiB on the guest root in the initial mount namespace. Symlinks,
multiply linked files, separate mounts and direct host binds are excluded.
A status reply reports `dns unavailable` for these files. DNS changes alone
leave connections intact. Applications may cache resolver configuration.

Link addresses and MTU appear in guest netlink and interface queries.
The addresses are nominal, as with the default host backend. Outgoing
sockets still use the host’s actual routes. A family omitted from the
link has no route through it. MTUs range from 68 to 65535, with a minimum
of 1280 for IPv6. An override can be set while offline and applies when
egress becomes active. The initial network namespace owns the backend.
Other namespaces need a route through it to use egress.

## Snapshots and custom backends

A [snapshot](snapshot.md) carries the active policy, remembered addresses
for allowed names, resolver file, `network dns` servers and link override. A snapshot taken after
`network none` restores offline. To reapply an earlier allowlist, supply
its names again. A default restore recreates the native host backend with
its saved allowlist. The restore options `--no-network` and `--allow-host`
override that policy.

With an embedder’s custom backend, supply a replacement through
`RestoreOptions::egress`, or restore offline using `loopback_only(true)`.
Without a replacement a normal restore fails and a forced restore uses
loopback only. **An explicit replacement controls access**, even if the
snapshot was offline. To keep a name restriction on a custom transport,
pass `Box::new(list.wrap(transport))` as the replacement. A bare transport
has no automatic name filter. The replacement receives the saved state
through `Egress::load_state`, and the allowlist wrapper retains remembered
addresses only for names it permits.

## Migrating a pktkit tunnel

With the `tunnel` feature, installing `Tunnel::egress()` makes the VM own
the TCP/IP state. A snapshot includes the IPv4 and IPv6 leases, MTU,
outbound packets, live TCP streams and handshakes, unread and unacknowledged
bytes, timers and UDP peer ports. Guest receive queues retain datagrams
and ICMP replies. The built-in allowlist also saves partially checked
HTTP and TLS headers, request framing and DNS queries awaiting replies.

Use a save-and-stop request for migration. The scheduler pauses packet
delivery while saving and silently retires the source link after the
snapshot writer flushes successfully. A failed write or a save without
stopping leaves the original link active. For a manual `Kernel::snapshot`,
stop the external packet pump before saving and call `tunnel.retire()`
after success, before dropping the original VM.

```rust
let restored = Sandbox::restore(reader, RestoreOptions::default())?;
let tunnel = restored.tunnel().expect("snapshot used pktkit");
let lease = tunnel.lease();
// Route the saved lease to this link. Resume injecting incoming packets
// and draining take_outbound() on the transport while the VM runs.
let outcome = restored.execute()?;
```

`Kernel::restore` exposes the same handle through `restored.kernel.tunnel()`.
An embedder can supply an unused tunnel via `RestoreOptions::egress` with
the same policy. A conflicting lease is refused. Reapplying the same
lease with `Tunnel::up` is harmless. Selecting a different backend or
changing the allowlist discards pending outbound packets and resets the
external streams. Builds without the feature need a replacement backend
or an offline restore.

The embedder owns the packet transport, including any WebSocket, routing
and external NAT state. Keep those routes and the peer alive during the
move. Run only one copy of the VM on the link. A peer that has timed out
or moved past the saved TCP sequence numbers cannot be rewound. Packets
already handed to the transport and incomplete IP fragments are outside
the snapshot. UDP still allows loss in transit. Native host TCP sockets
still reset on restore. Protect snapshots as sensitive data and restore
only trusted files.

## Guest bridges and containers

The guest can create bridges and veth pairs through Linux route netlink.
A new network namespace starts with its own loopback. A process with
`CAP_NET_ADMIN` can attach one end of a veth to a bridge and move the
other into a namespace it administers, using a network namespace file
descriptor. `ip addr`, `ip route`, interface ioctls and the guest's
`/proc/net/dev` and `/proc/net/route` show the resulting configuration.
Link indices, addresses, routes and bridge membership survive snapshots
and in-place updates, along with queued connections and datagrams.

Connected IPv4 and IPv6 prefixes and explicit routes use longest-prefix
matching. Unicast TCP, UDP and ICMP echo reach live peers on the same
bridge or directly connected veth. Two bridges are isolated even if both
have gateways. A loopback bind stays inside that namespace. A wildcard
bind accepts traffic to its local addresses. Taking down a veth or
detaching its port disconnects the affected streams.

A route via a reachable gateway in the initial namespace enables outbound
masquerading through the VM's existing transport. A guest stream or UDP
endpoint gets its own backend socket, which supplies the outgoing address
and port and returns replies to the right namespace. The destination
guard, allowlist, live policy changes and `--no-network` apply to these
connections as well. Internal bridge traffic still works offline.

### Docker

Include `docker-proxy` in the guest alongside the daemon. Keep Docker's
default bridge and start the daemon with the following network options.

```sh
dockerd --iptables=false --ip6tables=false --ip-forward=false \
  --ip-masq=false --userland-proxy=true
```

These settings leave routing and masquerading to nixvm. Docker's guest
proxy handles `-p`. For example, `-p 127.0.0.1:8080:80` publishes a
container's port 80 on the **VM's** loopback port 8080. This does not
open a host socket. An explicit wildcard bind also accepts clients on
the VM's bridge addresses. Restrict the bind address for services that
should only be reachable from the initial namespace.

The implementation routes sockets at connection and datagram delivery
time. It does not provide raw Ethernet frames, an ARP daemon, spanning
tree, VLAN switching, arbitrary packet filters or guest iptables rules.
Use container IPs for peer traffic. UDP multicast stays in each
namespace. Run the offline integration check on a Linux x86-64 KVM host
with the [Docker test prerequisites](docker.md), `docker-proxy`, and
`cc` with static libc for the guest UDP echo helper.

```sh
scripts/docker-in-nixvm.sh alpine-minirootfs-3.20.10-x86_64.tar.gz --bridge
```
