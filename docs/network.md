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

## Commands

| Request | Effect |
| --- | --- |
| `network` or `network status` | Show the current policy, host patterns, link and DNS servers. |
| `network none` | Disable external access. Local sockets, including guest loopback, remain available. |
| `network host` | Enable native host egress and remove any host-name allowlist. The built-in destination guard always applies. |
| `network allow [--by-address] NAME...` | Replace the entire allowlist and enable native egress. By default the checks match `nixvm run --allow-host`. |
| `network dns IP [IP [IP]]` | Replace the guest’s `/etc/resolv.conf` with one to three public or guest-loopback resolver addresses. |
| `network dns default` | Restore the sandbox’s default resolver file for the current policy. |
| `network link MTU CIDR [CIDR]` | Set the guest-visible `tun0` MTU and addresses, one per family. |
| `network link default` | Use the backend’s link settings again. |

The policy changes above replace the backend. A sandbox running with
an embedder’s backend reports `network custom`. Selecting `host` or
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
disallowed host still fails. The [destination guard](../src/kernel/egress.rs) keeps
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
egress becomes active. Only the initial network namespace gets egress.

## Snapshots and custom backends

A [snapshot](snapshot.md) carries the active policy, remembered addresses
for allowed names, resolver file and link override. A snapshot taken after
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
