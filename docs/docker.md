# Docker inside nixvm

Run a real Docker daemon, containerd, runc and the Docker CLI inside a
disposable Linux guest. The example works offline with a small local image.
For a single image without a daemon, see
[Run Docker images](../README.md#run-docker-images).

## Try it on x86-64 Linux

Use a regular host account. Install Bash, GNU tar, coreutils, `ldd`, and
trusted copies of `docker`, `dockerd`, `containerd`, `containerd-shim-runc-v2`
and `runc` on your PATH. The host Docker service can stay stopped. The
[script](../scripts/docker-in-nixvm.sh) copies these executables and their
shared libraries into a temporary Alpine root. It verifies the same Alpine
archive checksum as CI. Only the initial build and download need internet.

```sh
cargo build --locked --release --bin nixvm
archive=alpine-minirootfs-3.20.10-x86_64.tar.gz
curl -fLO "https://dl-cdn.alpinelinux.org/alpine/v3.20/releases/x86_64/$archive"
scripts/docker-in-nixvm.sh "$archive"
```

Look for `PASS Docker inside nixvm`. To open a shell in a fresh VM with the
daemon running and the image already imported, run this on the host.

```sh
NIXVM_DOCKER_TIMEOUT=900 scripts/docker-in-nixvm.sh "$archive" --shell
```

Run these commands **in the guest shell**. By default, exiting the shell
discards the VM, including its containers and Docker data.

```sh
docker version
docker run --rm --network=none --pull=never --read-only --tmpfs /tmp \
  --user 65534:65534 --cap-drop=ALL --security-opt no-new-privileges=true \
  --pids-limit=32 --memory=128m local:nixvm /bin/sh -c '
    echo "PID $$"
    /bin/busybox id
    /bin/busybox cat /sys/fs/cgroup/pids.max
  '
docker ps -a
```

To start a second container and run a command in it, stay in the guest
shell. Both examples use a numeric user because the image has no passwd
file.

```sh
docker run -d --name example --network=none --pull=never --read-only \
  --tmpfs /tmp --user 65534:65534 --cap-drop=ALL \
  --security-opt no-new-privileges=true --pids-limit=32 --memory=128m \
  local:nixvm /bin/busybox sleep 60
docker exec example /bin/busybox id
docker stop -t 1 example
docker rm example
exit
```

The image contains only the BusyBox executable, the `/bin/sh` link and its
loader. Call other applets with `/bin/busybox NAME`. Set `NIXVM` to select
another nixvm binary or
`NIXVM_DOCKER_TIMEOUT` for the host time limit per nixvm invocation in
seconds (default 240, including shell time). The guest gets 3 GiB of RAM
and two vCPUs. To exercise more CPUs, run
`NIXVM_DOCKER_CPUS=4 scripts/docker-in-nixvm.sh "$archive"`.
Set `NIXVM_DOCKER_MEMORY` to change the RAM size, for example `1G`.
The guest tools use their normal Go scheduling and preemption settings.

## Connect containers over a bridge

Run the [bridge test](network.md#guest-bridges-and-containers) with
`docker-proxy` on the host PATH and a C compiler with static libraries.
The test runs the proxy inside the VM. Two containers on the default
bridge can exchange traffic. A container on a separate bridge cannot
reach the first bridge directly. The test also publishes TCP and UDP
ports on guest loopback and checks that they disappear at teardown.

```sh
scripts/docker-in-nixvm.sh "$archive" --bridge
```

## Keep named Docker volumes across boots

Build with `fstool` and put the disk in a private host directory. Run the
same command on the host each time you want to start a new Docker VM with
the saved volumes.

```sh
cargo build --locked --release --features fstool --bin nixvm
mkdir -p -m 700 "$HOME/.local/state/nixvm"
export NIXVM_DOCKER_VOLUMES="$HOME/.local/state/nixvm/volumes.qcow2"
scripts/docker-in-nixvm.sh "$archive" --shell
```

In the first guest shell create and populate a volume.

```sh
docker volume create notes
docker run --rm --network=none --pull=never --cap-drop=ALL \
  --mount type=volume,src=notes,dst=/data local:nixvm \
  /bin/sh -c 'echo saved > /data/note'
exit
```

Start the shell again with the same host environment. Inside it, read the
data with a new container.

```sh
docker run --rm --network=none --pull=never --cap-drop=ALL \
  --mount type=volume,src=notes,dst=/data,readonly local:nixvm \
  /bin/busybox cat /data/note
exit
```

Only `/var/lib/docker/volumes` persists, including the volume metadata.
Images, container filesystems and the daemon configuration start fresh.
The script mounts [auto-growing ext4 on qcow2](qcow2.md) and makes
`/var/lib/docker` a shared recursive bind before starting the daemon so
Docker keeps the volume submount visible. `NIXVM_DOCKER_VOLUME_MAX` sets
the virtual disk cap, default `8G`. Use the same cap on subsequent boots.
Stop writers before exiting and use one VM per disk.

For an automated test, run `scripts/docker-in-nixvm.sh "$archive" --volumes`.
It uses a separate temporary disk, writes a labeled volume, then checks
its label, contents and read-only bind in a second VM. It removes the
temporary disk at the end.

## Save and resume a live Docker daemon

Run the same offline test with a whole-VM checkpoint in the middle.

```sh
NIXVM_DOCKER_CPUS=4 scripts/docker-in-nixvm.sh "$archive" --snapshot
```

The script updates one container's PID, memory and CPU limits, pauses it,
then uses [the control socket](control.md) to save and stop the VM. A new
nixvm process restores Docker, containerd, the shims and both containers.
The test checks the guest PIDs and frozen state, unpauses the container,
verifies the new limits and contacts the original loopback listeners.
Look for `Resumed Docker containers` followed by `PASS Docker inside nixvm`.

To exercise the [live update protocol](control.md#update-a-running-vm)
with the same containers and checks, run

```sh
NIXVM_DOCKER_CPUS=4 scripts/docker-in-nixvm.sh "$archive" --restart
```

This starts another copy of the current binary, transfers the VM over a
private socket and sends the continuation message through the guest's
original stdin. It requires no download and leaves the executable unchanged.
Set `NIXVM_DOCKER_RESTARTS=3` to repeat the transfer three times.
Each restart prints the controller's reply. Eligible tmpfs files and
writable in-memory overlay layers share a sparse backing descriptor across
processes. The update sends page locations instead of file contents for
those files. Ordinary snapshots still include the file data.

The [update benchmark](update-benchmark.md) runs the same checks with
another container actively exchanging TCP data throughout the updates.

Both tests exercise nixvm snapshots independently of Docker's checkpoint
API. The script keeps the same temporary Alpine root for both processes
and cleans up the root and any snapshot at the end. For a durable snapshot keep its
[referenced filesystems](snapshot.md) available. Protect the snapshot
and control socket as carefully as the running daemon.

## Isolation and verification

* The guest uses `--no-workdir --no-network`. Only the prepared root is
  supplied, with a disposable writable layer. The script disables ambient
  GPU passthrough. It never shares the host daemon socket or Docker config.
* The daemon listens on a guest Unix socket. Treat access to it as
  administrative access to the VM. Keep the socket out of inner containers
  and keep secrets out of the guest. See [Docker Engine security](https://docs.docker.com/engine/security/).
* The daemon uses [overlay2](https://docs.docker.com/engine/storage/drivers/overlayfs-driver/)
  with the containerd image store disabled and the cgroupfs driver.
  Set `NIXVM_DOCKER_DRIVER=vfs` to select the original VFS driver.
  The standard test disables Docker bridge and firewall setup. Two containers use
  [none networking](https://docs.docker.com/engine/network/drivers/none/)
  and listen on the same loopback port. Each receives its own response.
  The outer guest cannot connect. A third container explicitly joins the
  first one's network with `--network=container:left` and can connect
  while keeping its own private files.
* The smoke test checks PID 1, a private hostname, separate PID, mount, IPC,
  network and UTS namespace identifiers, and isolation of files and the
  daemon socket. It checks seccomp filter mode, no new privileges, zero
  effective capabilities, and the memory and process limits. Writes to the
  root filesystem and the process limit must fail, as must a new mount.
  It also checks stderr, exit code 37 and automatic container removal.
* The test then starts two containers concurrently. It uses `docker exec`
  as UID and GID 65534 and checks that each command joins its own PID 1's
  namespaces, with the expected hostname, privileges and process limit.
  Each container writes the same path on its private tmpfs. A second
  command reads it back before the test stops and removes both containers.
* A named volume and a guest bind mount retain data written by the first
  container. The next containers mount them read-only and check that writes
  fail, including on a nested tmpfs. The test removes the volume at the
  end. Guest `mount_setattr` supports read-only and propagation changes,
  including recursive changes. Other mount attributes are rejected.
* nixvm recognizes the cgroup device rules produced by runc as a bounded
  list of comparisons. It enforces those rules on guest devices. It never
  executes the supplied program or submits it to the host kernel. Each
  cgroup supports one immutable policy, subject to all its ancestors.
  Snapshots preserve the policies, open program descriptors, namespace
  handles and namespace bind mounts. Older readers that cannot enforce
  the saved device policies refuse to restore the VM.

## Scope

The concurrent test, including live snapshot and restore, passed with
Docker Engine 29.5.2, containerd 2.3.2 and runc 1.4.3 on x86-64 KVM
with one, two, four and eight vCPUs and on the x86-64 interpreter with
two and four vCPUs.

Guest overlay mounts support ordered lower directories and an optional
writable upper with a separate work directory on the same filesystem.
Use ordinary guest tmpfs, a writable guest root with an in-memory upper,
or a qcow2 disk for the layers. Nested guest overlay mounts, rootless
mounts, host passthrough layers, escaped layer paths and advanced
overlayfs options are unsupported. Whiteouts use reserved
`.nixvm-overlay.*` markers inside the layer. Keep the layer directories
private to this daemon and unchanged while mounted.

Docker may warn that swap limits are unavailable or IPv4 forwarding is
disabled. The test checks the memory limit independently. The bridge
test exercises routing and port publishing entirely within the VM.
Other runtime versions, architectures, rootless Docker and image builds
are outside this test.

Use one disposable VM per trust domain and keep host resource limits in
place. This is experimental compatibility coverage. It does not establish
that mutually hostile workloads can safely share a VM. Avoid privileged
containers, host devices, host bind mounts and external daemon access.
