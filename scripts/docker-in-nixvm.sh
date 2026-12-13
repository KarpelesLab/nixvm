#!/usr/bin/env bash
# Offline Docker integration test for Linux/x86-64. Only the guest runs
# Docker. Use the same Alpine minirootfs as the x86-64 CI job.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ( $# == 2 && ${2-} != --shell && ${2-} != --snapshot && ${2-} != --restart && ${2-} != --volumes && ${2-} != --bridge ) || $(uname -sm) != 'Linux x86_64' ]]; then
    echo "Usage on x86-64 Linux: $0 alpine-minirootfs-3.20.10-x86_64.tar.gz [--shell|--snapshot|--restart|--volumes|--bridge]" >&2
    exit 2
fi
nixvm=${NIXVM:-target/release/nixvm}
test -x "$nixvm" || { echo "Build nixvm first or set NIXVM to its path" >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
digest=0d44a414245f043ae56872a23762e6c9bee585da2cbe4aa81cbd0331eaf53223
cp -- "$1" "$work/alpine.tar.gz"
[[ $(sha256sum <"$work/alpine.tar.gz" | cut -d' ' -f1) == "$digest" ]] || { echo "Unexpected Alpine archive" >&2; exit 1; }
root=$work/root
mkdir "$root"
tar -C "$root" --no-same-owner -xzf "$work/alpine.tar.gz"
mkdir -p "$root"/{usr/local/bin,lib64}
# Copy only trusted installed executables and their dynamic libraries.
# Do not share /usr, /run, a host Docker configuration or a daemon socket.
tools=(docker dockerd containerd containerd-shim-runc-v2 runc)
image_files=(bin/busybox bin/sh lib/ld-musl-x86_64.so.1)
if [[ ${2-} == --restart && -n ${NIXVM_DOCKER_BENCHMARK:-} ]]; then
    cp -- "$NIXVM_DOCKER_BENCHMARK" "$root/update-load"
    image_files+=(update-load)
fi
if [[ ${2-} == --bridge ]]; then
    tools+=(docker-proxy)
    cc -static -O2 -Wall -Wextra "$(dirname "$0")/docker-bridge-udp.c" -o "$root/udp-echo"
    image_files+=(udp-echo)
    cp "$(dirname "$0")/docker-bridge-test.sh" "$root/bridge-test"
fi
for name in "${tools[@]}"; do
    exe=$(type -P "$name") || { echo "Missing $name" >&2; exit 1; }
    cp -L "$exe" "$root/usr/local/bin/$name"
    libs=$(LC_ALL=C ldd "$exe" 2>&1 || true)
    if [[ $libs == *'not found'* ]]; then echo "$libs" >&2; exit 1; fi
    while read -r path; do
        # runc re-execs with a clean environment. Its loader needs the
        # libraries in the default search path even without LD_LIBRARY_PATH.
        cp -L "$path" "$root/lib64/"
    done < <(awk '$2 == "=>" && $3 ~ /^\// {print $3} $1 ~ /^\// {print $1}' <<<"$libs")
done
tar -C "$root" -cf "$root/image.tar" "${image_files[@]}"

cat > "$root/test-docker" <<'GUEST'
set -eu
cd /
test ! -e /work
test ! -e /run/docker.sock
export DOCKER_HOST=unix:///run/docker.sock
if [ "${PERSIST_VOLUMES:-}" = 1 ]; then
    # dockerd would otherwise bind only its data root over itself,
    # hiding the volume mount underneath. Keep the whole subtree.
    mount --rbind /var/lib/docker /var/lib/docker
    mount --make-shared /var/lib/docker
fi
bridge=--bridge=none
proxy=false
if [ "${1:-}" = --bridge ]; then
    bridge=
    proxy=true
fi
dockerd --host="$DOCKER_HOST" --storage-driver="$STORAGE_DRIVER" --feature containerd-snapshotter=false \
    --iptables=false --ip6tables=false $bridge --ip-masq=false --ip-forward=false \
    --userland-proxy="$proxy" --exec-opt native.cgroupdriver=cgroupfs >/tmp/daemon.log 2>&1 &
server=$!
finish() {
    result=$?
    if [ "$result" -ne 0 ]; then tail -35 /tmp/daemon.log >&2; fi
    kill "$server" 2>/dev/null || :
    exit "$result"
}
trap finish EXIT
until grep -q 'API listen on' /tmp/daemon.log 2>/dev/null; do kill -0 "$server"; sleep 1; done
docker version --format 'Docker Engine {{.Server.Version}}'
driver=$(docker info --format '{{.Driver}}')
echo "Storage driver $driver"
test "$driver" = "$STORAGE_DRIVER"
docker import /image.tar local:nixvm
if [ "${1:-}" = --bridge ]; then
    . /bridge-test
    exit
fi
if [ "${1:-}" = --shell ]; then
    echo 'Guest shell. Try docker run --rm --network=none --pull=never --read-only --cap-drop=ALL --security-opt no-new-privileges=true local:nixvm /bin/busybox id'
    /bin/sh
    exit
fi
if [ "${1:-}" = --write-volume ]; then
    docker volume create --label boot=first persistent
    docker run --rm --network=none --pull=never --cap-drop=ALL \
        --security-opt no-new-privileges=true --mount type=volume,src=persistent,dst=/data \
        local:nixvm /bin/sh -ec '
            echo disposable >/scratch
            /bin/busybox rm /bin/sh
            test ! -e /bin/sh
            /bin/busybox dd if=/dev/zero of=/data/blob bs=64k count=48
            echo "first boot" >>/data/blob
        '
    exit
fi
if [ "${1:-}" = --read-volume ]; then
    test "$(docker volume inspect --format '{{.Labels.boot}}' persistent)" = first
    docker run --rm --network=none --pull=never --cap-drop=ALL --read-only \
        --security-opt no-new-privileges=true --mount type=volume,src=persistent,dst=/data,readonly \
        local:nixvm /bin/sh -ec '
            test ! -e /scratch
            test "$(/bin/busybox wc -c </data/blob)" = 3145739
            test "$(/bin/busybox tail -c 11 /data/blob)" = "first boot"
            if (echo broken >>/data/blob) 2>/dev/null; then exit 20; fi
        '
    echo 'PASS Docker volume across two VM boots'
    exit
fi
echo outer >/private-marker
echo outer >/tmp/private-marker
for ns in pid net mnt ipc uts; do readlink "/proc/self/ns/$ns" >"/tmp/$ns"; done
# All mount sources are inside the guest, including the nested mount.
mkdir -p /tmp/guest-bind/nested
mount -t tmpfs tmpfs /tmp/guest-bind/nested
docker volume create offline
result=0
docker run --rm --name inner --hostname inner --network=none --pull=never \
    --read-only --tmpfs /tmp --cap-drop=ALL \
    --mount type=volume,src=offline,dst=/data \
    --mount type=bind,src=/tmp/guest-bind,dst=/guest \
    --pids-limit=32 --memory=128m --security-opt no-new-privileges=true \
    local:nixvm /bin/sh -ec '
        test "$$" -eq 1
        test "$(/bin/busybox hostname)" = inner
        test ! -e /private-marker
        test ! -e /tmp/private-marker
        test ! -e /run/docker.sock
        test ! -e /work
        /bin/busybox grep -Eq "^Seccomp:[[:space:]]+2$" /proc/self/status
        /bin/busybox grep -Eq "^CapEff:[[:space:]]+0+$" /proc/self/status
        /bin/busybox grep -Eq "^NoNewPrivs:[[:space:]]+1$" /proc/self/status
        test "$(/bin/busybox cat /sys/fs/cgroup/pids.max)" = 32
        test "$(/bin/busybox cat /sys/fs/cgroup/memory.max)" = 134217728
        if (echo 64 >/sys/fs/cgroup/pids.max) 2>/dev/null; then exit 11; fi
        if /bin/busybox mount -t tmpfs tmpfs /tmp 2>/dev/null; then exit 12; fi
        if (echo x >/test-write) 2>/dev/null; then exit 13; fi
        umask 000
        echo persisted >/data/marker
        echo nested >/guest/nested/marker
        /bin/busybox chmod 666 /data/marker /guest/nested/marker
        for ns in pid net mnt ipc uts; do /bin/busybox readlink "/proc/self/ns/$ns"; done
        echo inside >/tmp/private-marker
        echo "nested stderr" >&2
        exit 37
    ' >/tmp/inner.out 2>/tmp/inner.err || result=$?
cat /tmp/inner.out
cat /tmp/inner.err >&2
test "$result" = 37
grep -qx 'nested stderr' /tmp/inner.err
for ns in pid net mnt ipc uts; do
    grep -q "^$ns:" /tmp/inner.out
    if grep -Fqx "$(cat "/tmp/$ns")" /tmp/inner.out; then exit 1; fi
done
test "$(cat /tmp/private-marker)" = outer
test "$(cat /tmp/guest-bind/nested/marker)" = nested

# Start two siblings concurrently. Each exec must join the right container
# even while another runc is looking up its own /proc/thread-self/fd paths.
start_container() {
    docker run -d --name "$1" --hostname "$1" --network=none --pull=never \
        --read-only --tmpfs /tmp --user 65534:65534 --cap-drop=ALL \
        --mount type=volume,src=offline,dst=/data,readonly \
        --mount type=bind,src=/tmp/guest-bind,dst=/guest,readonly \
        --security-opt no-new-privileges=true --pids-limit=32 --memory=128m \
        local:nixvm /bin/sh -ec '
            echo "$1" >/tmp/reply
            while :; do /bin/busybox nc -l -s 127.0.0.1 -p 18080 </tmp/reply; done
        ' start "$1"
}
check_container() {
    docker exec "$1" /bin/sh -ec '
        test "$(/bin/busybox hostname)" = "$1"
        test "$(/bin/busybox id -u)" = 65534
        test "$(/bin/busybox id -g)" = 65534
        test "$$" -gt 1
        test ! -e /private-marker
        test ! -e /run/docker.sock
        test ! -e /tmp/private-marker
        echo "$1" >/tmp/private-marker
        test "$(/bin/busybox cat /data/marker)" = persisted
        test "$(/bin/busybox cat /guest/nested/marker)" = nested
        for path in /data/marker /guest/nested/marker; do
            if (echo overwrite >"$path") 2>/dev/null; then exit 14; fi
        done
        if /bin/busybox ip link set lo down 2>/dev/null; then exit 15; fi
        test "$(/bin/busybox nc -w 5 127.0.0.1 18080 </dev/null)" = "$1"
        /bin/busybox grep -Eq "^Seccomp:[[:space:]]+2$" /proc/self/status
        /bin/busybox grep -Eq "^CapEff:[[:space:]]+0+$" /proc/self/status
        /bin/busybox grep -Eq "^NoNewPrivs:[[:space:]]+1$" /proc/self/status
        test "$(/bin/busybox cat /sys/fs/cgroup/pids.max)" = 32
        for ns in pid net mnt ipc uts; do
            ours=$(/bin/busybox readlink "/proc/self/ns/$ns")
            test "$ours" = "$(/bin/busybox readlink "/proc/1/ns/$ns")"
            echo "$ours"
        done
    ' check "$1" >"/tmp/$1.out"
}
start_container left & first=$!
start_container right & second=$!
wait "$first"
wait "$second"
echo 'Checking concurrent Docker containers'
check_container left & first=$!
check_container right & second=$!
wait "$first"
wait "$second"
for ns in pid net mnt ipc uts; do
    a=$(grep "^$ns:" /tmp/left.out)
    b=$(grep "^$ns:" /tmp/right.out)
    outer=$(cat "/tmp/$ns")
    test "$a" != "$b"
    test "$a" != "$outer"
    test "$b" != "$outer"
done
if nc -w 2 127.0.0.1 18080 </dev/null 2>/dev/null; then exit 16; fi
if [ "${1:-}" = --snapshot ]; then
    # Stop with two live listeners, one frozen in its own cgroup.
    docker update --pids-limit=20 --memory=96m --cpus=0.5 right
    docker pause right
    cg=/sys/fs/cgroup/docker/$(docker inspect --format '{{.Id}}' right)
    grep -qx 'frozen 1' "$cg/cgroup.events"
    pids=$(docker inspect --format '{{.State.Pid}}' left right)
    if [ -x /update-load ]; then
        docker run --rm -i --network=none --pull=never --read-only --tmpfs /tmp \
            --user 65534:65534 --cap-drop=ALL --security-opt no-new-privileges=true \
            local:nixvm /update-load "$BENCH_MIB"
    fi
    echo 'Ready to snapshot Docker'
    read -r token
    test "$token" = restored
    test "$pids" = "$(docker inspect --format '{{.State.Pid}}' left right)"
    test "$(docker inspect --format '{{.State.Paused}}' right)" = true
    grep -qx 'frozen 1' "$cg/cgroup.events"
    docker unpause right
    grep -qx 'frozen 0' "$cg/cgroup.events"
    docker exec right /bin/sh -ec '
        test "$(/bin/busybox cat /sys/fs/cgroup/pids.max)" = 20
        test "$(/bin/busybox cat /sys/fs/cgroup/memory.max)" = 100663296
        test "$(/bin/busybox cat /sys/fs/cgroup/cpu.max)" = "50000 100000"
        test "$(/bin/busybox nc -w 5 127.0.0.1 18080 </dev/null)" = right
    '
    docker update --pids-limit=32 right
    echo 'Resumed Docker containers'
fi
# Join just the network of one sibling. Its listener must be reachable,
# and its temporary files must still belong to its own mount namespace.
docker run --rm --network=container:left --pull=never --read-only \
    --tmpfs /tmp --user 65534:65534 --cap-drop=ALL \
    --security-opt no-new-privileges=true --pids-limit=32 --memory=128m \
    local:nixvm /bin/sh -ec '
        test "$(/bin/busybox readlink /proc/self/ns/net)" = "$1"
        test ! -e /tmp/reply
        test "$(/bin/busybox nc -w 5 127.0.0.1 18080 </dev/null)" = left
    ' check "$(grep '^net:' /tmp/left.out)"
for name in left right; do
    docker exec "$name" /bin/sh -ec '
        test "$(/bin/busybox cat /tmp/private-marker)" = "$1"
        test "$(/bin/busybox cat /data/marker)" = persisted
        if (echo overwrite >/guest/nested/marker) 2>/dev/null; then exit 17; fi
        /bin/busybox grep -Eq "^Seccomp:[[:space:]]+2$" /proc/self/status
        /bin/busybox grep -Eq "^CapEff:[[:space:]]+0+$" /proc/self/status
        test "$(/bin/busybox cat /sys/fs/cgroup/pids.max)" = 32
    ' check "$name"
done
test "$(cat /tmp/private-marker)" = outer
docker stop -t 1 left right
docker rm left right
docker volume rm offline
umount /tmp/guest-bind/nested
left=$(docker ps --all --quiet)
test -z "$left"
echo 'PASS Docker inside nixvm'
GUEST

# Disable ambient GPU passthrough even if the caller uses it in other VMs.
unset NIXVM_NVIDIA NIXVM_GPU
cpus=${NIXVM_DOCKER_CPUS:-2}
memory=${NIXVM_DOCKER_MEMORY:-3G}
restarts=${NIXVM_DOCKER_RESTARTS:-1}
driver=${NIXVM_DOCKER_DRIVER:-overlay2}
if [[ $driver != overlay2 && $driver != vfs ]]; then
    echo 'NIXVM_DOCKER_DRIVER must be overlay2 or vfs' >&2
    exit 2
fi
if [[ ${2-} == --restart && ! $restarts =~ ^[1-9][0-9]*$ ]]; then
    echo 'NIXVM_DOCKER_RESTARTS must be a positive integer' >&2
    exit 2
fi
# A timeout during a restart must also stop the replacement process.
timeout_opts=(--foreground)
if [[ ${2-} == --restart ]]; then timeout_opts=(); fi
vm=(timeout "${timeout_opts[@]}" -k 5 "${NIXVM_DOCKER_TIMEOUT:-240}" "$nixvm")
run=(run --no-workdir --no-network --root "$root" --mem "$memory" --cpus "$cpus" --env LD_LIBRARY_PATH=/lib64)
run+=(--env "STORAGE_DRIVER=$driver")
if [[ ${2-} == --restart && -n ${NIXVM_DOCKER_BENCHMARK:-} ]]; then
    run+=(--env "BENCH_MIB=${NIXVM_BENCH_MIB:-64}")
fi
if [[ ${2-} == --volumes ]]; then
    mkdir -p "$root/var/lib/docker/volumes"
    run+=(--env PERSIST_VOLUMES=1 --qcow2 "$work/volumes.qcow2:/var/lib/docker/volumes:128M")
    "${vm[@]}" "${run[@]}" -- /bin/sh /test-docker --write-volume
    "${vm[@]}" "${run[@]}" -- /bin/sh /test-docker --read-volume
    exit
fi
if [[ ${2-} == --shell && -n ${NIXVM_DOCKER_VOLUMES:-} ]]; then
    mkdir -p "$root/var/lib/docker/volumes"
    run+=(--env PERSIST_VOLUMES=1 --qcow2 "$NIXVM_DOCKER_VOLUMES:/var/lib/docker/volumes:${NIXVM_DOCKER_VOLUME_MAX:-8G}")
fi
if [[ ${2-} != --snapshot && ${2-} != --restart ]]; then
    "${vm[@]}" "${run[@]}" -- /bin/sh /test-docker "${@:2}"
    exit
fi

# Give the source a blocking stdin and keep the root available until
# restore finishes. On failure stop the process before removing its files.
sock=$work/control
mkfifo "$work/input"
exec 3<>"$work/input"
: >"$work/source.log"
"${vm[@]}" "${run[@]}" --control "$sock" -- /bin/sh /test-docker --snapshot \
    <&3 >"$work/source.log" &
runner=$!
finish_source() {
    kill "$runner" 2>/dev/null || :
    wait "$runner" || :
    cat "$work/source.log"
    rm -rf -- "$work"
}
trap finish_source EXIT
if [[ -x "$root/update-load" ]]; then
    python3 "$(dirname "$0")/benchmark-updates.py" --iterations "$restarts" \
        --attached "$sock" "$work/input" "$work/source.log"
    restarts=0
fi
until grep -qx 'Ready to snapshot Docker' "$work/source.log"; do
    kill -0 "$runner" 2>/dev/null || exit 1
    sleep 0.1
done
if [[ $2 == --restart ]]; then
    # The new process inherits the guest's stdin. The original invocation
    # stays in the foreground and reports the final guest exit status.
    for ((i=0; i<restarts; i++)); do
        "${vm[@]}" update --control "$sock" --restart
    done
    echo restored >&3
else
    "${vm[@]}" snapshot take --stop --control "$sock" "$work/docker.nxs"
fi
wait "$runner"
trap 'rm -rf -- "$work"' EXIT
exec 3>&-
if [[ -x "$root/update-load" ]]; then cat "$work/source.log" >&2; else cat "$work/source.log"; fi
if [[ $2 == --snapshot ]]; then
    "${vm[@]}" restore --no-network "$work/docker.nxs" <<<restored
fi
