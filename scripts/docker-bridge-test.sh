#!/bin/sh
# Sourced in the disposable Alpine guest by docker-in-nixvm.sh --bridge.
# No host port or network access is needed.
set -eu
test "$(cat /proc/sys/net/ipv4/ip_forward)" = 1
docker network create separate

# Both publishes are on the VM's own loopback. A container listener binds
# a wildcard, so both the guest and a peer should be able to reach it.
docker run -d --name listener --pull=never --read-only --tmpfs /tmp \
    --user 65534:65534 --cap-drop=ALL --security-opt no-new-privileges=true \
    -p 127.0.0.1:19000:18080 -p 127.0.0.1:19001:18081/udp \
    local:nixvm /bin/sh -ec '
        echo bridged >/tmp/reply
        /udp-echo serve &
        while :; do /bin/busybox nc -l -p 18080 </tmp/reply; done
    '
ip=$(docker inspect listener --format '{{.NetworkSettings.Networks.bridge.IPAddress}}')
gateway=$(docker inspect listener --format '{{.NetworkSettings.Networks.bridge.Gateway}}')
test -n "$ip" && test -n "$gateway"
test "$(nc -w 3 "$ip" 18080 </dev/null)" = bridged
test "$(nc -w 3 127.0.0.1 19000 </dev/null)" = bridged
/udp-echo

docker run --rm --pull=never --read-only --cap-drop=ALL local:nixvm /bin/sh -ec '
    /bin/busybox ip route | /bin/busybox grep -F "default via $2 dev eth0"
    /bin/busybox grep -q "eth0:" /proc/net/dev
    /bin/busybox grep -q "^eth0" /proc/net/route
    test "$(/bin/busybox nc -w 3 "$1" 18080 </dev/null)" = bridged
    if /bin/busybox nc -w 1 "$2" 19000 </dev/null; then exit 10; fi
' check "$ip" "$gateway"

# A separate bridge, including one with a valid gateway, cannot reach a
# service on the first. The old published port goes away on teardown.
docker run --rm --pull=never --network separate --cap-drop=ALL local:nixvm /bin/sh -ec '
    /bin/busybox ip route | /bin/busybox grep -F "default via "
    if /bin/busybox nc -w 1 "$1" 18080 </dev/null; then exit 11; fi
' check "$ip"
docker rm -f listener
docker network rm separate
if nc -w 1 127.0.0.1 19000 </dev/null; then exit 12; fi
if grep -q veth /proc/net/dev; then exit 13; fi
echo 'PASS Docker bridges, isolated veth peers, routes and published TCP/UDP ports'
