# Sockets as a program on a real macOS userland makes them (python3 from
# the Command Line Tools): TCP, UDP and Unix sockets, a descriptor passed
# in a control message, poll and kqueue. One line per part, compared by
# tests/darwin.rs (a_macos_root_runs_socket_tools).
import socket, os, array, select, threading
def tcp():
    s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0)); s.listen(5)
    def serve():
        c, a = s.accept(); d = c.recv(100); c.sendall(d.upper()); c.close()
    t = threading.Thread(target=serve); t.start()
    c = socket.create_connection(s.getsockname(), timeout=30)
    c.sendall(b"tcp hello"); r = c.recv(100); t.join()
    print("tcp", r, c.getpeername()[0], c.recv(10))
def udp():
    a = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); a.bind(("127.0.0.1", 0))
    b = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    b.sendto(b"udp hello", a.getsockname())
    r, _, _ = select.select([a], [], [], 30)
    d, frm = a.recvfrom(100); a.sendto(d[::-1], frm)
    print("udp", d, b.recvfrom(100)[0], frm[0])
    a6 = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM); a6.bind(("::1", 0))
    b6 = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM); b6.sendto(b"six", a6.getsockname()[:2])
    print("udp6", a6.recvfrom(10)[0])
def unix():
    p = "/tmp/py.sock"
    try: os.unlink(p)
    except OSError: pass
    s = socket.socket(socket.AF_UNIX); s.bind(p); s.listen(1)
    c = socket.socket(socket.AF_UNIX); c.connect(p); d, _ = s.accept()
    r, w = os.pipe()
    c.sendmsg([b"fd"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [w]))])
    msg, anc, flags, _ = d.recvmsg(10, socket.CMSG_LEN(4))
    fds = array.array("i"); fds.frombytes(anc[0][2][:4])
    os.write(fds[0], b"through"); print("unix", msg, anc[0][0] == socket.SOL_SOCKET, anc[0][1] == socket.SCM_RIGHTS, os.read(r, 10), c.getpeername(), s.getsockname())
    x, y = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM); x.send(b"dg"); print("pair", y.recv(5))
    os.unlink(p)
def poll():
    a, b = socket.socketpair(); p = select.poll(); p.register(b, select.POLLIN); a.send(b"x")
    kq = select.kqueue(); ev = kq.control([select.kevent(b, select.KQ_FILTER_READ, select.KQ_EV_ADD)], 1, 30)
    print("poll", p.poll(30000)[0][1] & select.POLLIN, ev[0].data, socket.gethostname() != "", socket.gethostbyname("localhost"))
for f in (tcp, udp, unix, poll):
    try: f()
    except Exception as e: print(f.__name__, "ERR", repr(e))
