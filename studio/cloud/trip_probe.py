"""What one request to a studio costs on the way there and back, split into the network and the rest.

    python3 studio/cloud/trip_probe.py https://<studio address>[:port] [--n 15] [--path /_kg/login?signed-in]

It times five TCP connects (the network round trip), one TLS handshake, one first GET, which wakes a stopped studio
and so is reported on its own, then --n GETs of --path on the same kept-alive connection, and prints each median
with its spread. Every GET must answer 2xx, so an error page is never timed as the path. The default path is the front door's own sign-in check, which
needs no sign-in and which the door answers in well under a millisecond, so what a GET costs beyond the round trip
is the hosting's: on Modal, its ingress and the way on to the container. docs/perf/EDIT_LOOP.md section 16 has
the numbers it gave and what they mean for the edit loop."""
import argparse
import http.client
import socket
import ssl
import statistics
import time
from urllib.parse import urlsplit


def ms_since(t: float) -> float:
    return (time.perf_counter() - t) * 1000


def spread(xs: list) -> str:
    q = statistics.quantiles(xs, n=4) if len(xs) > 3 else [min(xs), max(xs)]
    return f"median {statistics.median(xs):.0f} ms (quartiles {q[0]:.0f} to {q[-1]:.0f}, {min(xs):.0f} to {max(xs):.0f})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("url")
    ap.add_argument("--n", type=int, default=15, help="GETs on the kept-alive connection")
    ap.add_argument("--path", default="/_kg/login?signed-in")
    a = ap.parse_args()
    url = urlsplit(a.url if "//" in a.url else "https://" + a.url)
    if url.scheme != "https":
        raise SystemExit(f"{a.url}: the probe times a TLS studio, so give an https:// address")
    host, port = url.hostname, url.port or 443
    ip = socket.gethostbyname(host)

    connects = []
    for _ in range(5):
        t = time.perf_counter()
        socket.create_connection((ip, port), timeout=10).close()
        connects.append(ms_since(t))
    raw = socket.create_connection((ip, port), timeout=10)
    raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    t = time.perf_counter()
    conn = http.client.HTTPSConnection(host, port, timeout=30)
    conn.sock = ssl.create_default_context().wrap_socket(raw, server_hostname=host)
    handshake = ms_since(t)

    def get() -> float:
        t = time.perf_counter()
        conn.request("GET", a.path, headers={"Accept": "application/json"})
        reply = conn.getresponse()
        reply.read()
        if not 200 <= reply.status < 300:
            # an error page or a redirect is answered by something else than the path asked for
            raise SystemExit(f"GET {a.path} answered status {reply.status} {reply.reason}: nothing here times "
                             "the request asked for, so pick a --path the studio answers with 2xx")
        if reply.will_close:
            raise SystemExit(f"the server closed the connection after a GET (status {reply.status}): "
                             "nothing here measures a kept-alive request")
        return ms_since(t)

    first = get()
    gets = [get() for _ in range(a.n)]
    rtt, get = statistics.median(connects), statistics.median(gets)
    print(f"{host} ({ip})")
    print(f"network round trip (TCP connect): {spread(connects)}")
    print(f"TLS handshake: {handshake:.0f} ms")
    print(f"first GET {a.path} (includes the start of a stopped studio): {first:.0f} ms")
    print(f"GET {a.path} on a kept-alive connection, n={a.n}: {spread(gets)}")
    print(f"beyond the network round trip, each request costs about {get - rtt:.0f} ms")


if __name__ == "__main__":
    main()
