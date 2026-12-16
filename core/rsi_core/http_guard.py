"""Standard-library HTTP parsing, constant-time comparison, and SSRF validation helpers.

Shared across KernelScope, the ISA viewer, and frontdoor services so digit checks, header
validation, constant-time prefix/token matching, and outbound URL/IP checks behave uniformly.
"""
from __future__ import annotations

import hmac
import ipaddress
import socket
import urllib.parse
from typing import Iterable, List, Optional, Tuple

#: Security-sensitive headers that must never appear multiple times.
SINGLE_VALUE_SECURITY_HEADERS = frozenset({
    "host",
    "origin",
    "authorization",
    "content-type",
    "content-length",
    "transfer-encoding",
    "x-kscope-share",
    "x-kscope-actor",
    "x-kscope-actor-sig",
    "x-kscope-actor-ts",
    "x-kscope-visitor",
    "x-kscope-visitor-sig",
    "x-kscope-visitor-ts",
    "x-kscope-seen",
    "x-kscope-seen-sig",
    "x-kscope-page-person",
    "x-kg-csrf",
    "x-kg-claim-pair",
})


def is_ascii_digits(value: str) -> bool:
    """Return True when ``value`` is one or more ASCII decimal digits."""
    return bool(value) and value.isascii() and value.isdigit()


def const_eq_str(a: str, b: str) -> bool:
    """Compare two strings in constant time over UTF-8 bytes."""
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


def prefix_match(path: str, prefix: str) -> bool:
    """Check in constant time whether ``path`` starts with ``/<prefix>`` at a segment boundary."""
    if not prefix or not path.startswith("/"):
        return False
    seg = path.split("?", 1)[0]
    n = len(prefix)
    # Compare fixed-width slices unconditionally so prefix mismatches do not short-circuit.
    got = seg[1 : 1 + n]
    same = hmac.compare_digest(got.encode("utf-8"), prefix.encode("utf-8"))
    boundary = len(seg) == 1 + n or (len(seg) > 1 + n and seg[1 + n] == "/")
    return bool(same and boundary)


def has_repeated_slashes(path: str) -> bool:
    """Return True when the request path (before any query string) contains ``//``."""
    return "//" in path.split("?", 1)[0]


def duplicate_security_header(
    raw_items: Iterable[Tuple[str, str]],
    *,
    extra_single: frozenset[str] = frozenset(),
) -> Optional[str]:
    """Return the first lowercase security header name seen more than once, else None."""
    watch = SINGLE_VALUE_SECURITY_HEADERS | extra_single
    seen: set[str] = set()
    for name, _value in raw_items:
        low = name.lower()
        if low in watch:
            if low in seen:
                return low
            seen.add(low)
    return None


def filter_forward_headers(
    raw_items: Iterable[Tuple[str, str]],
    drop_lower: frozenset[str],
) -> List[Tuple[str, str]]:
    """Return non-dropped headers in order without collapsing distinct case variants."""
    return [(k, v) for k, v in raw_items if k.lower() not in drop_lower]


def is_non_public_ip(ip: str | ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if an IP address is loopback, private, link-local, unspecified, reserved, or multicast."""
    addr = ipaddress.ip_address(ip) if isinstance(ip, str) else ip
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return bool(
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_unspecified
        or addr.is_reserved
        or addr.is_multicast
        or not addr.is_global
    )


def validate_outbound_url(
    url: str,
    *,
    allow_private: bool = False,
    resolve_dns: bool = False,
) -> str:
    """Validate an outbound HTTP(S) URL against embedded credentials and non-public IP targets."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("empty URL")
    if any(ch in url for ch in ("\r", "\n", "\x00")):
        raise ValueError("control character in URL")
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URL credentials are not allowed")
    host = parsed.hostname
    if not host:
        raise ValueError("URL missing host")
    if any(ch.isspace() for ch in host):
        raise ValueError(f"whitespace in URL host: {host!r}")
    # Strip IPv6 zone identifier before parsing.
    bare_host = host.split("%", 1)[0]
    try:
        ip = ipaddress.ip_address(bare_host)
    except ValueError:
        ip = None
    if ip is None:
        # the resolver also takes short and numeric IPv4 forms (127.1, 2130706433, 0x7f.1), so read them as one
        try:
            ip = ipaddress.ip_address(socket.inet_aton(bare_host))
        except OSError:
            ip = None
    if ip is not None:
        if not allow_private and is_non_public_ip(ip):
            raise ValueError(f"blocked non-public IP address: {host}")
        return url
    low_host = host.lower().rstrip(".")
    if not allow_private and (low_host == "localhost" or low_host.endswith(".localhost")):
        raise ValueError(f"blocked localhost target: {host}")
    if resolve_dns and not allow_private:
        port = parsed.port or (443 if scheme == "https" else 80)
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ValueError(f"cannot resolve host {host!r}: {exc}") from exc
        if not infos:
            raise ValueError(f"host {host!r} resolved to no addresses")
        for _fam, _type, _proto, _canon, sockaddr in infos:
            if is_non_public_ip(sockaddr[0].split("%", 1)[0]):
                raise ValueError(f"blocked resolved non-public IP for host {host}")
    return url
