"""The door's tags for people who are likely the same person.

The door is the only process that sees a client's address and cookies. For a person's request it
sends the serve two tags instead: the client's network and a random browser id, each an HMAC
under a key only the door holds (``seen.key`` beside people.json), so the serve can never turn a
tag back into an address, not even by trying every IPv4 address. The door logs and stores neither
value; the serve keeps only each person's latest tags, with their workspace.
"""
from __future__ import annotations

import hmac
import ipaddress
import re
import secrets
from pathlib import Path

import door_people

KEY_FILE = "seen.key"
DEVICE_COOKIE = "kg_device"
DEVICE_S = 30 * 24 * 3600
_DEVICE_RE = re.compile(r"[A-Za-z0-9_-]{22}")       # secrets.token_urlsafe(16)
SEEN_HEADER = "X-KScope-Seen"                       # serve/likely.py reads these two
SEEN_SIG_HEADER = "X-KScope-Seen-Sig"


def load_key(directory: Path) -> bytes:
    """The door's tag key, made once (32 random bytes, mode 600) in the registry's private directory."""
    return door_people.door_key(directory, KEY_FILE)


def client_network(peer: str, forwarded: "list[str]") -> "str | None":
    """The client's network: its IPv4 address, or its IPv6 address's /64, because one home or phone
    line holds a whole /64 and privacy addresses change within it. ``forwarded`` holds the
    X-Forwarded-For headers only when the install says a proxy on this box writes them
    (``--forwarded-for``: Tailscale Funnel, cloudflared, nginx or Caddy append the address they
    saw), and then a loopback peer's client is the last entry. Without it a loopback peer, such as
    an SSH tunnel, has no network, because anyone there could write the header. Only a global
    address names a network, so a proxy chain that reports itself links no one."""
    try:
        address = ipaddress.ip_address(peer)
    except ValueError:
        return None
    if address.is_loopback or (address.version == 6 and address.ipv4_mapped and address.ipv4_mapped.is_loopback):
        if not forwarded:
            return None
        last = forwarded[-1].split(",")[-1].strip()
        try:
            address = ipaddress.ip_address(last)
        except ValueError:
            return None
    if address.version == 6 and address.ipv4_mapped:
        address = address.ipv4_mapped
    if not address.is_global:
        return None
    if address.version == 4:
        return str(address)
    return str(ipaddress.ip_network(f"{address}/64", strict=False))


def device_of(cookie_header: str) -> "str | None":
    """This browser's id from its ``kg_device`` cookie, or None."""
    for part in (cookie_header or "").split(";"):
        name, _, value = part.strip().partition("=")
        if name == DEVICE_COOKIE and _DEVICE_RE.fullmatch(value):
            return value
    return None


def new_device() -> "tuple[str, str]":
    """A new browser id and the Set-Cookie value that gives it, sent like the session cookie."""
    value = secrets.token_urlsafe(16)
    return value, f"{DEVICE_COOKIE}={value}; Path=/; Max-Age={DEVICE_S}; HttpOnly; Secure; SameSite=Lax"


def tags(key: bytes, network: "str | None", device: "str | None") -> str:
    """The request's tags, ``n`` for the network and ``b`` for the browser: 16 hex digits each."""
    out = []
    for kind, value in (("n", network), ("b", device)):
        if value:
            out.append(kind + hmac.new(key, f"{kind}\n{value}".encode(), "sha256").hexdigest()[:16])
    return ",".join(out)


def sign(actor_key: bytes, ts: str, user: str, tag_list: str) -> str:
    """The tags' signature, bound to the request's signed actor and timestamp."""
    return hmac.new(actor_key, f"seen\n{ts}\n{user}\n{tag_list}".encode(), "sha256").hexdigest()
