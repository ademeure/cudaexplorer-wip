#!/usr/bin/env bash
# First-run setup: generate gateway.env (secrets) + a self-signed TLS cert.
# Idempotent — refuses to clobber existing secrets unless you pass --force.
set -euo pipefail
cd "$(dirname "$0")"

valid_ip() {
  python3 - "$1" <<'PY'
import ipaddress, sys
try:
    print(ipaddress.ip_address(sys.argv[1]))
except ValueError:
    raise SystemExit(1)
PY
}

# Refuse a kept gateway.env or key.pem that is not as the gateway wants it (proxy.py _private_holder): a regular file,
# not a link, that is this user's alone (mode 600 or less) or root's that its group may at most read (640 or less).
# The gateway only warns about such a file, so a running one keeps serving; setup refuses it, so an install starts right.
# Usage: refuse_unless_private FILE WHAT-ELSE-FIXES-IT
refuse_unless_private() {
  local f=$1 mode= owner= said=
  if [[ ! -L "$f" && -f "$f" ]]; then
    # GNU stat, else BSD's (macOS); a file neither can read keeps no mode, and is refused below
    if said=$(stat -c '%a %u' -- "$f" 2>/dev/null) || said=$(stat -f '%Lp %u' -- "$f" 2>/dev/null); then
      read -r mode owner <<< "$said"
    fi
    if [[ $mode =~ ^[0-7]+$ ]]; then
      [[ $owner == "$(id -u)" ]] && (( (8#$mode & 8#077) == 0 )) && return 0
      [[ $owner == 0 ]] && (( (8#$mode & 8#037) == 0 )) && return 0
    fi
  fi
  echo "$f should be a regular file, not a link, that only its owner may read (chmod 600 $f), or root's file that" \
       "only the gateway's group may also read (chown root:<that group> $f; chmod 640 $f): fix it, or $2" >&2
  exit 2
}

FORCE=0; [[ "${1:-}" == "--force" ]] && FORCE=1
if [[ -f gateway.env && $FORCE -eq 0 ]]; then
  source "$PWD/lib.sh"
  for key in GW_PREFIX GW_USER GW_PASS; do
    if [[ -z "$(getkey "$key" || true)" ]]; then
      echo "gateway.env has no $key, as a copy of gateway.env.example has none: run ./setup.sh --force to make" \
           "its values (or remove it and run ./setup.sh <IP> to name the public IP)" >&2
      exit 2
    fi
  done
  refuse_unless_private gateway.env "run ./setup.sh --force to make new values"
  warn_example_values
  echo "gateway.env already exists (use --force to regenerate secrets)."
else
  # Public IP: first arg (if not --force), else best-effort autodetect.
  IP="${1:-}"; [[ "$IP" == "--force" ]] && IP=""
  if [[ -z "$IP" ]]; then
    IP=$(curl -fsS -m5 https://ifconfig.me/ip 2>/dev/null || true)
    [[ -z "$IP" ]] && IP=$(hostname -I 2>/dev/null | awk '{print $1}')
    [[ -z "$IP" ]] && {
      echo "could not detect a public IP; pass one explicitly: ./setup.sh <IP>" >&2
      exit 1
    }
  fi
  IP=$(valid_ip "$IP") || {
    echo "invalid IP address: $IP" >&2
    exit 2
  }
  PORT=$(( (RANDOM<<15 | RANDOM) % 20000 + 39000 ))
  PREFIX=$(openssl rand -hex 12)
  USER=$(openssl rand -hex 3)
  PASS=$(openssl rand -base64 18 | tr -d '/+=' | cut -c1-22)
  ACTOR_KEY=$(openssl rand -hex 24)
  umask 077
  rm -f gateway.env               # a new file, so the old one's mode, owner or link goes with it
  cat > gateway.env <<EOF
# Gateway secrets — GITIGNORED, do not commit. Regenerate: ./setup.sh --force
GW_PORT=$PORT
GW_PREFIX=$PREFIX
GW_USER=$USER
GW_PASS=$PASS
GW_PUBLIC_IP=$IP
# Signs the forwarded X-KScope-Actor header; start.sh hands the same value
# to the lineinfo backend it launches (KSCOPE_ACTOR_KEY) so it can verify.
GW_ACTOR_KEY=$ACTOR_KEY
# Apps to expose: name[:host]:port, comma-separated. Host defaults to 127.0.0.1,
# and must be this machine: the gateway sends nothing to a backend elsewhere.
GW_APPS=viewer:8765,lineinfo:8321
# Compiler argv exposed through lineinfo: safe named codegen controls, or the
# explicit high-risk arbitrary mode (intended only with remote sandboxing).
GW_NVCC_FLAGS_POLICY=safe
EOF
  chmod 600 gateway.env
  echo "wrote gateway.env (IP=$IP port=$PORT)"
fi

if [[ ! -f cert.pem || $FORCE -eq 1 ]]; then
  IP=$(grep '^GW_PUBLIC_IP=' gateway.env | cut -d= -f2)
  IP=$(valid_ip "$IP") || { echo "bad GW_PUBLIC_IP in gateway.env" >&2; exit 2; }
  umask 077
  rm -f key.pem cert.pem          # new files, as for gateway.env above
  openssl req -x509 -newkey rsa:2048 -nodes -keyout key.pem -out cert.pem \
    -days 825 -subj "/CN=$IP" -addext "subjectAltName=IP:$IP" 2>/dev/null
  chmod 600 key.pem cert.pem
  echo "wrote self-signed cert for $IP"
else
  refuse_unless_private key.pem "remove key.pem and cert.pem and run ./setup.sh again for a new certificate"
fi

echo
echo "Setup done. Start with:  ./start.sh"
echo "Your private URL is printed by start.sh (also: grep GW_ gateway.env)."
