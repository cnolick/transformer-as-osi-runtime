#!/usr/bin/env bash
# Register transformer-runtime as an OCI runtime for the local Docker daemon.
#
# Requires Linux with Docker Engine (NOT Docker Desktop on macOS/Windows — there
# the Docker daemon runs inside a Linux VM and a host-installed runtime binary
# is invisible to it).
#
# Run as root.
set -euo pipefail

if [[ $EUID -ne 0 ]]; then
    echo "error: setup.sh must be run as root (sudo)" >&2
    exit 1
fi

ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="$ROOT/transformer_runtime"
DST="/usr/local/bin/transformer-runtime"
DAEMON_JSON="/etc/docker/daemon.json"

# 1. build a stripped linux binary if one isn't already present
if [[ ! -x "$SRC/transformer-runtime" ]]; then
    echo "building transformer-runtime ..."
    (cd "$SRC" && CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o transformer-runtime .)
fi

install -m 0755 "$SRC/transformer-runtime" "$DST"
echo "installed: $DST"

# 2. merge into /etc/docker/daemon.json
python3 - "$DST" "$DAEMON_JSON" <<'PY'
import json, os, sys
dst_bin, daemon_json = sys.argv[1], sys.argv[2]
data = {}
if os.path.exists(daemon_json):
    try:
        data = json.load(open(daemon_json))
    except Exception:
        data = {}
data.setdefault("runtimes", {})
data["runtimes"]["transformer"] = {"path": dst_bin}
os.makedirs(os.path.dirname(daemon_json), exist_ok=True)
with open(daemon_json, "w") as f:
    json.dump(data, f, indent=2)
print(f"updated {daemon_json}")
print(json.dumps(data, indent=2))
PY

# 3. reload dockerd
echo "reloading dockerd (SIGHUP) ..."
pkill -HUP dockerd || systemctl reload docker || true

echo
echo "done. verify with:  docker info --format '{{json .Runtimes}}'"
