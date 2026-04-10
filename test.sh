#!/usr/bin/env bash
# End-to-end smoke test.
#
# Modes:
#   ./test.sh            — direct (no docker): runs transformer-runtime against
#                          build/bundle/ and curls it on :8080
#   ./test.sh docker     — uses `docker run --runtime=transformer` (requires
#                          setup.sh to have been run on Linux)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

MODE="${1:-direct}"
PORT=8080
EXPECT_SUBSTR="<html><body>Hello</body></html>"

if [[ ! -f model.safetensors ]]; then
    echo "error: model.safetensors not found — run 'python train.py' first" >&2
    exit 1
fi
if [[ ! -d build/bundle ]]; then
    ./build_image.sh
fi

fail() { echo "FAIL: $*" >&2; exit 1; }

case "$MODE" in
direct)
    RUNTIME="$ROOT/transformer_runtime/transformer-runtime"
    if [[ ! -x "$RUNTIME" ]]; then
        echo "building transformer-runtime ..."
        (cd transformer_runtime && go build -o transformer-runtime .)
    fi
    STATE_ROOT=$(mktemp -d)
    CID="smoke-$$"
    cleanup() {
        "$RUNTIME" --root "$STATE_ROOT" delete "$CID" 2>/dev/null || true
        rm -rf "$STATE_ROOT"
    }
    trap cleanup EXIT

    echo "==> create"
    "$RUNTIME" --root "$STATE_ROOT" create --bundle build/bundle "$CID"
    echo "==> state"
    "$RUNTIME" --root "$STATE_ROOT" state "$CID"
    echo "==> start"
    "$RUNTIME" --root "$STATE_ROOT" start "$CID"
    sleep 0.3
    echo "==> curl"
    RESP=$(curl -s --max-time 3 "http://localhost:${PORT}/" || true)
    echo "--- response ---"
    echo "$RESP"
    echo "----------------"
    if [[ "$RESP" != *"$EXPECT_SUBSTR"* ]]; then
        fail "response did not contain expected HTML body"
    fi
    echo "==> kill"
    "$RUNTIME" --root "$STATE_ROOT" kill "$CID" TERM
    echo "PASS"
    ;;

docker)
    if ! docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"transformer"'; then
        fail "docker daemon does not know about the 'transformer' runtime; run sudo ./setup.sh"
    fi
    if ! docker image inspect transformer-model:latest >/dev/null 2>&1; then
        docker load -i build/image.tar
    fi
    CID=$(docker run -d --runtime=transformer -p "${PORT}:8080" transformer-model:latest)
    trap "docker rm -f $CID >/dev/null 2>&1 || true" EXIT
    sleep 0.3
    RESP=$(curl -s --max-time 3 "http://localhost:${PORT}/" || true)
    echo "$RESP"
    [[ "$RESP" == *"$EXPECT_SUBSTR"* ]] || fail "bad response"
    echo "PASS"
    ;;

*)
    echo "usage: $0 [direct|docker]" >&2
    exit 2
    ;;
esac
