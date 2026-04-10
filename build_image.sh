#!/usr/bin/env bash
# Build a minimal OCI image whose "filesystem" is just model.safetensors.
#
# The image is assembled manually (no docker build) so that nothing leaks in
# from base layers — the rootfs contains exactly one file. We produce both an
# OCI runtime bundle (for direct use with `transformer-runtime`) and a
# docker-loadable v1.2 image tar (for `docker load`).
#
# Outputs:
#   build/bundle/        — OCI runtime bundle (config.json + rootfs/)
#   build/image.tar      — docker load -i build/image.tar
#
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if [[ ! -f model.safetensors ]]; then
    echo "error: model.safetensors not found — run 'python train.py' first" >&2
    exit 1
fi

rm -rf build
mkdir -p build/bundle/rootfs
cp model.safetensors build/bundle/rootfs/model.safetensors

MODEL_SIZE=$(wc -c < model.safetensors | tr -d ' ')
echo "model.safetensors: ${MODEL_SIZE} bytes"

# ---------- OCI runtime bundle (consumed directly by transformer-runtime) ----------
cat > build/bundle/config.json <<'JSON'
{
  "ociVersion": "1.0.2",
  "process": {
    "terminal": false,
    "user": { "uid": 0, "gid": 0 },
    "args": ["/model.safetensors"],
    "env": [
      "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
      "TRANSFORMER_ADDR=:8080"
    ],
    "cwd": "/"
  },
  "root": { "path": "rootfs", "readonly": true },
  "hostname": "transformer",
  "mounts": [],
  "annotations": {
    "io.transformer.runtime": "forward-pass"
  }
}
JSON

# ---------- docker-loadable tar ----------
# We build a v1.2 image manifest. The "layer" is a tarball of rootfs/.
WORK=$(mktemp -d)
trap "rm -rf $WORK" EXIT

# layer.tar: rootfs/ contents
(cd build/bundle/rootfs && tar -cf "$WORK/layer.tar" .)
LAYER_SIZE=$(wc -c < "$WORK/layer.tar" | tr -d ' ')
LAYER_SHA=$(shasum -a 256 "$WORK/layer.tar" | awk '{print $1}')
LAYER_DIR="$WORK/$LAYER_SHA"
mkdir -p "$LAYER_DIR"
mv "$WORK/layer.tar" "$LAYER_DIR/layer.tar"
echo '1.0' > "$LAYER_DIR/VERSION"
cat > "$LAYER_DIR/json" <<JSON
{"id":"$LAYER_SHA","created":"1970-01-01T00:00:00Z","container_config":{"Cmd":null}}
JSON

# config (OCI image config, NOT runtime config)
CONFIG_JSON="$WORK/config.json"
cat > "$CONFIG_JSON" <<JSON
{
  "architecture": "amd64",
  "os": "linux",
  "config": {
    "Entrypoint": ["/model.safetensors"],
    "Env": ["TRANSFORMER_ADDR=:8080"],
    "ExposedPorts": {"8080/tcp": {}},
    "Labels": {"io.transformer.runtime": "forward-pass"}
  },
  "rootfs": {
    "type": "layers",
    "diff_ids": ["sha256:$LAYER_SHA"]
  },
  "history": [{"created": "1970-01-01T00:00:00Z", "created_by": "transformer-runtime build_image.sh"}]
}
JSON
CONFIG_SHA=$(shasum -a 256 "$CONFIG_JSON" | awk '{print $1}')
mv "$CONFIG_JSON" "$WORK/${CONFIG_SHA}.json"

cat > "$WORK/manifest.json" <<JSON
[
  {
    "Config": "${CONFIG_SHA}.json",
    "RepoTags": ["transformer-model:latest"],
    "Layers": ["$LAYER_SHA/layer.tar"]
  }
]
JSON

cat > "$WORK/repositories" <<JSON
{"transformer-model": {"latest": "$LAYER_SHA"}}
JSON

(cd "$WORK" && tar -cf "$ROOT/build/image.tar" manifest.json repositories "${CONFIG_SHA}.json" "$LAYER_SHA")

IMAGE_SIZE=$(wc -c < build/image.tar | tr -d ' ')
echo
echo "built:"
echo "  build/bundle/        (OCI runtime bundle)"
echo "  build/image.tar      ($IMAGE_SIZE bytes, docker load -i build/image.tar)"
echo
echo "to load into docker:"
echo "  docker load -i build/image.tar"
