#!/bin/sh
# Run on the target Pi inside the unpacked bundle folder: loads the image with docker load, starts the management
# container, then checks /healthz. On the host it writes only /run/qpu-engine, /run/cdi/qpu-engine.yaml and data in
# this folder. To remove: docker compose down.
set -eu
cd "$(dirname "$0")"
URL=http://127.0.0.1:${QPU_PORT:-4377}
[ "$(uname -m)" = aarch64 ] || { echo "64-bit Pi OS (aarch64) required: this is $(uname -m)" >&2; exit 2; }
docker compose version >/dev/null 2>&1 || { echo "docker compose v2 required" >&2; exit 2; }
[ -e /dev/dri/renderD128 ] || echo "warning: no /dev/dri/renderD128 (no v3d driver: starts in unsupported mode)" >&2
sha256sum -c SHA256SUMS
echo "== loading image"
gunzip -c qpu-engine-runtime.tar.gz | docker load
echo "== starting management container"
docker compose up -d
i=0
while [ $i -lt 120 ]; do
    if curl -sf "$URL/healthz" > /tmp/qpu-healthz.json 2>/dev/null; then
        python3 -c "import json; d=json.load(open('/tmp/qpu-healthz.json')); print('driver:', d['driver']['status'], '| warnings:', d['warnings'])" \
            2>/dev/null || cat /tmp/qpu-healthz.json
        rm -f /tmp/qpu-healthz.json
        exit 0
    fi
    i=$((i + 1)); sleep 1
done
echo "/healthz did not return 200 within 120 s. See docker logs qpu-engine for the cause." >&2
curl -s "$URL/healthz" >&2 || true
exit 1
