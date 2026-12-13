#!/bin/sh
# `make pack`: builds an offline install bundle for another Pi 4 as dist/qpu-engine-<version>-<commit>.tar.
# It holds the runtime image (docker save, gzip), compose.yaml, install.sh and README.md from deploy/, the qpu-smi
# launcher from scripts/, and SHA256SUMS.
# Nothing is pushed to a registry. The image is qpu-engine:runtime as just built by make build.
set -eu
cd "$(dirname "$0")/.."
VER=$(cat VERSION)
REV=$(git rev-parse --short HEAD)
[ -z "$(git status --porcelain --untracked-files=no -- src docs tools requirements Dockerfile VERSION)" ] \
    || echo "warning: files in the image have uncommitted changes (may differ from the commit in the bundle name)" >&2
NAME=qpu-engine-$VER-$REV
OUT=$PWD/dist/$NAME
[ ! -e "$OUT" ] && [ ! -e "$OUT.tar" ] || { echo "already exists: $OUT(.tar). Remove it or change the commit, then retry" >&2; exit 1; }
mkdir -p "$OUT"
echo "== saving image"
docker save qpu-engine:runtime | gzip -6 > "$OUT/qpu-engine-runtime.tar.gz"
cp deploy/compose.yaml deploy/install.sh deploy/README.md scripts/qpu-smi "$OUT/"
chmod +x "$OUT/install.sh" "$OUT/qpu-smi"
docker image inspect qpu-engine:runtime -f '{{.Id}}' > "$OUT/IMAGE_ID"
printf '%s %s\n' "$VER" "$REV" > "$OUT/VERSION"
(cd "$OUT" && sha256sum qpu-engine-runtime.tar.gz compose.yaml install.sh qpu-smi > SHA256SUMS)
tar cf "$OUT.tar" -C dist "$NAME"
rm -r "${OUT:?}"
ls -l "$OUT.tar"
echo "to install: scp $OUT.tar <target Pi>:  → on the target: tar xf $NAME.tar && $NAME/install.sh"
