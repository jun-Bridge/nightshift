# All builds run inside containers. The host only needs Docker and compose.
.PHONY: build up stop logs status pack install-smi uninstall-smi

PREFIX ?= /usr/local

build:
	docker compose build

# Starting deploys the driver (/run/qpu-engine, /run/cdi/qpu-engine.yaml); stopping removes it.
up:
	docker compose up -d

stop:
	docker compose stop

logs:
	docker compose logs --tail=100 qpu-engine

status:
	curl -fsS http://127.0.0.1:$${QPU_PORT:-4377}/healthz; echo

# Offline install bundle for another Pi: dist/qpu-engine-<version>-<commit>.tar
pack: build
	scripts/pack.sh

# Optional, run with sudo: puts the qpu-smi launcher in $(PREFIX)/bin so `qpu-smi` and `watch -n 1 qpu-smi` work in
# any shell. /run is noexec on Raspberry Pi OS, so the launcher cannot live in /run/qpu-engine.
install-smi:
	install -m 0755 scripts/qpu-smi $(PREFIX)/bin/qpu-smi

uninstall-smi:
	rm -f $(PREFIX)/bin/qpu-smi
