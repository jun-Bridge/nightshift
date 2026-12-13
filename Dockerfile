# Stages: base (manager deps) / toolchain (base + gcc) / build (libqpu, kernels) / plugin-build (PyTorch plugin) /
# runtime
# Base images are pinned by digest. toolchain reuses the base layers as-is to save SD card space.
ARG PYTHON_IMAGE=python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
# The plugin is built on bookworm (glibc 2.36, GCC 12) so it also loads on newer distributions.
ARG PLUGIN_IMAGE=python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1

FROM ${PYTHON_IMAGE} AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_NO_COMPILE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore
COPY requirements/runtime.lock /tmp/runtime.lock
# numpy tests, f2py, C headers and type stubs are not needed at runtime, so drop them in the same layer (about 22 MB).
RUN pip install --no-deps -r /tmp/runtime.lock && pip check && rm /tmp/runtime.lock \
 && cd /usr/local/lib/python3.13/site-packages/numpy \
 && find . -type d -name tests -prune -exec rm -r {} + \
 && find . -name '*.pyi' -delete \
 && rm -r f2py _core/include random/_examples _pyinstaller \
 && cd / && python -c "import numpy; numpy.zeros(3) @ numpy.ones(3)"

FROM base AS toolchain
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev make \
 && rm -rf /var/lib/apt/lists/*

FROM toolchain AS build
WORKDIR /src
COPY src/libqpu/ libqpu/
RUN make -C libqpu all
# Assemble kernel sources with our own assembler into binaries and a SHA-256 list.
COPY src/asm/ asm/
COPY src/kernels/ kernels/
COPY tools/build_kernels.py tools/build_kernels.py
RUN PYTHONPATH=/src python tools/build_kernels.py kernels /src/out/kernels

# Build a plugin .so for each supported combination (pinned PyTorch x Python 3.11, 3.13). PyTorch wheels (about
# 160 MiB each) are downloaded and unpacked only in tmpfs, so they stay out of layers and the build cache. The 3.13
# headers come from base.
FROM ${PLUGIN_IMAGE} AS plugin-build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ make \
 && rm -rf /var/lib/apt/lists/*
COPY --from=base /usr/local/include/python3.13 /opt/pyinc/3.13
WORKDIR /src
COPY src/libqpu/ libqpu/
RUN make -C libqpu BUILD=/src/build/libqpu /src/build/libqpu/libqpu.a
COPY requirements/torch-cpu.lock requirements/torch-cpu.lock
COPY tools/build_plugin.py tools/build_plugin.py
COPY src/driver/csrc/ driver/csrc/
ARG QPU_TORCH_VERSION=2.15.0+cpu
# One compile at a time: together with the wheel-unpack tmpfs this caps peak memory at about 2.6 GB.
ARG QPU_PLUGIN_JOBS=1
RUN --mount=type=tmpfs,target=/work,size=3g \
    python tools/build_plugin.py --torch "$QPU_TORCH_VERSION" --lock requirements/torch-cpu.lock \
        --python 3.11=/usr/local/include/python3.11 --python 3.13=/opt/pyinc/3.13 \
        --src driver/csrc --libqpu build/libqpu/libqpu.a --libqpu-include libqpu/include \
        --work /work --out /src/out/plugins

FROM base AS runtime
COPY --from=build /src/libqpu/build/libqpu.so /opt/qpu/lib/libqpu.so
COPY VERSION /opt/qpu/VERSION
# Driver payload to deploy: Python package, per-combination plugins, kernels.
COPY src/driver/python/ /opt/qpu/driver/python/
COPY --from=plugin-build /src/out/plugins/ /opt/qpu/driver/plugins/
COPY --from=build /src/out/kernels/ /opt/qpu/driver/kernels/
# Kernel plans (the Python that builds dispatches) and the graph layer ship inside the driver package.
COPY src/kernels/*.py /opt/qpu/driver/python/qpu_engine/kernels/
COPY src/graph/*.py /opt/qpu/driver/python/qpu_engine/graph/
COPY src/qpu_native/ /opt/qpu/app/qpu_native/
COPY src/supervisor/ /opt/qpu/app/supervisor/
COPY src/manager/ /opt/qpu/app/manager/
COPY docs/INTEGRATION.md docs/INTEGRATION.ko.md /opt/qpu/app/docs/
COPY src/client/qpu_client.py /opt/qpu/app/client/qpu_client.py
ENV PYTHONPATH=/opt/qpu/app
WORKDIR /opt/qpu/app
ENTRYPOINT ["python", "-m", "supervisor"]
