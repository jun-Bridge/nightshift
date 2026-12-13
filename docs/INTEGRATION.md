# Integration guide

English | [한국어](INTEGRATION.ko.md)

nightshift (driver name: qpu-engine) lets you use the GPU (V3D) of a Raspberry Pi 4 as the PyTorch device `qpu`. When the management container starts, it unfolds the driver. Other programs attach to it and use the GPU with `model.to("qpu")`.

While the management container is running, these addresses are available:

- This guide: `http://127.0.0.1:4377/guide` (Korean: `/guide?lang=ko`)
- Driver state and how to attach: `http://127.0.0.1:4377/driver`
- Client module for the HTTP path: `http://127.0.0.1:4377/qpu_client.py` (one file, standard library only)
- API schema: `http://127.0.0.1:4377/openapi.json`

## 1. Check that the driver is unfolded

```sh
curl -fsS http://127.0.0.1:4377/healthz | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['driver']['status'], d['driver']['version'])"
```

If it prints `unfolded`, you can attach. On an unsupported board, `/healthz` returns 503 with a reason code (section 9).

## 2. Attach

The attaching side needs PyTorch `2.15.0+cpu` (from the CPU index, `https://download.pytorch.org/whl/cpu`) and Python 3.11 or 3.13. With any other combination, `import qpu_engine` still works, but `torch.qpu.is_available()` is False and the reason is `plugin_unsupported`. The aarch64 PyTorch on PyPI is a CUDA build and will not work.

```sh
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision
```

Other containers add one line under `devices:` in their compose file. This brings in the render node, the group, the driver folder (read-only) and the environment variables.

```yaml
services:
  app:
    devices:
      - qpu-engine.local/gpu=0
```

With `docker run`, pass `--device qpu-engine.local/gpu=0`. The device sets `PYTHONPATH` to `/run/qpu-engine/current/python`, replacing what was there. If you need your own path, prepend it in the command, for example `PYTHONPATH=/app:$PYTHONPATH`.

Host programs source `env.sh` before they start. It keeps any existing `PYTHONPATH` and prepends to it.

```sh
. /run/qpu-engine/env.sh
python3 -c "import torch, qpu_engine; print(qpu_engine.__version__, torch.qpu.is_available())"
```

## 3. First example: quantize to int8 and compile

int8 is the default. `qpu_engine.quantize` converts convolutions and Linear layers to int8, and `torch.compile(backend="qpu")` turns the whole model into batches of GPU jobs. The examples in sections 3 to 5 and 7 run the same way on the host and in a container attached through CDI.

```python
import torch
import torchvision
import qpu_engine

model = torchvision.models.mobilenet_v2(weights="DEFAULT").eval()
# Calibration inputs: in practice, a few hundred representative inputs the model will see (400 recommended).
# Eight random tensors here, only to show the format.
calib = [torch.randn(1, 3, 224, 224) for _ in range(8)]
qm, report = qpu_engine.quantize(model, calib)
print("int8 layers", len(report["quantized"]), "layers kept in fp16", report["promoted"])

cm = torch.compile(qm.to("qpu"), backend="qpu")
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    y = cm(x.to("qpu")).cpu()
print(y.shape, "ran on CPU instead:", qpu_engine.stats()["fallback"])
assert y.shape == (1, 1000)
```

An input shape seen for the first time runs right away with default tiles. The management container tunes that shape while the GPU is idle, and later runs pick up the result. Compiled output is cached in `~/.cache`, so the next process gets ready faster.

## 4. Choosing a precision

- int8 (recommended): the fastest, and the least device memory. For CNNs, calibration inputs set the activation scales, and layers that lose too much accuracy are kept in fp16 automatically (`report["promoted"]`). On the three CNNs we tested, label accuracy was at least 98% of CPU fp32.
- fp16: when you have no calibration data or int8 is not accurate enough. Use `model.half()` and fp16 inputs. fp16 is the storage precision; arithmetic follows what the hardware can do. LLMs have an fp16 path. CNNs do not yet: the compile path cannot build an fp16 graph, so they run on the device path (section 5), one op at a time. You will see the warning `qpu compile: ops the graph layer could not lower run on the device path ...`, and it can be slower than fp32 compile.
- fp32: when results must closely match the CPU (max absolute logit error 1e-2 or less). Slower than int8.

```python
import torch
import torchvision
import qpu_engine

model = torchvision.models.mobilenet_v2(weights="DEFAULT").eval()
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    ref = model(x)
    y16 = torch.compile(model.half().to("qpu"), backend="qpu")(x.half().to("qpu")).float().cpu()
print("fp16 top-1 matches:", bool(y16.argmax() == ref.argmax()), "max diff", float((y16 - ref).abs().max()))
assert y16.shape == (1, 1000)
```

## 5. Device path: move a model without changing its code

`.to("qpu")` without compile also works. We call this the device path. Each op goes to the GPU separately, so it is slower than the compile path, but you do not touch the model code. Ops without a GPU kernel run on the CPU instead. Each op name warns once, and the count goes into `qpu_engine.stats()["fallback"]`. Set `QPU_FALLBACK=0` to raise an error instead of falling back.

```python
import torch
import torchvision
import qpu_engine

model = torchvision.models.resnet18(weights="DEFAULT").eval()
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    ref = model(x)
    y = model.to("qpu")(x.to("qpu")).cpu()
print("max diff", float((y - ref).abs().max()), "device memory share", torch.qpu.mem_get_info()[1])
assert float((y - ref).abs().max()) <= 1e-2
```

## 6. Recommended pattern: keep running without the driver

When the management container stops (`docker compose stop`), attached processes give up the GPU. From then on, GPU work raises `QPUUnavailableError`, and in a newly started process `import qpu_engine` raises `ImportError`. Keep a CPU copy of the model and the program carries on. When the management container comes back, a restarted process attaches again.

The code below runs whether the driver is unfolded or not.

```python
import copy

import torch
import torchvision

try:
    import qpu_engine  # ImportError if the driver is not unfolded
except ImportError:
    qpu_engine = None
unavailable = qpu_engine.QPUUnavailableError if qpu_engine is not None else ()


def pick_device() -> str:
    if qpu_engine is not None and torch.qpu.is_available():
        return "qpu"
    return "cpu"


cpu_model = torchvision.models.mobilenet_v2(weights="DEFAULT").eval()   # keep the CPU model
dev = pick_device()
model = copy.deepcopy(cpu_model).to(dev) if dev == "qpu" else cpu_model   # .to() moves in place, so move a copy
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    try:
        y = model(x.to(dev))
    except unavailable:  # driver withdrawn or GPU given up
        model, dev = cpu_model, "cpu"
        y = model(x)
print("device", dev, tuple(y.shape))
```

## 7. LLMs: generate

For `transformers` models, convert the weights to int8 with `quantize(model, weight_only=True)`, move the model with `.to("qpu")`, and call `generate()`. Decoding is fastest when `forward` is compiled and a fixed-size cache (`cache_implementation="static"`) is used.

The example builds a small Qwen2 with random weights so that nothing has to be downloaded. For a real model, load it with `Qwen2ForCausalLM.from_pretrained(...)`; the rest is the same. Qwen2.5-0.5B takes 2 GB in fp32, so on a Pi with little memory load it with `torch_dtype=torch.bfloat16` before converting.

```python
import torch
import qpu_engine
from transformers import Qwen2Config, Qwen2ForCausalLM

torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
model = Qwen2ForCausalLM(cfg).eval()
qm, report = qpu_engine.quantize(model, weight_only=True)
qm = qm.to("qpu")
qm.forward = torch.compile(qm.forward, backend="qpu")
ids = torch.randint(0, 256, (1, 8))
with torch.no_grad():
    out = qm.generate(ids.to("qpu"), max_new_tokens=8, min_new_tokens=8, do_sample=False,
                      cache_implementation="static")
print(out.cpu().tolist(), "ran on CPU instead:", qpu_engine.stats()["fallback"])
assert out.shape == (1, 16)
```

## 8. HTTP path: use it without PyTorch

Programs without PyTorch, or not written in Python, register an ONNX model with the management container and run inference over HTTP. Inputs and outputs are `.npy` files in the exchange folder.

- The exchange folder is `data/exchange` next to the management container's compose file. Other containers mount the same host folder. Requests use paths relative to the exchange folder only.
- Write each input under a temporary name (starting with a dot or ending in `.tmp`), `rename` it to its final name, and only then send the request. `put` and `put_npy` in `qpu_client.py` do this for you.
- The management service runs as the owner of the `data` folder. That user must be able to read your input files.

First, fetch the client module. Add it to your project as is, without editing it.

```sh
curl -fsS http://127.0.0.1:4377/qpu_client.py -o qpu_client.py
python3 -c "import qpu_client; print(qpu_client.VERSION)"
```

Register, run, delete. Pass the exchange folder path in `QPU_EXCHANGE`. The example uses PyTorch to make the ONNX file, but the `qpu_client` calls need only numpy.

```python
import os
from pathlib import Path

import numpy as np
import qpu_client

ex = Path(os.environ["QPU_EXCHANGE"])            # e.g. <compose folder>/data/exchange
c = qpu_client.Client(exchange=ex)

# Make the ONNX file (once, wherever PyTorch is installed). The default torch.onnx.export
# format is accepted (weights in model.onnx.data).
import torch
import torchvision
(ex / "guide/cnn").mkdir(parents=True, exist_ok=True)
torch.onnx.export(torchvision.models.mobilenet_v2(weights="DEFAULT").eval(), (torch.randn(1, 3, 224, 224),),
                  str(ex / "guide/cnn/model.onnx"))

# Calibration inputs: a few hundred representative inputs in practice. One .npy is one model input.
rng = np.random.default_rng(0)
for i in range(8):
    c.put_npy(f"guide/calib/{i:03d}.npy", rng.standard_normal((1, 3, 224, 224), dtype=np.float32))

try:
    c.delete("guide-mobilenet")                  # remove an old model with the same name first
except qpu_client.QPUError as e:
    assert e.code == "not_found"
c.register("guide-mobilenet", "guide/cnn/model.onnx", calib="guide/calib")   # int8 by default
view = c.wait("guide-mobilenet")
print("ready", view["status"], "layers kept in fp16", view["promoted_layers"])

y = c.run("guide-mobilenet", rng.standard_normal((1, 3, 224, 224), dtype=np.float32))
print("output", y.shape, y.dtype)
c.delete("guide-mobilenet")
assert y.shape == (1, 1000)
```

`run` writes the input to the exchange folder, calls `POST /v1/infer` and reads the output back. To pass paths yourself, use `c.infer(model, input_path, output_path)`. From other languages, make the same HTTP calls in the same order.

| Request | Body | Success |
|---|---|---|
| `POST /v1/models` | `{name, onnx, precision?: "int8"\|"fp16"\|"fp32", calib?}` | 202 `{name, status: "converting"}` |
| `GET /v1/models/{name}` | | 200 `{status: converting\|ready\|failed, error, promoted_layers, ...}` |
| `POST /v1/infer` | `{model, input, output}` | 200 `{latency_ms, gpu_ms}` |
| `DELETE /v1/models/{name}` | | 204 |

Errors look like `{error, detail}`. The common ones:

- 400 `bad_path`, `bad_shape`, `bad_input` (a partly written `.npy`)
- 404 `not_found`
- 409 `not_ready`, `name_exists`
- 422 `calibration_required`, `unsupported_ops`
- 503 `overloaded` (more than 32 requests waiting), `gpu_reset`. Retry after a moment.
- 504 `timeout`

## 9. Status and troubleshooting

`qpu-smi` shows GPU utilization, attached processes and the state of the management service.

```sh
. /run/qpu-engine/env.sh
python3 -B -m qpu_smi --json | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['device']['util_pct'], d['manager']['health'])"
```

For a plain `qpu-smi` command that also works under `watch`, run `sudo make install-smi` once in the repository (it puts one launcher script in `/usr/local/bin`; `/run` is mounted noexec, so it cannot live there). Then `qpu-smi`, `qpu-smi -l 1` and `watch -n 1 qpu-smi` all work. Without it, source `env.sh` and type `qpu-smi` in that shell.

| Symptom | Reason code or cause | What to do |
|---|---|---|
| `/healthz` 503 | `no_v3d_render_node`, `unsupported_gpu` (not a Pi 4), `kernel_too_old` | The GPU cannot be used on this board. The pattern in section 6 keeps running on the CPU |
| `/healthz` 503 | `data_not_writable` (a non-empty `data` owned by root), `root_not_allowed` (`QPU_UID=0`) | Change the owner of `data` or fix `QPU_UID` |
| `/healthz` 503 | `reset_storm` (3 GPU resets within 10 minutes) | Take down the model that caused it and start the management container again |
| `torch.qpu.is_available()` is False | `plugin_unsupported` | Match the PyTorch and Python versions in section 2 |
| Container creation fails with `unresolvable CDI devices` | It started before the management container after a reboot | Once the management container is up, `docker start <container>` |
| `--device qpu-engine.local/gpu=0` is not recognized | CDI is off in Docker (look for CDI in `docker info`) | Instead of CDI, pass the `/run/qpu-engine` mount, the `/dev/dri/renderD128` device, the render group, and `PYTHONPATH` and `QPU_RENDER_NODE` yourself |
| `docker compose up` fails | The host has no `/dev/dri` | Check that this is a Pi 4 with the v3d driver loaded |

If a GPU job hangs, the kernel driver resets the GPU, and only the job running at that moment gets `QPUResetError`. Call it again with the same input.

## 10. Shutting down

Run `docker compose stop` in the management container's compose folder. It tells attached processes to give up the GPU and removes the driver folder (`/run/qpu-engine`) and the CDI spec (`/run/cdi/qpu-engine.yaml`). Nothing else is left on the host.
