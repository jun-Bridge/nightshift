# nightshift

English | [한국어](README.ko.md)

A driver that runs PyTorch inference on the integrated GPU of a Raspberry Pi 4. The GPU does the inference, and the CPU stays free for whatever else the Pi is doing.

## Why

When you run a heavy AI model on a Raspberry Pi, the CPU gets tied up by it. A Pi is usually doing other work at the same time, so once the model is loaded that work slows down and the board starts to throttle. I wanted to fix that.

Most people run their Pi as a headless server or as the controller for some device, and log in over SSH. The integrated GPU (VideoCore VI, V3D) is there to draw a screen, so on those Pis it does nothing. nightshift moves the compute onto it.

The GPU's compute is about the same as the CPU's, or a little lower. Even so, the CPU time per inference dropped to between 1/5 and 1/30 of what ncnn with 4 threads uses on the CPU. Compared with using the same GPU through Vulkan, it is 3 to 15 times faster.

If your Pi already runs as a fairly busy server or device controller and you need AI on it as well, nightshift is worth a try.

## What it does

- Adds a PyTorch device `qpu`. Move models with `model.to("qpu")`, the same way you would use `cuda` or `mps`.
- `torch.compile(model, backend="qpu")` turns the whole model into batches of GPU jobs, keeping the CPU out of the loop.
- int8 inference through `qpu_engine.quantize()`. fp16 and fp32 are supported too.
- It does not go through Vulkan or Mesa. Kernels are built with a small custom assembler and submitted straight to the GPU's QPUs.
- One Docker container unfolds the driver when it starts and withdraws it when it stops, so the Pi goes back to how it was. Nothing is installed on the host, apart from the optional `qpu-smi` command.
- Programs without PyTorch can register an ONNX model and run inference over HTTP.

The repository is called nightshift, but the driver and package inside are named `qpu-engine` and `qpu_engine`, and the PyTorch device is `qpu`.

## Performance

All measured on the same Raspberry Pi 4 (8 GB). Latencies are medians, and the GPU runs used one CPU thread.

CPU time per inference (int8)

| Model | CPU ncnn, 4 threads | CPU PyTorch, 1 thread | nightshift |
|---|---|---|---|
| MobileNetV2 224 | 149 ms | 165 ms | 7 ms |
| ResNet18 224 | 302 ms | 350 ms | 10 ms |
| YOLO26n 320 | 354 ms | failed | 30 ms |
| Whisper tiny encoder, 5 s | 585 ms | 507 ms | 116 ms |

When inference runs on the CPU, other work cannot use the CPU for that long.

Latency against Vulkan (ncnn + Mesa v3dv), fp32

| Model | Vulkan | nightshift |
|---|---|---|
| MobileNetV2 224 | 458 ms | 114 ms |
| ResNet18 224 | 1423 ms | 511 ms |
| YOLO26n 320 | 1183 ms | 409 ms |
| Whisper tiny encoder, 5 s | 12303 ms | 844 ms |

Latency against the CPU (int8)

| Model | PyTorch 1 | PyTorch 4 | ncnn 1 | ncnn 4 | nightshift |
|---|---|---|---|---|---|
| MobileNetV2 224 | 162 ms | 119 ms | 71 ms | 33 ms | 73 ms |
| ResNet18 224 | 350 ms | 118 ms | 134 ms | 87 ms | 391 ms |
| YOLO26n 320 | failed | failed | 167 ms | 98 ms | 306 ms |

On speed alone, ncnn with 4 threads is the fastest. Depending on the model, nightshift is about as fast as one CPU thread, or slower. In exchange, the CPU is nearly idle while it runs.

### In production

On another Pi 4 (8 GB), an NVR service ran YOLO26n int8 (416×256) on nightshift.

- 234.5 ms per frame including pre- and post-processing. CPU fp32 with 4 threads on the same Pi took 259.6 ms.
- It used one CPU thread. The rest of the CPU ran four ffmpeg processes for two cameras, a web server and CPU-side analysis.
- It ran for 27 minutes straight with no throttling, no errors and no GPU resets.

### Stability

- 10 minutes of continuous GPU inference caused no throttling. The peak temperature was 39.9 °C.
- A host program, another container and an HTTP client each ran 100 inferences at the same time; all 300 results matched their solo runs.
- If a GPU job hangs, the kernel driver resets the GPU after about one second. Only that job gets `QPUResetError`, and the same process can keep running inference.

## Requirements

| Item | Requirement |
|---|---|
| Board | Raspberry Pi 4 Model B. Pi 400 and CM4 share the chip and may work but are untested. Pi 5 and Pi 3 or older are not supported |
| OS | 64-bit Raspberry Pi OS with the KMS graphics driver (`vc4-kms-v3d`, the default) |
| Docker | Docker Engine, Compose v2, CDI (on by default since about Docker 28.3) |
| PyTorch on the client side | `2.15.0+cpu` (CPU index), Python 3.11 or 3.13 |
| Permissions | Host programs need the user to be in the `render` group (the default Raspberry Pi OS user already is) |

## Install

```sh
git clone https://github.com/jun-Bridge/nightshift.git
cd nightshift
docker compose up -d --build
curl -fsS http://127.0.0.1:4377/healthz
```

When `driver.status` shows `unfolded`, it is ready.

The first build downloads PyTorch wheels and compiles the plugin, so it takes a while and uses up to about 2.6 GB of memory. For a Pi with less memory, build an offline bundle on a bigger Pi with `make pack` (`dist/*.tar`), copy it over and run the `install.sh` inside. The runtime image is 291 MB.

## Use

Other containers add one device line to their compose file:

```yaml
services:
  app:
    devices:
      - qpu-engine.local/gpu=0
```

Host programs source `/run/qpu-engine/env.sh` before they start. Install PyTorch from the CPU index:

```sh
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision
```

```python
import torch, torchvision, qpu_engine

model = torchvision.models.mobilenet_v2(weights="DEFAULT").eval()
calib = [torch.randn(1, 3, 224, 224) for _ in range(8)]  # use a few hundred real inputs in practice
qm, report = qpu_engine.quantize(model, calib)

cm = torch.compile(qm.to("qpu"), backend="qpu")
with torch.no_grad():
    y = cm(torch.randn(1, 3, 224, 224).to("qpu")).cpu()
```

How to pick a precision, code that keeps running on the CPU when the driver goes away, LLMs, the HTTP path and troubleshooting are covered in [docs/INTEGRATION.md](docs/INTEGRATION.md). While the management container is up, the same guide is at `http://127.0.0.1:4377/guide`.

To check status, install the `qpu-smi` command once and run it like `nvidia-smi`:

```sh
sudo make install-smi      # puts one small script in /usr/local/bin; sudo make uninstall-smi removes it
qpu-smi
watch -n 1 qpu-smi         # or qpu-smi -l 1
```

Without installing it, `. /run/qpu-engine/env.sh && qpu-smi` works in the current shell. To shut it down, run `docker compose stop`; it withdraws the driver and puts the Pi back the way it was.

## Limits

- It is usually slower than the CPU with 4 threads. See the tables above.
- fp16 CNNs do not have a compile path yet; they run op by op and use a fair amount of CPU. Use int8 or fp32 to save CPU.
- LLM decoding (Qwen2.5-0.5B int8) runs at 3.2 to 3.6 tokens/s.
- MiDaS, Whisper with 30 s input, Whisper fp16 and Qwen fp16 (out of device memory) do not run.
- Ops without a GPU kernel fall back to the CPU with a warning.

## Layout

| Folder | Contents |
|---|---|
| `src/supervisor/` | Supervisor: board detection, unsupported-board handling, unfolding and withdrawing the driver |
| `src/manager/` | Management service: device memory budget, tuner, HTTP API |
| `src/driver/` | PyTorch plugin (C++), the `qpu_engine` package and `qpu-smi` |
| `src/graph/` | Graph lowering, fusion and memory planning for the compile path |
| `src/libqpu/` | C library that talks to the v3d render node directly |
| `src/kernels/` | QPU kernel sources and dispatch planning |
| `src/asm/` | QPU assembler |

## License

MIT. The headers in `src/libqpu/include/drm/` are copies of Linux kernel UAPI headers and keep their own licenses.
