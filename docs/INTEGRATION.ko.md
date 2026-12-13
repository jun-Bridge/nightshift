# 연동 설명서

[English](INTEGRATION.md) | 한국어

nightshift(드라이버 이름 qpu-engine)는 Raspberry Pi 4의 GPU(V3D)를 PyTorch 장치 `qpu`로 쓰게 해 준다. 관리 컨테이너가 올라오면 드라이버를 펼치고, 다른 프로그램은 거기에 붙어 `model.to("qpu")`로 GPU를 쓴다.

관리 컨테이너가 떠 있을 때 쓰는 주소는 아래와 같다.

- 이 설명서: `http://127.0.0.1:4377/guide?lang=ko` (영어판은 `/guide`)
- 펼침 상태와 붙는 방법: `http://127.0.0.1:4377/driver`
- HTTP 보조 경로 호출 모듈: `http://127.0.0.1:4377/qpu_client.py` (표준 라이브러리만 쓰는 파일 하나)
- API 명세: `http://127.0.0.1:4377/openapi.json`

## 1. 펼쳐졌는지 보기

```sh
curl -fsS http://127.0.0.1:4377/healthz | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['driver']['status'], d['driver']['version'])"
```

`unfolded`가 나오면 붙을 수 있다. 지원하지 않는 기기에서는 `/healthz`가 503과 이유 코드(9절)를 돌려준다.

## 2. 붙기

붙는 쪽에는 PyTorch `2.15.0+cpu`(CPU 색인 `https://download.pytorch.org/whl/cpu`)와 Python 3.11 또는 3.13이 있어야 한다. 다른 조합이면 `import qpu_engine`은 되지만 `torch.qpu.is_available()`이 False이고, 이유는 `plugin_unsupported`로 나온다. PyPI에 올라온 aarch64 PyTorch는 CUDA 빌드라서 맞지 않는다.

```sh
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision
```

다른 컨테이너는 compose의 `devices:`에 한 줄을 넣는다. 렌더 노드, 그룹, 드라이버 폴더(읽기 전용), 환경변수가 같이 들어온다.

```yaml
services:
  app:
    devices:
      - qpu-engine.local/gpu=0
```

`docker run`이면 `--device qpu-engine.local/gpu=0`을 준다. 이 장치는 `PYTHONPATH`를 `/run/qpu-engine/current/python`으로 덮어쓰니, 자기 경로가 필요하면 명령에서 `PYTHONPATH=/app:$PYTHONPATH`처럼 앞에 붙인다.

호스트 프로그램은 실행 전에 `env.sh`를 불러온다. 원래 있던 `PYTHONPATH`는 그대로 두고 앞에 붙인다.

```sh
. /run/qpu-engine/env.sh
python3 -c "import torch, qpu_engine; print(qpu_engine.__version__, torch.qpu.is_available())"
```

## 3. 첫 예제: int8로 바꿔 compile하기

기본은 int8이다. `qpu_engine.quantize`가 합성곱과 Linear를 int8로 바꾸고, `torch.compile(backend="qpu")`가 모델 전체를 GPU 작업 묶음으로 만든다. 3~5절과 7절 예제는 호스트에서도, CDI로 붙은 컨테이너에서도 똑같이 돈다.

```python
import torch
import torchvision
import qpu_engine

model = torchvision.models.mobilenet_v2(weights="DEFAULT").eval()
# 보정 입력: 실제로는 모델이 볼 입력에서 대표 표본 수백 장(권장 400장)을 고른다. 여기서는 형식만 보이려고 난수 8장을 쓴다.
calib = [torch.randn(1, 3, 224, 224) for _ in range(8)]
qm, report = qpu_engine.quantize(model, calib)
print("int8 레이어", len(report["quantized"]), "fp16으로 남긴 레이어", report["promoted"])

cm = torch.compile(qm.to("qpu"), backend="qpu")
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    y = cm(x.to("qpu")).cpu()
print(y.shape, "CPU 대신 실행:", qpu_engine.stats()["fallback"])
assert y.shape == (1, 1000)
```

처음 보는 입력 형상은 기본 타일로 바로 돈다. 관리 컨테이너가 GPU가 한가할 때 그 형상을 튜닝해 두고, 다음 실행부터 반영한다. compile 결과는 `~/.cache`에 남으니 다음 프로세스는 더 빨리 준비된다.

## 4. 정밀도 고르기

- int8(권장): 가장 빠르고 장치 메모리도 가장 적게 쓴다. CNN은 보정 입력으로 활성화 스케일을 정하고, 정확도가 크게 떨어지는 레이어는 알아서 fp16으로 남긴다(`report["promoted"]`). 시험한 CNN 세 개에서 라벨 정답률은 CPU fp32의 98% 이상이었다.
- fp16: 보정 데이터가 없거나 int8 정확도가 모자랄 때 쓴다. `model.half()`와 fp16 입력을 넣는다. fp16은 저장 정밀도이고, 계산은 하드웨어에 맞춰 한다. LLM에는 fp16 경로가 있다. CNN은 아직 compile 경로가 fp16 그래프를 만들지 못해서 연산마다 GPU에 내는 장치 경로(5절)로 돈다. 이때 `qpu compile: ops the graph layer could not lower run on the device path ...` 경고가 뜨고, fp32 compile보다 느릴 수 있다.
- fp32: 결과가 CPU와 거의 같아야 할 때 쓴다(로짓 최대 절대오차 1e-2 이하). int8보다 느리다.

```python
import torch
import torchvision
import qpu_engine

model = torchvision.models.mobilenet_v2(weights="DEFAULT").eval()
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    ref = model(x)
    y16 = torch.compile(model.half().to("qpu"), backend="qpu")(x.half().to("qpu")).float().cpu()
print("fp16 top-1 같음:", bool(y16.argmax() == ref.argmax()), "최대 차", float((y16 - ref).abs().max()))
assert y16.shape == (1, 1000)
```

## 5. 장치 경로: 모델 코드를 고치지 않고 옮기기

compile 없이 `.to("qpu")`만 해도 돈다. 이걸 장치 경로라고 부른다. 연산마다 GPU에 따로 내니 compile 경로보다 느리지만 모델 코드는 손댈 필요가 없다. GPU 커널이 없는 연산은 CPU가 대신 돌리고, 연산 이름마다 처음 한 번 경고한 뒤 횟수를 `qpu_engine.stats()["fallback"]`에 센다. `QPU_FALLBACK=0`을 주면 CPU로 돌리지 않고 오류를 낸다.

```python
import torch
import torchvision
import qpu_engine

model = torchvision.models.resnet18(weights="DEFAULT").eval()
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    ref = model(x)
    y = model.to("qpu")(x.to("qpu")).cpu()
print("최대 차", float((y - ref).abs().max()), "장치 메모리 몫", torch.qpu.mem_get_info()[1])
assert float((y - ref).abs().max()) <= 1e-2
```

## 6. 권장 코드: 드라이버가 없어도 도는 프로그램

관리 컨테이너를 내리면(`docker compose stop`) 붙어 있던 프로세스는 GPU를 반납한다. 그 뒤로 GPU 작업은 `QPUUnavailableError`를 내고, 새로 시작한 프로세스에서는 `import qpu_engine`이 `ImportError`를 낸다. CPU 쪽 모델을 남겨 두면 프로그램은 계속 돈다. 관리 컨테이너가 다시 올라오면 프로세스를 새로 시작할 때 다시 붙는다.

아래 코드는 드라이버가 펼쳐져 있든 아니든 돈다.

```python
import copy

import torch
import torchvision

try:
    import qpu_engine  # 펼쳐져 있지 않으면 ImportError
except ImportError:
    qpu_engine = None
unavailable = qpu_engine.QPUUnavailableError if qpu_engine is not None else ()


def pick_device() -> str:
    if qpu_engine is not None and torch.qpu.is_available():
        return "qpu"
    return "cpu"


cpu_model = torchvision.models.mobilenet_v2(weights="DEFAULT").eval()   # CPU 쪽 모델은 남겨 둔다
dev = pick_device()
model = copy.deepcopy(cpu_model).to(dev) if dev == "qpu" else cpu_model   # .to()는 제자리에서 옮기니 사본을 쓴다
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    try:
        y = model(x.to(dev))
    except unavailable:  # 드라이버를 거뒀거나 GPU를 반납함
        model, dev = cpu_model, "cpu"
        y = model(x)
print("장치", dev, tuple(y.shape))
```

## 7. LLM: generate

`transformers` 모델은 `quantize(model, weight_only=True)`로 가중치를 int8로 바꾸고, `.to("qpu")`로 옮긴 뒤 `generate()`를 부른다. 디코딩은 `forward`를 compile하고 고정 크기 캐시(`cache_implementation="static"`)를 쓸 때 가장 빠르다.

아래 예제는 내려받는 것 없이 돌도록 무작위 가중치로 작은 Qwen2를 만든다. 실제 모델은 `Qwen2ForCausalLM.from_pretrained(...)`로 받는 것만 다르고 나머지 순서는 같다. Qwen2.5-0.5B는 fp32로 올리면 2 GB이니, 메모리가 작은 Pi에서는 `torch_dtype=torch.bfloat16`으로 받은 뒤 바꾼다.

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
print(out.cpu().tolist(), "CPU 대신 실행:", qpu_engine.stats()["fallback"])
assert out.shape == (1, 16)
```

## 8. HTTP 보조 경로: PyTorch 없이 쓰기

PyTorch가 없거나 Python이 아닌 프로그램은 ONNX 모델을 관리 컨테이너에 등록하고 HTTP로 추론한다. 입력과 출력은 교환 폴더에 둔 `.npy` 파일로 주고받는다.

- 교환 폴더는 관리 컨테이너 compose 옆의 `data/exchange`다. 다른 컨테이너는 같은 호스트 폴더를 마운트한다. 요청에는 교환 폴더 기준 상대 경로만 쓴다.
- 입력 파일은 임시 이름(점으로 시작하거나 `.tmp`로 끝나는 이름)으로 다 쓴 뒤 최종 이름으로 `rename`하고, 그다음에 요청한다. `qpu_client.py`의 `put`과 `put_npy`가 이 순서대로 한다.
- 관리 서비스는 `data` 폴더 소유자 권한으로 돈다. 입력 파일은 그 사용자가 읽을 수 있어야 한다.

먼저 호출 모듈을 받는다. 받은 파일은 고치지 말고 그대로 프로젝트에 넣는다.

```sh
curl -fsS http://127.0.0.1:4377/qpu_client.py -o qpu_client.py
python3 -c "import qpu_client; print(qpu_client.VERSION)"
```

등록하고, 추론하고, 지운다. 교환 폴더 경로는 `QPU_EXCHANGE`로 준다. 아래 예제는 ONNX 파일을 만드느라 PyTorch를 쓰지만, `qpu_client`를 부르는 부분은 numpy만 있으면 된다.

```python
import os
from pathlib import Path

import numpy as np
import qpu_client

ex = Path(os.environ["QPU_EXCHANGE"])            # 예: <compose 폴더>/data/exchange
c = qpu_client.Client(exchange=ex)

# ONNX 만들기(PyTorch가 있는 곳에서 한 번). torch.onnx.export 기본 형식(가중치는 model.onnx.data)을 받는다.
import torch
import torchvision
(ex / "guide/cnn").mkdir(parents=True, exist_ok=True)
torch.onnx.export(torchvision.models.mobilenet_v2(weights="DEFAULT").eval(), (torch.randn(1, 3, 224, 224),),
                  str(ex / "guide/cnn/model.onnx"))

# 보정 입력: 실제로는 대표 입력 수백 장. .npy 하나가 모델 입력 하나다.
rng = np.random.default_rng(0)
for i in range(8):
    c.put_npy(f"guide/calib/{i:03d}.npy", rng.standard_normal((1, 3, 224, 224), dtype=np.float32))

try:
    c.delete("guide-mobilenet")                  # 같은 이름이 있으면 먼저 지운다
except qpu_client.QPUError as e:
    assert e.code == "not_found"
c.register("guide-mobilenet", "guide/cnn/model.onnx", calib="guide/calib")   # 기본 int8
view = c.wait("guide-mobilenet")
print("준비", view["status"], "fp16으로 남긴 레이어", view["promoted_layers"])

y = c.run("guide-mobilenet", rng.standard_normal((1, 3, 224, 224), dtype=np.float32))
print("출력", y.shape, y.dtype)
c.delete("guide-mobilenet")
assert y.shape == (1, 1000)
```

`run`은 입력을 교환 폴더에 쓰고, `POST /v1/infer`를 부르고, 출력을 읽어 오는 일을 한 번에 한다. 경로를 직접 주려면 `c.infer(모델, 입력 경로, 출력 경로)`를 쓴다. 다른 언어에서는 같은 순서로 HTTP를 직접 부르면 된다.

| 요청 | 본문 | 성공 |
|---|---|---|
| `POST /v1/models` | `{name, onnx, precision?: "int8"\|"fp16"\|"fp32", calib?}` | 202 `{name, status: "converting"}` |
| `GET /v1/models/{name}` | | 200 `{status: converting\|ready\|failed, error, promoted_layers, ...}` |
| `POST /v1/infer` | `{model, input, output}` | 200 `{latency_ms, gpu_ms}` |
| `DELETE /v1/models/{name}` | | 204 |

오류는 `{error, detail}` 형태다. 자주 보는 오류는 다음과 같다.

- 400 `bad_path`, `bad_shape`, `bad_input`(다 쓰지 않은 `.npy`)
- 404 `not_found`
- 409 `not_ready`, `name_exists`
- 422 `calibration_required`, `unsupported_ops`
- 503 `overloaded`(대기 32개 초과), `gpu_reset`. 잠시 뒤 다시 보내면 된다.
- 504 `timeout`

## 9. 상태 보기와 문제 해결

`qpu-smi`로 GPU 사용률, 붙은 프로세스, 관리 서비스 상태를 본다.

```sh
. /run/qpu-engine/env.sh
python3 -B -m qpu_smi --json | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['device']['util_pct'], d['manager']['health'])"
```

`watch`에서도 되는 `qpu-smi` 명령을 쓰려면 저장소에서 `sudo make install-smi`를 한 번 실행한다. `/usr/local/bin`에 실행 스크립트 하나를 둔다(`/run`은 noexec로 마운트되어 있어 거기에 둘 수 없다). 그 뒤로는 `qpu-smi`, `qpu-smi -l 1`, `watch -n 1 qpu-smi`가 모두 된다. 설치하지 않았으면 `env.sh`를 불러온 셸에서 `qpu-smi`를 친다.

| 증상 | 이유 코드·원인 | 할 일 |
|---|---|---|
| `/healthz` 503 | `no_v3d_render_node`, `unsupported_gpu`(Pi 4가 아님), `kernel_too_old` | 이 기기에서는 GPU를 쓸 수 없다. 6절의 권장 코드는 CPU로 돈다 |
| `/healthz` 503 | `data_not_writable`(비어 있지 않은 root 소유 `data`), `root_not_allowed`(`QPU_UID=0`) | `data` 소유자를 바꾸거나 `QPU_UID`를 고친다 |
| `/healthz` 503 | `reset_storm`(10분 안에 GPU 리셋 3회) | 문제를 일으킨 모델을 내리고 관리 컨테이너를 다시 올린다 |
| `torch.qpu.is_available()` False | `plugin_unsupported` | PyTorch와 Python 버전을 2절에 맞춘다 |
| 컨테이너 생성 실패 `unresolvable CDI devices` | 재부팅 뒤 관리 컨테이너보다 먼저 시작됨 | 관리 컨테이너가 올라온 뒤 `docker start <컨테이너>` |
| `--device qpu-engine.local/gpu=0`을 못 알아봄 | Docker의 CDI가 꺼져 있음(`docker info`에서 CDI 항목 확인) | CDI 대신 `/run/qpu-engine` 마운트, `/dev/dri/renderD128` 장치, 렌더 그룹, `PYTHONPATH`와 `QPU_RENDER_NODE`를 직접 준다 |
| `docker compose up` 실패 | 호스트에 `/dev/dri`가 없음 | v3d 드라이버가 올라온 Pi 4인지 확인한다 |

GPU 작업이 멈추면 커널 드라이버가 GPU를 리셋하고, 그때 돌던 작업만 `QPUResetError`를 받는다. 같은 입력으로 다시 부르면 된다.

## 10. 내리기

관리 컨테이너 compose 폴더에서 `docker compose stop`을 친다. 붙어 있는 프로세스에 반납을 알리고, 드라이버 폴더(`/run/qpu-engine`)와 CDI 명세(`/run/cdi/qpu-engine.yaml`)를 지운다. 호스트에 다른 흔적은 남지 않는다.
