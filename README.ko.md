# nightshift

[English](README.md) | 한국어

라즈베리파이 4의 내장 GPU로 PyTorch 추론을 돌리는 드라이버다. 추론을 GPU가 맡으니 CPU는 원래 하던 일을 계속할 수 있다.

## 왜 만들었나

라즈베리파이에서 무거운 AI 모델을 돌리면 CPU가 거기에 묶인다. Pi는 보통 다른 일도 함께 하고 있어서, 모델을 올리는 순간 그 일들이 밀리고 스로틀링이 걸린다. 이걸 해결하고 싶었다.

Pi를 쓰는 사람 대부분은 CLI 서버나 장비 컨트롤러로 쓰고 SSH로 접속한다. 그동안 화면을 그리라고 달린 내장 GPU(VideoCore VI, V3D)는 하는 일이 없다. nightshift는 이 GPU에 연산을 넘긴다.

이 GPU의 계산 성능은 CPU와 비슷하거나 조금 낮다. 그래도 추론 한 번에 드는 CPU 시간은 CPU ncnn 4스레드로 돌릴 때의 5분의 1에서 30분의 1로 줄었다. 같은 GPU를 Vulkan으로 쓸 때보다는 3~15배 빠르다.

Pi를 서버나 장비 컨트롤러로 꽤 바쁘게 돌리면서 AI도 같이 돌려야 하는 상황이라면 써 볼 만하다.

## 할 수 있는 것

- PyTorch에 장치 `qpu`가 생긴다. `cuda`나 `mps`처럼 `model.to("qpu")`로 옮겨 쓴다.
- `torch.compile(model, backend="qpu")`는 모델 전체를 GPU 작업 묶음으로 만들어 CPU가 끼어드는 일을 줄인다.
- `qpu_engine.quantize()`로 int8 추론을 한다. fp16과 fp32도 된다.
- Vulkan과 Mesa를 거치지 않는다. 직접 만든 어셈블러로 커널을 짓고 GPU(QPU)에 바로 낸다.
- Docker 컨테이너 하나가 드라이버를 펼치고, 컨테이너를 내리면 드라이버를 거둬 Pi를 원래 상태로 돌린다. 호스트에는 따로 고르는 `qpu-smi` 명령 말고는 아무것도 설치하지 않는다.
- PyTorch가 없는 프로그램은 ONNX 모델을 HTTP로 등록해서 추론한다.

저장소 이름은 nightshift지만 안의 드라이버와 패키지 이름은 `qpu-engine`, `qpu_engine`이고 PyTorch 장치 이름은 `qpu`다.

## 성능

모두 같은 Raspberry Pi 4(8 GB)에서 잰 값이다. 지연은 중앙값이고, GPU 쪽은 CPU 스레드를 1개만 썼다.

추론 1회에 드는 CPU 시간(int8)

| 모델 | CPU ncnn 4스레드 | CPU PyTorch 1스레드 | nightshift |
|---|---|---|---|
| MobileNetV2 224 | 149 ms | 165 ms | 7 ms |
| ResNet18 224 | 302 ms | 350 ms | 10 ms |
| YOLO26n 320 | 354 ms | 실패 | 30 ms |
| Whisper tiny 인코더 5초 | 585 ms | 507 ms | 116 ms |

CPU로 추론하면 이 시간만큼 다른 일이 CPU를 못 쓴다.

Vulkan(ncnn + Mesa v3dv)과 비교한 지연(fp32)

| 모델 | Vulkan | nightshift |
|---|---|---|
| MobileNetV2 224 | 458 ms | 114 ms |
| ResNet18 224 | 1423 ms | 511 ms |
| YOLO26n 320 | 1183 ms | 409 ms |
| Whisper tiny 인코더 5초 | 12303 ms | 844 ms |

CPU와 비교한 지연(int8)

| 모델 | PyTorch 1스레드 | PyTorch 4스레드 | ncnn 1스레드 | ncnn 4스레드 | nightshift |
|---|---|---|---|---|---|
| MobileNetV2 224 | 162 ms | 119 ms | 71 ms | 33 ms | 73 ms |
| ResNet18 224 | 350 ms | 118 ms | 134 ms | 87 ms | 391 ms |
| YOLO26n 320 | 실패 | 실패 | 167 ms | 98 ms | 306 ms |

속도만 놓고 보면 ncnn 4스레드가 가장 빠르다. nightshift는 모델에 따라 CPU 1스레드와 비슷하거나 더 느리다. 대신 그동안 CPU는 거의 쉰다.

### 실제 운영에서

다른 Pi 4(8 GB)의 NVR 서비스에서 YOLO26n int8(416×256)을 돌렸다.

- 전처리와 후처리를 합쳐 한 장에 234.5 ms가 걸렸다. 같은 Pi에서 CPU fp32 4스레드로는 259.6 ms였다.
- CPU는 1스레드만 썼다. 나머지 CPU로 카메라 2대의 ffmpeg 4개, 웹서버, CPU 쪽 분석을 같이 돌렸다.
- 27분 동안 이어서 돌렸고 스로틀링, 오류, GPU 리셋은 한 번도 없었다.

### 안정성

- GPU로 10분 동안 쉬지 않고 추론해도 스로틀링은 없었다. 최고 온도는 39.9°C였다.
- 호스트 프로그램, 다른 컨테이너, HTTP 클라이언트가 동시에 100번씩 추론했다. 300번 모두 따로 돌렸을 때와 결과가 같았다.
- GPU 작업이 멈추면 커널 드라이버가 1초쯤 뒤에 GPU를 리셋한다. 그 작업만 `QPUResetError`를 받고, 같은 프로세스에서 다음 추론을 이어 갈 수 있다.

## 요구 사항

| 항목 | 조건 |
|---|---|
| 기기 | Raspberry Pi 4 Model B. Pi 400과 CM4는 같은 칩이라 돌 수도 있지만 확인하지 않았다. Pi 5와 Pi 3 이하는 지원하지 않는다 |
| OS | 64비트 Raspberry Pi OS. KMS 그래픽 드라이버(`vc4-kms-v3d`, 기본값)가 켜져 있어야 한다 |
| Docker | Docker Engine, Compose v2, CDI(Docker 28.3 무렵부터 기본으로 켜져 있다) |
| 쓰는 쪽 PyTorch | `2.15.0+cpu`(CPU 색인), Python 3.11 또는 3.13 |
| 권한 | 호스트 프로그램을 돌리는 사용자가 `render` 그룹에 있어야 한다. Raspberry Pi OS 기본 사용자는 이미 들어 있다 |

## 설치

```sh
git clone https://github.com/jun-Bridge/nightshift.git
cd nightshift
docker compose up -d --build
curl -fsS http://127.0.0.1:4377/healthz
```

`driver.status`가 `unfolded`로 나오면 끝이다.

처음 빌드할 때는 PyTorch 휠을 받아 플러그인을 컴파일하느라 시간이 좀 걸리고, 메모리를 2.6 GB쯤 쓴다. 메모리가 작은 Pi라면 큰 Pi에서 `make pack`으로 오프라인 묶음(`dist/*.tar`)을 만들어 옮긴 뒤 안의 `install.sh`로 설치하면 된다. 운영 이미지는 291 MB다.

## 쓰는 법

다른 컨테이너에서는 compose에 장치 한 줄만 넣는다.

```yaml
services:
  app:
    devices:
      - qpu-engine.local/gpu=0
```

호스트 프로그램은 실행하기 전에 `. /run/qpu-engine/env.sh`를 불러온다. PyTorch는 CPU 색인에서 설치한다.

```sh
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision
```

```python
import torch, torchvision, qpu_engine

model = torchvision.models.mobilenet_v2(weights="DEFAULT").eval()
calib = [torch.randn(1, 3, 224, 224) for _ in range(8)]  # 실제로는 대표 입력 수백 장을 쓴다
qm, report = qpu_engine.quantize(model, calib)

cm = torch.compile(qm.to("qpu"), backend="qpu")
with torch.no_grad():
    y = cm(torch.randn(1, 3, 224, 224).to("qpu")).cpu()
```

정밀도 고르는 법, 드라이버가 내려가도 CPU로 계속 도는 코드, LLM, HTTP 경로, 문제 해결은 [docs/INTEGRATION.ko.md](docs/INTEGRATION.ko.md)에 있다. 관리 컨테이너가 떠 있으면 `http://127.0.0.1:4377/guide?lang=ko`에서도 볼 수 있다.

상태는 `qpu-smi`로 본다. 한 번 설치해 두면 `nvidia-smi`처럼 쓸 수 있다.

```sh
sudo make install-smi      # /usr/local/bin에 작은 스크립트 하나를 둔다. 지울 때는 sudo make uninstall-smi
qpu-smi
watch -n 1 qpu-smi         # 또는 qpu-smi -l 1
```

설치하지 않아도 `. /run/qpu-engine/env.sh && qpu-smi`로 지금 셸에서 볼 수 있다. 내릴 때는 `docker compose stop`을 쓴다. 드라이버를 거두고 Pi를 원래 상태로 돌린다.

## 한계

- 대개 CPU 4스레드보다 느리다. 위 표를 보고 판단하면 된다.
- fp16 CNN은 아직 compile 경로가 없다. 연산을 하나씩 GPU에 내는 방식으로 돌아서 CPU를 꽤 쓴다. CPU를 아끼려면 int8이나 fp32를 쓴다.
- LLM(Qwen2.5-0.5B int8) 디코딩은 초당 3.2~3.6 토큰이다.
- MiDaS, 30초짜리 Whisper 입력, Whisper fp16, Qwen fp16(장치 메모리 부족)은 돌지 않는다.
- GPU 커널이 없는 연산은 CPU가 대신 돌리고 경고를 띄운다.

## 구조

| 폴더 | 내용 |
|---|---|
| `src/supervisor/` | 감독 프로세스. 보드 탐지, 미지원 판정, 드라이버 펼치기와 거두기 |
| `src/manager/` | 관리 서비스. 장치 메모리 배분, 튜너, HTTP API |
| `src/driver/` | PyTorch 플러그인(C++), `qpu_engine` 패키지, `qpu-smi` |
| `src/graph/` | compile 경로의 그래프 변환, 융합, 메모리 계획 |
| `src/libqpu/` | v3d 렌더 노드를 직접 다루는 C 라이브러리 |
| `src/kernels/` | QPU 커널 소스와 디스패치 계획 |
| `src/asm/` | QPU 어셈블러 |

## 라이선스

MIT. `src/libqpu/include/drm/`의 헤더는 Linux 커널 uapi 사본이라 각 파일에 적힌 라이선스를 따른다.
