# 오프라인 설치 묶음

다른 Raspberry Pi 4에 nightshift(qpu-engine) 관리 컨테이너를 빌드하지 않고 올리는 묶음이다. 레지스트리를 거치지 않고, 이미지 파일을 `docker load`로 올린다.

## 대상 Pi

- Raspberry Pi 4. Pi 5와 Pi 3은 지원하지 않는다. 올리면 미지원 상태로 뜬다.
- 64비트 Raspberry Pi OS(aarch64).
- Docker와 Compose v2. 다른 컨테이너를 CDI 한 줄로 붙이려면 Docker에서 CDI가 켜져 있어야 한다(Docker 28.3 무렵부터 기본값).
- 메모리: 관리 컨테이너 상한은 기본 512 MiB이고 `QPU_MEM_LIMIT`로 바꾼다. 상한을 300 MiB로 낮춰도 HTTP 경로로 int8 모델을 등록(보정 400장)하고 추론할 수 있었다.

## 설치

```sh
tar xf qpu-engine-<버전>-<커밋>.tar
cd qpu-engine-<버전>-<커밋>
./install.sh
```

`install.sh`는 체크섬을 확인하고, `docker load`, `docker compose up -d`를 거쳐 `/healthz`를 본다. 마지막 줄에 `driver: unfolded`가 나오면 끝이다. 지원하지 않는 기기면 `/healthz`가 503과 이유 코드를 돌려준다.

처음 설치하면 `data_owner_root` 경고가 뜬다. Docker가 `data` 폴더를 root 소유로 만들어서 관리 컨테이너가 1000:1000으로 바꿨다는 뜻이고, 동작에는 문제가 없다.

상태는 `. /run/qpu-engine/env.sh && qpu-smi`로 본다. `watch -n 1 qpu-smi`처럼 어느 셸에서나 쓰려면 묶음 안의 실행 스크립트를 한 번 설치한다: `sudo install -m 0755 qpu-smi /usr/local/bin/qpu-smi`. 내릴 때는 이 폴더에서 `docker compose stop`을 친다. 드라이버를 거두고 `/run/qpu-engine`과 `/run/cdi/qpu-engine.yaml`을 지운다.

## 쓰는 법

드라이버를 쓰는 쪽에는 PyTorch `2.15.0+cpu`(CPU 색인 `https://download.pytorch.org/whl/cpu`)와 Python 3.11 또는 3.13이 있어야 한다. 다른 조합이면 `plugin_unsupported`로 붙지 못하고 CPU로 돈다.

- 다른 컨테이너: compose의 `devices:`에 `qpu-engine.local/gpu=0` 한 줄을 넣는다.
- 호스트 프로그램: `. /run/qpu-engine/env.sh`를 불러온 뒤 실행한다.
- 코드:

  ```python
  import torch, torchvision
  import qpu_engine

  m = torchvision.models.mobilenet_v2(weights="DEFAULT").eval()
  m, report = qpu_engine.quantize(m, calib_batches)   # 보정 입력 텐서 목록
  cm = torch.compile(m.to("qpu"), backend="qpu")
  y = cm(x.to("qpu")).cpu()
  ```

- PyTorch 없이 HTTP로: `data/exchange/` 아래에 ONNX 파일과 입력 `.npy`를 두고 `http://127.0.0.1:4377`의 `POST /v1/models`(등록)와 `POST /v1/infer`(추론)를 부른다.

자세한 내용은 관리 컨테이너가 떠 있을 때 `http://127.0.0.1:4377/guide?lang=ko`(영어판은 `/guide`)에서 본다.
