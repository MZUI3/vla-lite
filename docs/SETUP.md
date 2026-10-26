# 설치와 문제 해결

## 요구 사항

- NVIDIA GPU + 드라이버 570 이상 (CUDA 12.8 지원)
  - RTX 30xx(sm_86), RTX 50xx(sm_120) 모두 같은 CUDA 12.8 빌드로 동작
- Windows 11 또는 Linux / WSL2
- Git, 인터넷 (첫 실행 때 모델·LIBERO 에셋을 Hugging Face에서 받음)

Python, PyTorch, LeRobot은 따로 설치하지 않는다. `uv`가 `.python-version`(3.12)과 `uv.lock`을 보고 `.venv`에 맞춘다.

## 설치

```powershell
# Windows
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

```bash
# Linux / WSL2
bash scripts/setup.sh
```

수동으로 할 때:

```bash
uv sync                                   # 의존성 설치 (uv.lock 기준)
uv run python scripts/check_env.py        # 점검
```

## 점검 스크립트

| 스크립트 | 확인하는 것 |
|---|---|
| `scripts/check_env.py` | GPU 아키텍처가 torch 빌드에 들어있는지, bf16 matmul, LeRobot/SmolVLA import, LIBERO 설정·suite, MuJoCo 오프스크린 렌더링 |
| `scripts/smoke_smolvla.py` | `lerobot/smolvla_base` 로드, 구성요소별 파라미터 수, action chunk 1회 추론 지연, 최대 VRAM |
| `scripts/smoke_libero.py` | LIBERO 작업 1개 생성·리셋·스텝, 시뮬레이션 Hz, 카메라 이미지를 `outputs/`에 저장 |

## 알려진 문제

### Windows: `WinError 4551` / `operator torchvision::nms does not exist`

Windows **스마트 앱 컨트롤**(Smart App Control)이 서명되지 않은 DLL(`mujoco.dll`, torchvision 확장)을 막는 경우다. PyTorch 자체는 로드돼서 GPU 점검은 통과하는데, LeRobot import와 MuJoCo 렌더링만 실패하는 패턴이면 이 문제다.

- 해결 1: Windows 보안 → 앱 및 브라우저 컨트롤 → 스마트 앱 컨트롤 → 끄기
- 해결 2: WSL2(Ubuntu)에서 `bash scripts/setup.sh`

### LIBERO가 처음 import될 때 경로를 묻는 문제

원본 LIBERO는 `~/.libero/config.yaml`이 없으면 `input()`으로 데이터셋 경로를 묻는다. 그래서 `vla_lite.libero_utils.ensure_libero_config()`가 import 전에 설정 파일을 미리 만든다. 다른 PC나 다른 venv에서 만든 설정(존재하지 않는 경로)도 자동으로 다시 쓴다.

### Windows에서 LIBERO 설치

LeRobot의 `libero` extra는 Linux에서만 `hf-libero`를 설치한다. 이 레포는 `hf-libero`를 직접 의존성에 넣고, Windows에서 빌드되지 않는 EGL 헬퍼(`egl-probe`, `hf-egl-probe`)는 `pyproject.toml`의 `override-dependencies`로 Linux 전용으로 돌렸다. Windows에서는 MuJoCo가 EGL 대신 glfw/WGL로 렌더링한다.

### Linux 헤드리스 서버

모니터가 없는 서버에서는 EGL로 렌더링한다.

```bash
export MUJOCO_GL=egl
```
