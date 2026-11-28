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

## LeRobot CLI 실행

`lerobot-eval` / `lerobot-train`을 직접 부르지 말고 래퍼로 실행한다. 래퍼가 아래 LIBERO 우회를 먼저 적용한다. 인자는 그대로 전달된다.

```bash
# 공식 LIBERO 파인튜닝 체크포인트로 closed-loop 평가 (작업 1개, 5 에피소드)
uv run python scripts/run_lerobot.py eval --policy.path=lerobot/smolvla_libero \
    --env.type=libero --env.task=libero_spatial --env.task_ids=[0] --rename_map=libero \
    --eval.n_episodes=5 --eval.batch_size=1 --output_dir=outputs/eval/spatial0
```

## 알려진 문제

### Windows: 경로에 한글이 있으면 LIBERO가 안 열림

`Error opening file '...\robosuite\models\assets\robots\panda\meshes\link0.stl'`이 나는데 파일은 실제로 있는 경우다. MuJoCo가 Windows에서 비ASCII 경로를 열지 못한다. 저장소를 영문 경로에 clone한다(예: `C:\dev\vla-lite`). 경로를 바꿀 수 없으면 venv만 영문 경로로 둔다.

```powershell
$env:UV_PROJECT_ENVIRONMENT = "C:\venvs\vla-lite"; uv sync
```

`check_env.py`가 이 경우를 `ASCII install path` 항목으로 잡아낸다.

### Windows: robosuite 1.4 import 실패

robosuite 1.4는 Windows에서 그대로는 import되지 않는다. `prepare_libero()`가 설치된 robosuite에 아래 수정을 적용한다. `check_env.py`, `smoke_libero.py`, `run_lerobot.py`가 모두 이 함수를 먼저 호출한다.

| 증상 | 원인 | 처리 |
|---|---|---|
| `No such file: C:\tmp\robosuite.log` | 로그 경로가 `/tmp`로 하드코딩됨 | `macros_private.py`로 파일 로그 끔 |
| `Could not find module ...\robosuite\utils\mujoco.dll` | DLL을 자기 폴더에서 찾음 | `mujoco` 패키지의 DLL 복사 |
| `invalid value for environment variable MUJOCO_GL: egl` | GPU 렌더링 기본값이 EGL을 강제 | `macros_private.py`로 끔 → glfw/WGL 렌더링(GPU 사용) |

`uv sync`가 robosuite를 다시 설치하면 위 수정이 사라지지만, 다음 실행 때 자동으로 다시 적용된다.

### Windows: `WinError 4551` / `operator torchvision::nms does not exist`

Windows **스마트 앱 컨트롤**(Smart App Control)이 서명되지 않은 DLL(`mujoco.dll`, torchvision 확장)을 막는 경우다. PyTorch 자체는 로드돼서 GPU 점검은 통과하는데, LeRobot import와 MuJoCo 렌더링만 실패하는 패턴이면 이 문제다.

같은 차단이 MuJoCo 쪽에서 `ImportError: DLL load failed while importing _specs`로 나타나기도 한다. 이 경우 시뮬레이터를 쓰는 스크립트(`smoke_libero.py`, `eval_baseline.py`, `diag_eval_gap.py`)는 돌지 않고, 정책 추론과 데이터셋만 쓰는 스크립트(`profile_smolvla.py`, `diag_offline_chunk_error.py`)는 돈다.

- 해결 1: Windows 보안 → 앱 및 브라우저 컨트롤 → 스마트 앱 컨트롤 → 끄기
- 해결 2: WSL2(Ubuntu)에서 `bash scripts/setup.sh`

### LIBERO가 처음 import될 때 경로를 묻는 문제

원본 LIBERO는 `~/.libero/config.yaml`이 없으면 `input()`으로 데이터셋 경로를 묻는다. 그래서 `vla_lite.libero_utils.ensure_libero_config()`가 import 전에 설정 파일을 미리 만든다. 다른 PC나 다른 venv에서 만든 설정(존재하지 않는 경로)도 자동으로 다시 쓴다.

### Windows에서 LIBERO 설치

LeRobot의 `libero` extra는 Linux에서만 `hf-libero`를 설치한다. 이 저장소는 `hf-libero`를 직접 의존성에 넣고, Windows에서 빌드되지 않는 EGL 헬퍼(`egl-probe`, `hf-egl-probe`)는 `pyproject.toml`의 `override-dependencies`로 Linux 전용으로 돌렸다. Windows에서는 MuJoCo가 EGL 대신 glfw/WGL로 렌더링한다.

### Linux 헤드리스 서버

모니터가 없는 서버에서는 EGL로 렌더링한다.

```bash
export MUJOCO_GL=egl
```
