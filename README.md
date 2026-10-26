# vla-lite

SmolVLA를 LIBERO에서 파인튜닝·해부하고, **closed-loop 성공률과 제어 주기를 함께 지키는 VLA 특화 경량화**를 실험하는 레포.

> VLM 기준으로 멀쩡해도 VLA 성공률은 무너질 수 있다. 어디가 왜 민감한지 밝히고, 성공률과 제어 주기를 함께 지키는 경량화를 찾는다.

전체 계획은 [PLAN.md](PLAN.md).

## 빠른 시작

```bash
git clone https://github.com/MZUI3/vla-lite.git
cd vla-lite
```

**Windows (PowerShell)**
```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

**Linux / WSL2**
```bash
bash scripts/setup.sh
```

설치 스크립트는 `uv`가 없으면 설치하고, `uv sync`로 Python 3.12 + PyTorch(CUDA 12.8) + LeRobot + LIBERO를 `.venv`에 맞춘 뒤 `scripts/check_env.py`로 환경을 점검한다. 의존성 버전은 `uv.lock`에 고정돼 있어 어느 PC에서든 같은 환경이 나온다.

설치 후 첫 실행:

```bash
uv run python scripts/check_env.py       # GPU, PyTorch, LeRobot, LIBERO, MuJoCo 렌더링 점검
uv run python scripts/smoke_smolvla.py   # SmolVLA 로드 + 추론 지연·VRAM 측정
uv run python scripts/smoke_libero.py    # LIBERO 환경 1개 열어서 카메라 이미지 저장
```

자세한 설치·문제 해결은 [docs/SETUP.md](docs/SETUP.md).

## 구조

```
configs/          실험 설정
src/vla_lite/     평가·프로파일링·경량화 코드
scripts/          설치, 점검, 실행 진입점
results/          실험 결과(CSV/JSON, 그래프) — 커밋 대상
docs/             SmolVLA 구조 정리, 실험 노트
```

## 진행 상황

- [ ] 1. 환경 세팅: LeRobot + LIBERO, 사전학습 SmolVLA 실행
- [ ] 2. SmolVLA 해부: 구성요소별 지연·메모리 측정
- [ ] 3. 파인튜닝 + 기준 성능
- [ ] 4. VLA 특화 경량화
- [ ] 5. 정리
