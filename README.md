# vla-lite

SmolVLA를 LIBERO에서 해부하고, 그 이해를 근거로 **closed-loop 성공률과 제어 주기를 함께 지키는 VLA 특화 경량화**를 찾는 연구 레포.

> VLA가 어디서 무엇을 계산하는지 측정하고, 그 결과로 무엇을 덜 계산해도 되는지 closed-loop로 증명한다.

## 연구 질문

| | 질문 | 핵심 실험 |
|---|---|---|
| RQ1 | 언어는 실제로 행동을 바꾸는가? | LIBERO-Goal 지시 교체·제거, action expert의 토큰 그룹별 attention·KV ablation |
| RQ2 | 오차는 어디서 생기고 어떻게 쌓이는가? | 오프라인 오차 vs teacher-forced vs free-running, 구간별(접근·파지·이동·놓기) 민감도 |
| RQ3 | 계산은 어디에 쓰이고, 어디를 덜 써도 되는가? | 단계별 프로파일, 구성요소 × 기법(양자화·층·토큰·flow step) 민감도 지도 |
| RQ4 | 지연은 성공률을 얼마나 깎고, 경량화는 얼마를 되찾는가? | 지연 주입 평가, chunk 실행 전략(그대로·앙상블·RTC) |

전체 계획과 방법론은 [PLAN.md](PLAN.md).

## 빠른 시작

```bash
git clone https://github.com/MZUI3/vla-lite.git
cd vla-lite
```

> Windows에서는 **영문으로만 된 경로**에 clone한다(예: `C:\dev\vla-lite`). MuJoCo가 한글 경로를 열지 못한다.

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

# 공식 LIBERO 체크포인트로 closed-loop 평가 (LeRobot CLI는 이 래퍼로 실행, PowerShell에서는 한 줄로)
uv run python scripts/run_lerobot.py eval --policy.path=lerobot/smolvla_libero \
    --env.type=libero --env.task=libero_spatial --env.task_ids=[0] --rename_map=libero \
    --eval.n_episodes=5 --eval.batch_size=1 --output_dir=outputs/eval/spatial0
```

자세한 설치·문제 해결은 [docs/SETUP.md](docs/SETUP.md).

## 평가

```bash
# 4개 suite × 10개 작업 × 50 에피소드, 작업·suite별 성공률과 95% Wilson 신뢰구간
uv run python scripts/eval_baseline.py --model lerobot/smolvla_libero --n-episodes 50 --n-action-steps 10
```

> **`--n-action-steps`를 반드시 지정한다.** 체크포인트 기본값(50)은 예측한 chunk 50스텝을 관측 없이 통째로 실행하는 설정이고, 이 조건에서 LIBERO-Spatial 성공률은 64%로 논문 보고치(90%, 매 스텝 재추론)보다 크게 낮다. 원인 추적은 [docs/eval_gap.md](docs/eval_gap.md).

- 직접 만든 하네스([src/vla_lite/eval_libero.py](src/vla_lite/eval_libero.py))로 돌린다. 처리 순서는 `lerobot-eval`과 같고, 에피소드 k는 항상 LIBERO 초기 상태 k와 시드 1000+k로 시작한다. 그래서 같은 설정이면 결과가 에피소드 단위로 재현되고, 두 모델을 같은 초기 상태에서 짝지어 비교할 수 있다.
- 에피소드가 끝날 때마다 `results/eval/<tag>/episodes.jsonl`에 기록한다. 중단 후 다시 실행하면 이어서 돈다. 끝나면 `summary.json`을 만든다.

## 구조

```
configs/          실험 설정
src/vla_lite/     평가·프로파일링·경량화 코드
scripts/          설치, 점검, 실행 진입점
results/          실험 결과(CSV/JSON, 그래프) — 커밋 대상
docs/             SmolVLA 구조 정리, 실험 노트
```

## 진행 상황

- [ ] 1. 기반: 환경, 점검 스크립트, 평가 래퍼, 프로파일러 (LIBERO 롤아웃·SmolVLA 추론 동작 확인)
- [ ] 2. 기준선: 공식 체크포인트 4개 suite 성공률·지연, 직접 파인튜닝 재현
  - 기본 설정 성공률이 낮은 원인 진단: chunk 실행 길이 ([docs/eval_gap.md](docs/eval_gap.md)). closed-loop 확인 실험은 남아 있음
- [ ] 3. 해부: RQ1 언어 경로
- [ ] 4. 경량화 민감도: RQ3 + RQ2
- [ ] 5. 제어 주기: RQ4
- [ ] 6. 정리: 기술 리포트, 핵심 그래프
