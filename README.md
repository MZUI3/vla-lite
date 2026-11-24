# vla-lite

**VLA(Vision-Language-Action) 모델이 어디서 무엇을 계산하는지 측정하고, 그 결과로 무엇을 덜 계산해도 되는지 closed-loop로 검증하는 연구 레포.**

공개 VLA인 SmolVLA(약 4.5억 파라미터)를 LIBERO 시뮬레이션에서 해부하고, 성공률과 제어 주기를 함께 지키는 경량화를 찾는다. 평가 하네스, 프로파일러, 진단 도구는 직접 구현했다.

> 상태: 진행 중 (2026.10 ~ ). 아래 결과는 기반 구축과 기준선 확정 단계까지다. 경량화 실험은 아직 시작 전이다.

## 지금까지의 결과

### 1. 공개 체크포인트의 기본 설정은 논문 성능을 내지 못한다. 원인은 모델이 아니라 실행 방식이다

공식 LIBERO 체크포인트(`lerobot/smolvla_libero`)를 기본 설정으로 평가하면 LIBERO-Spatial 성공률이 64%다. 논문 보고치는 90%다. 원인을 추적해 closed-loop 실험으로 확인했다.

![오프라인 오차와 closed-loop 성공률](docs/figures/eval_gap.png)

- **원인:** 체크포인트의 설정값은 예측한 행동 50스텝(2.5초)을 관측 없이 통째로 실행한다(`n_action_steps=50`). 논문의 시뮬레이션 수치는 행동 하나를 실행할 때마다 다시 관측하고 추론한 결과다.
- **확인:** 같은 120개 에피소드에서 이 값만 50에서 10으로 바꾸면 성공률이 **60.0% → 81.7%** 로 오른다. 실패하던 30개가 성공으로, 성공하던 4개가 실패로 바뀐다(정확 McNemar 검정 p < 0.001).
- **왼쪽 그래프:** 학습 데이터에서는 모델이 50스텝 뒤 행동까지 정확하게 예측한다. 오차가 chunk 끝까지 평평하다.
- **오른쪽 그래프:** 그런데 그 chunk를 통째로 실행하면 실패한다. 문제는 예측 품질이 아니라 **피드백이 없다는 것**이다. 오프라인 지표는 좋은데 closed-loop는 실패하는 사례가, 경량화를 하기도 전에 나왔다.
- **재관측은 잦을수록 좋은 것이 아니다.** 매 스텝 재추론은 LIBERO-Long에서 10스텝 재추론보다 낮다(58% 대 73%). 실행 길이에는 최적 구간이 있다.

배제한 가설(스텝 제한, 제어 주기, 평가 코드)과 전체 추적 과정은 [docs/eval_gap.md](docs/eval_gap.md).

### 2. 새 기준선: 4개 suite 평균 82.5%

`n_action_steps=10`으로 4개 suite × 10개 작업 × 20 에피소드를 측정했다(RTX 5060 Ti).

| | Spatial | Object | Goal | Long | 평균 |
|---|---|---|---|---|---|
| 이 레포 (공개 체크포인트) | 80.5% | 89.5% | 89.5% | 70.5% | **82.5%** |
| 95% 신뢰구간 | 74.5~85.4 | 84.5~93.0 | 84.5~93.0 | 63.8~76.4 | 79.7~85.0 |
| 논문 (같은 실행 길이, Table 13) | 89 | 94 | 91 | 57 | 82.8 |

평균은 논문의 같은 조건과 거의 같다. 이후 모든 경량화 실험은 이 800개 에피소드와 같은 초기 상태에서 짝지어 비교한다.

### 3. 추론 지연의 약 80%는 큰 언어 모델이 아니라 작은 action expert에서 나온다

![추론 지연 분해](docs/figures/latency_breakdown.png)

- 파라미터 수는 언어 모델(약 205M)이 action expert(약 98M)의 두 배다. 지연은 반대다.
- action expert는 flow matching으로 같은 계산을 10번 반복한다. 그래서 첫 번째 경량화 대상은 VLM이 아니라 **반복 횟수와 반복 한 번의 비용**이다.
- GPU 두 대(RTX 3060, RTX 5060 Ti)에서 비율이 같다.

### 4. 에피소드 결과는 수치 오차에도 뒤집힌다

같은 시드와 같은 초기 상태라도, 부동소수점 설정(TF32)만 다르면 120개 에피소드 중 9개의 성공 여부가 바뀐다. GPU가 다르면 60개 중 8개가 바뀐다. 방향은 대칭이라 성공률은 거의 같다(81.7% 대 80.8%). 같은 PC에서 같은 설정이면 스텝 수까지 재현된다.

그래서 이 레포의 짝지은 비교는 같은 PC, 같은 수치 설정의 실행끼리만 하고, 뒤집힌 개수가 아니라 한쪽으로 치우친 정도를 본다.

### 결과들이 만드는 문제

제어 주기는 20Hz(50ms)인데 chunk 1회 추론은 RTX 5060 Ti에서 200ms, RTX 3060에서 461ms다.

- 매 스텝 재추론은 두 GPU 모두에서 실시간으로 불가능하다.
- 성공률이 가장 높았던 10스텝 재추론은 5060 Ti에서 실시간으로 가능하지만, 계산하는 동안 로봇은 이미 4스텝을 움직인다. 3060에서는 여유가 거의 없다.
- 위 성공률은 모두 시뮬레이터가 추론을 기다려 준 값이다.

**좋은 실행 길이는 정해져 있는데, 추론 지연이 그 길이를 실시간으로 쓰지 못하게 막는다.** 경량화의 가치는 모델 크기를 줄이는 데 있지 않고, 그 실행 길이를 실시간으로 가능하게 만드는 데 있다. 이후 실험은 이 관점으로 진행한다.

## 연구 질문

| | 질문 | 핵심 실험 | 상태 |
|---|---|---|---|
| RQ1 | 언어는 실제로 행동을 바꾸는가? | LIBERO-Goal 지시 교체·제거, action expert의 토큰 그룹별 attention·KV ablation | 예정 |
| RQ2 | 오차는 어디서 생기고 어떻게 쌓이는가? | 오프라인 오차 vs teacher-forced vs free-running, 구간별(접근·파지·이동·놓기) 민감도 | 첫 사례 확보 (결과 1) |
| RQ3 | 계산은 어디에 쓰이고, 어디를 덜 써도 되는가? | 단계별 프로파일, 구성요소 × 기법(양자화·층·토큰·flow step) 민감도 지도 | 프로파일 완료 (결과 3) |
| RQ4 | 지연은 성공률을 얼마나 깎고, 경량화는 얼마를 되찾는가? | 지연 주입 평가, chunk 실행 전략(그대로·앙상블·RTC) | 실행 길이의 영향 확인 (결과 1) |

전체 계획과 방법론은 [PLAN.md](PLAN.md). 다음에 돌릴 실험과 실행 순서는 [docs/experiments.md](docs/experiments.md).

## 직접 만든 것

| 도구 | 하는 일 |
|---|---|
| 평가 하네스 ([eval_libero.py](src/vla_lite/eval_libero.py)) | LIBERO closed-loop 롤아웃. 에피소드 k는 항상 초기 상태 k와 시드 1000+k로 시작해서, 같은 PC와 같은 수치 설정에서는 결과가 스텝 수까지 재현되고 두 조건을 같은 시작점에서 짝지어 비교할 수 있다. 에피소드마다 바로 기록해 중단 후 이어서 돈다 |
| 통계 ([stats.py](src/vla_lite/stats.py)) | 성공률의 Wilson 95% 신뢰구간, 짝지은 비교용 정확 McNemar 검정 |
| 단계별 프로파일러 ([profiling.py](src/vla_lite/profiling.py)) | 추론을 비전 인코더 / 언어 모델 prefix / denoise 반복으로 나눠 지연 측정 |
| 오프라인 chunk 오차 진단 ([diag_offline_chunk_error.py](scripts/diag_offline_chunk_error.py)) | 시뮬레이터 없이, 학습 데이터에서 chunk 안의 위치별 예측 오차 측정 |
| 평가 설정 비교 ([diag_eval_gap.py](scripts/diag_eval_gap.py)) | 설정을 하나씩만 바꿔 같은 에피소드에서 짝지어 비교 |
| 데이터셋 리더 ([libero_dataset.py](src/vla_lite/libero_dataset.py)) | LIBERO 학습 데이터를 parquet와 PyAV로 직접 읽음 |
| Windows 지원 ([libero_utils.py](src/vla_lite/libero_utils.py)) | LIBERO와 robosuite가 Windows에서 실패하는 문제 4가지를 자동으로 우회 |

하네스는 LeRobot의 `lerobot-eval`과 같은 초기 상태에서 비교해 검증했다. 2개 작업 × 5 에피소드 중 9개의 성공 여부가 같았고, 다른 1개는 flow matching의 초기 노이즈 차이로 본다.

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

설치 스크립트는 `uv`가 없으면 설치하고, `uv sync`로 Python 3.12 + PyTorch(CUDA 12.8) + LeRobot + LIBERO를 `.venv`에 맞춘 뒤 `scripts/check_env.py`로 환경을 점검한다. 의존성 버전은 `uv.lock`에 고정돼 있어 어느 PC에서든 같은 환경이 나온다. 자세한 설치와 문제 해결은 [docs/SETUP.md](docs/SETUP.md).

## 결과 재현

```bash
# 결과 3: 단계별 지연
uv run python scripts/profile_smolvla.py --model lerobot/smolvla_libero

# 결과 1 (왼쪽): 오프라인 chunk 오차. 시뮬레이터 불필요
uv run python scripts/diag_offline_chunk_error.py --model lerobot/smolvla_libero

# 결과 1 (오른쪽): 설정을 하나씩 바꾼 closed-loop 비교
uv run python scripts/diag_eval_gap.py --conditions base nact10 nact1 obs256 long hfvla

# 결과 2: 기준선. 4개 suite × 10개 작업 × 20 에피소드, 95% Wilson 신뢰구간
uv run python scripts/eval_baseline.py --n-episodes 20 --n-action-steps 10

# 그래프 다시 만들기
uv run python scripts/make_figures.py
```

`eval_baseline.py`에는 `--n-action-steps`를 반드시 지정한다. 지정하지 않으면 체크포인트 기본값(50)으로 돈다.

## 구조

```
src/vla_lite/     평가 하네스, 통계, 프로파일러, 데이터셋 리더
scripts/          설치·점검, 평가, 진단, 그래프 생성
results/          실험 결과 JSON (커밋 대상). 그래프는 여기서 자동 생성
docs/             진단 기록(eval_gap.md), 설치(SETUP.md), 그래프
configs/          실험 설정
```

## 진행 상황

- [x] 1. 기반: 환경 고정, 점검 스크립트, 평가 하네스, 프로파일러
- [ ] 2. 기준선: 공식 체크포인트 4개 suite 성공률·지연, 직접 파인튜닝 재현
  - [x] 기본 설정 성공률이 낮은 원인 진단과 closed-loop 확인 ([docs/eval_gap.md](docs/eval_gap.md))
  - [x] `n_action_steps=10` 기준선 측정 (4개 suite, 800 에피소드)
  - [ ] 직접 파인튜닝으로 재현
- [ ] 3. 해부: RQ1 언어 경로
- [ ] 4. 경량화 민감도: RQ3 + RQ2
- [ ] 5. 제어 주기: RQ4
- [ ] 6. 정리: 기술 리포트

## 환경

Python 3.12 · PyTorch 2.11 (CUDA 12.8) · LeRobot 0.6.1 · LIBERO · MuJoCo 3.8 · uv
