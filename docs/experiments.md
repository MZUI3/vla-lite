# 실험 재현 안내

기준선(`n_action_steps=10`, 82.5%, 800 에피소드)을 확정한 뒤의 실험을 다시 돌리는 방법이다. 결과와 해석은 [results.md](results.md)에 있다.

모든 closed-loop 실험은 설정 하나만 바꾸고 기준선과 **같은 에피소드**(suite / 작업 / 초기 상태 / 시드)를 다시 돌려, 기준선 기록과 짝지어 비교한다. 에피소드 단위 결과는 GPU와 수치 설정이 같아야 비교할 수 있으므로([eval_gap.md](eval_gap.md)의 재현성 절), **기준선을 측정한 PC에서 돌린다.** 이 레포의 기록은 RTX 5060 Ti에서 나왔다. 다른 PC에서는 기준선(`eval_baseline.py`)부터 다시 측정한다.

> **진행 상태:** 1~6(`check`, `seed`, `flow`, `delay`, `quant`, `lang`)과 8(지연·오프라인 오차)은 끝났다. 7(`exec`)은 일부만 돌았고, 조합 실험과 9(파인튜닝)는 돌리지 않았다.
>
> 새 PC에서 처음 돌릴 때는 0단계(자체 점검)와 1단계(`check`)를 반드시 먼저 돌린다. 여기서 실패하면 뒤 단계는 돌리지 않는다.

## 아직 돌리지 않은 실험

코드는 준비돼 있다. 위에서부터 우선순위 순이고, 한 번에 하나씩 돌린다(동시에 돌리면 에피소드 기록의 지연 값이 부풀려진다).

```bash
# 1. 경량화가 지연으로 잃은 성공률을 되찾는가 (어림 2~3시간)
#    반복 1회는 65ms라 지연 2스텝, 기준선(반복 10회)은 200ms라 지연 4스텝.
#    기대되는 차이가 3%p 안팎이라 작업당 20개(800 에피소드)로 돌린다. delay4는 이미 있는 200개에 이어서 돈다.
uv run python scripts/run_experiments.py --adhoc steps1_delay2:num_steps=1,delay=2 delay4:delay=4 --n-episodes 20

# 2. 실행 길이 실험의 나머지 (어림 1.5~2시간). nact5는 Long suite부터 이어서 돈다
uv run python scripts/run_experiments.py --groups exec

# 3. 직접 파인튜닝 (아래 9절)
```

1번의 비교는 `--report-only` 표에서 `steps1_delay2`와 `delay4`의 성공률을 본다. 둘 다 같은 800개 에피소드의 기준선과 짝지어지므로, 기준선 대비 개선 / 악화 수의 차이로 읽는다.

GPU가 필요한 통합 테스트(`tests/test_run_episode_fake_env.py`)는 통과 기록을 남기지 못했다. CPU 단위 테스트(`test_chunk_exec.py`, `test_quantize.py`)는 CI에서 돈다.

## 0. 받기와 자체 점검 (5분)

```bash
git pull
uv sync
uv run pytest -q
```

테스트 30여 개가 모두 통과해야 한다. 이 가운데 `test_run_episode_fake_env.py`는 실제 모델을 GPU에 올려, 시뮬레이터 대신 가짜 환경에서 다음을 확인한다.

- 지연 0으로 돌린 새 실행 경로가 기존 경로와 **비트 단위로 같은 행동**을 내는가
- 같은 시드로 두 번 돌리면 같은 행동이 나오는가
- 지시를 바꾸면 행동이 바뀌는가, 다른 작업의 목표에 도달하면 에피소드가 끝나는가
- 양자화가 지정한 구성요소의 가중치만 바꾸는가

## 1~7. closed-loop 실험 (`scripts/run_experiments.py`)

```bash
uv run python scripts/run_experiments.py --groups check seed flow        # 약 3.5시간
uv run python scripts/run_experiments.py --groups delay quant            # 약 5시간
uv run python scripts/run_experiments.py --groups lang exec              # 약 4시간
uv run python scripts/run_experiments.py --report-only                   # 표만 다시 출력
```

기본값은 4개 suite × 10개 작업 × 초기 상태 0~4, 조건당 200개 에피소드다. 중단해도 같은 명령으로 이어서 돈다. 결과는 `results/exp/<조건>/`에 쌓인다. 시간은 기준선 측정 때의 에피소드당 시간(200개에 약 35~45분)으로 어림한 값이다.

| 순서 | 그룹 | 조건 | 답하려는 질문 | 예상 시간 |
|---|---|---|---|---|
| 1 | `check` | 기준선 재실행 2가지(기존 경로, 지연 0 경로), 각 40개 | 같은 PC에서 기준선이 그대로 재현되는가 | 15분 |
| 2 | `seed` | 노이즈 시드만 변경 | 노이즈만 달라도 에피소드가 몇 개나 뒤집히는가. 이후 모든 비교의 노이즈 바닥 | 40분 |
| 3 | `flow` | denoise 반복 10 → 5, 3, 2, 1 | 지연의 80%인 반복을 몇 번까지 줄여도 성공률이 유지되는가 (RQ3) | 2.5시간 |
| 4 | `delay` | 추론 지연 2, 4, 10스텝 (100, 200, 500ms) | 지연이 성공률을 얼마나 깎는가. 4스텝이 5060 Ti, 10스텝이 3060의 실제 지연 (RQ4) | 2시간 |
| 5 | `quant` | 전체 8비트 / 비전·언어 모델·action expert 각각 4비트 | 어느 구성요소가 낮은 정밀도에 약한가 (RQ3) | 3시간 |
| 6 | `lang` | 지시를 빈 문자열로 / 같은 suite의 다른 작업 지시로 | 모델이 언어를 실제로 쓰는가 (RQ1) | 1.5시간 |
| 7 | `exec` | 실행 길이 10 → 5, 20, 30 | 실행 길이의 최적 구간이 어디인가 | 2.5시간 |

하루에 다 돌리기는 어렵다. 우선순위는 표의 순서다. 첫 번째 명령(1~3)만 돌려도 첫 경량화 결과가 나온다.

### 결과에서 볼 것

- **`check`, `check_async`:** 둘 다 "same outcome 40/40"이 나와야 한다. `check_async`만 다르면 지연 주입 경로에 문제가 있는 것이니 `delay` 그룹을 돌리지 않는다. 스텝 수는 몇 개 달라도 된다(실제 결과: 38/40, 37/40. 1~4스텝 차이). `check`에서 달라진 개수가 "같은 설정을 두 번 돌렸을 때의 차이"다.
- **`seed`:** 성공률은 기준선과 비슷하고, "개선 / 악화" 수가 양쪽으로 비슷해야 한다. 이 수가 이후 실험을 읽는 기준이다.
- **`flow`:** 성공률이 꺾이기 시작하는 반복 횟수, suite별 차이(Long이 먼저 무너지는지).
- **`delay`:** 지연 0(기준선) → 2 → 4 → 10스텝에서 성공률이 어떻게 떨어지는지. 이것이 "지연 몇 ms가 성공률 몇 %p인가"의 답이다.
- **`quant`:** 4비트에서 가장 많이 떨어지는 구성요소. 아래 오프라인 오차와 나란히 놓고 본다.
- **`lang`:** suite별 차이가 핵심이다. 실험 전 가설은 "작업마다 장면이 다른 Spatial·Object에서는 지시를 지워도 성공률이 유지되고, 장면이 같고 목표만 다른 Goal에서는 무너진다"였다(결과: 틀렸다. 지시를 지우면 모든 suite에서 무너진다). `lang_wrong`은 "지시받은 다른 작업을 대신 수행한 횟수"도 출력한다.
- **`exec`:** 5스텝이 10스텝보다 나은지, 20스텝에서 얼마나 떨어지는지.

### 지연과 경량화를 묶는 추가 조건

반복 횟수마다 실제 지연을 제어 스텝(50ms)으로 올림해 함께 건다. RTX 5060 Ti에서 잰 값은 다음과 같다.

| 반복 | 추론 지연 | 지연 스텝 | 조건 |
|---|---|---|---|
| 10 | 199ms | 4 | `delay4` (실행함, 200개에서 75.5%) |
| 5 | 151ms | 4 | `steps5_delay4:num_steps=5,delay=4` |
| 3 | 106ms | 3 | `steps3_delay3:num_steps=3,delay=3` |
| 2 | 87ms | 2 | `steps2_delay2:num_steps=2,delay=2` |
| 1 | 65ms | 2 | `steps1_delay2:num_steps=1,delay=2` |

기준선에 지연 4스텝을 건 `delay4`와 비교하면 "경량화가 지연으로 잃은 성공률을 얼마나 되찾는가"가 나온다. 이 프로젝트의 핵심 그래프다. 먼저 돌릴 조건과 에피소드 수는 위 "아직 돌리지 않은 실험" 1번에 있다.

## 8. 시뮬레이터 없이 재는 것 (다른 실행과 겹치지 않게)

```bash
# 반복 횟수별 지연 (각 1분)
uv run python scripts/profile_smolvla.py --num-steps 5
uv run python scripts/profile_smolvla.py --num-steps 3
uv run python scripts/profile_smolvla.py --num-steps 2
uv run python scripts/profile_smolvla.py --num-steps 1

# 오프라인 chunk 오차 (각 5분). closed-loop 결과와 비교할 짝
uv run python scripts/diag_offline_chunk_error.py --quant all:8
uv run python scripts/diag_offline_chunk_error.py --quant vision:4
uv run python scripts/diag_offline_chunk_error.py --quant lm:4
uv run python scripts/diag_offline_chunk_error.py --quant expert:4
uv run python scripts/diag_offline_chunk_error.py --num-steps 5
uv run python scripts/diag_offline_chunk_error.py --num-steps 3
uv run python scripts/diag_offline_chunk_error.py --num-steps 2
uv run python scripts/diag_offline_chunk_error.py --num-steps 1
```

오프라인 오차는 학습 데이터 영상(약 2GB)을 처음 한 번 내려받는다. 오프라인 오차가 작은데 closed-loop 성공률이 떨어지는 조건이 있으면, 그것이 "VLM식 평가로는 VLA 경량화를 판단할 수 없다"는 주장의 직접 근거가 된다(RQ2).

## 9. 직접 파인튜닝 (가장 오래 걸림, 마지막에)

공개 체크포인트와 같은 조건(smolvla_base에서 시작, 전체 학습, 25,000스텝, batch 32)으로 직접 학습한다.

```bash
uv run python scripts/finetune_libero.py --smoke     # 20스텝. 데이터·학습·저장이 되는지 확인
uv run python scripts/finetune_libero.py             # 본 학습
uv run python scripts/finetune_libero.py --resume    # 중단 후 이어서
```

- `--smoke`가 끝까지 돌고 `outputs/train/smolvla_libero_repro_smoke/checkpoints/`에 폴더가 생기면 본 학습을 시작한다.
- 학습 시간은 재 보지 못했다. `--smoke`의 스텝당 시간에 25,000을 곱해 어림한다. 5,000스텝마다 저장한다.
- 메모리가 모자라면 `--batch-size 16`. 이 경우 공식 조건과 달라진다는 점을 결과에 적는다.
- 다른 실험과 동시에 돌리지 않는다.
- 학습한 모델은 아래로 평가해 기준선(82.5%)과 비교한다.

```bash
uv run python scripts/eval_baseline.py --model outputs/train/smolvla_libero_repro/checkpoints/025000/pretrained_model --n-action-steps 10 --n-episodes 20 --tag repro_nact10
```

## 결과 기록

실행 결과는 `results/`에 쌓이고 커밋 대상이다(형식은 [results/README.md](../results/README.md)). `outputs/`(체크포인트, 영상)는 커밋하지 않는다.

## 구현 방식 요약

| 실험 | 방식 |
|---|---|
| 지연 주입 | 추론 결과가 `delay` 스텝 뒤에 도착하고, 그동안 로봇은 직전 chunk를 계속 실행한다. 도착한 chunk의 앞 `delay`개 행동은 이미 지난 시점이라 버린다. 첫 chunk는 지연 없이 쓴다(로봇이 계획 없이 출발하지 않으므로). [chunk_exec.py](../src/vla_lite/chunk_exec.py) |
| 양자화 | 지정한 구성요소의 Linear·Conv 가중치를 출력 채널별 대칭 격자로 반올림한다(채널마다 오차가 가장 작은 범위를 탐색). 모델은 그대로 부동소수점으로 돌기 때문에 속도가 아니라 정밀도 손실만 측정한다. [quantize.py](../src/vla_lite/quantize.py) |
| 지시 교체 | 정책에 주는 글만 바꾸고, 성공 여부는 원래 작업의 목표로 판정한다. LIBERO-Goal은 10개 작업이 같은 장면을 쓰기 때문에, 지시받은 다른 작업의 목표에 도달했는지도 같은 환경에서 판정한다. Object와 Long은 지시받은 작업의 물체가 그 장면에 있는 경우에만 판정한다(Object 25개, Long 5개 에피소드). Spatial은 모든 작업의 목표가 같은 이름의 물체로 정의돼 있어 판정 결과에 의미가 없다 |
| 파인튜닝 | 공개 체크포인트의 `train_config.json`에서 읽은 설정을 그대로 명령으로 옮겼다. 옵티마이저와 스케줄러가 그 파일과 일치하는 것까지 확인했다 |

## 하지 않기로 한 것

- **`long` 조건의 Long suite:** Spatial에서 실패 20개 중 0개가 회복돼 결론이 났다. 그리고 수치 설정을 통일하면서, 이어서 돌린 에피소드는 예전 `base`와 짝지을 수 없게 됐다.
