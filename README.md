# vla-lite

[![CI](https://github.com/MZUI3/vla-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/MZUI3/vla-lite/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)
![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-ee4c2c)
![LeRobot 0.6.1](https://img.shields.io/badge/LeRobot-0.6.1-f5b700)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

**VLA(Vision-Language-Action) 모델이 어디서 무엇을 계산하는지 측정하고, 그 결과로 무엇을 덜 계산해도 되는지 closed-loop로 검증하는 연구 레포.**

공개 VLA인 SmolVLA(약 4.5억 파라미터)를 LIBERO 시뮬레이션에서 해부한다. 모든 결론은 오프라인 지표가 아니라 **같은 에피소드를 다시 돌려 짝지어 비교한 closed-loop 성공률**로 낸다. 평가 하네스, 지연 주입, 구성요소별 양자화, 프로파일러, 통계는 직접 구현했다.

![구성요소별 비용과 민감도](docs/figures/overview.png)

## 한눈에 보기

- **가장 비싼 곳이 가장 덜 민감하다.** 추론 지연의 81%는 action expert의 반복 계산인데, 그 반복을 10회에서 1회로 줄여도(지연 199ms → 65ms), 가중치를 4비트로 낮춰도 성공률이 유지된다. 지연의 9%뿐인 언어 모델은 4비트에서 82.0% → 36.0%로 무너진다.
- **지연은 곧 성공률이다.** 추론 지연을 평가에 주입하면 200ms에서 6.5%p, 500ms에서 15.5%p가 떨어진다. 같은 모델이 GPU에 따라 75.5%짜리와 66.5%짜리가 된다.
- **오프라인 지표는 closed-loop를 대신하지 못한다.** 공개 체크포인트는 50스텝 뒤 행동까지 정확히 예측하지만, 그 chunk를 통째로 실행하는 기본 설정은 60.0%에 그친다. 실행 길이만 바꾸면 81.7%가 된다.
- **모델은 언어를 실제로 쓴다.** 지시를 지우면 1.5%가 되고, 같은 장면에서 다른 작업의 지시를 주면 84%가 그 지시를 따른다.
- **숫자를 읽는 기준을 먼저 쟀다.** 노이즈 시드만 바꿔도 200개 중 25개의 성공 여부가 뒤집힌다. 그래서 모든 비교에 신뢰구간과 짝지은 검정을 붙였고, 조건당 200개로 가려낼 수 없는 차이(약 6%p 이하)는 "차이 없음"이 아니라 "구분되지 않음"으로 적었다.

<details>
<summary><b>English summary</b></summary>

**vla-lite** measures where a Vision-Language-Action model spends its computation and tests, in closed loop, which of that computation can be removed. The subject is SmolVLA (~450M parameters) on the four LIBERO suites. Every claim is backed by paired closed-loop rollouts (same initial states and seeds), Wilson 95% confidence intervals and exact McNemar tests. The evaluation harness, latency injection, per-component quantization, stage profiler and statistics are implemented in this repository.

- **The public checkpoint's default setting underperforms the paper because of how actions are executed, not because of the model.** Executing all 50 predicted steps open-loop gives 60.0%; re-planning every 10 steps gives 81.7% on the same 120 episodes. The resulting baseline is 82.5% over 800 episodes (paper, same setting: 82.8).
- **About 80% of inference latency is the action expert's 10 flow-matching iterations**, not the larger language model.
- **Those iterations can be cut from 10 to 1** with no measurable loss (80.5% vs. 82.0% on 200 paired episodes) while latency drops from 199 ms to 65 ms.
- **Inference latency costs success.** Injecting 100 / 200 / 500 ms of latency gives 78.5 / 75.5 / 66.5%.
- **Only the language model breaks at 4-bit weights** (36.0%), although it accounts for 9% of latency. The action expert (80.5%) and vision encoder (78.5%) hold. 8-bit weights everywhere: 84.0%.
- **The policy does use language.** With an empty instruction success falls to 1.5%. On LIBERO-Goal, given another task's instruction, it performs the instructed task in 42 of 50 episodes. On LIBERO-Object it never does (0 of 25).
- **Noise floor.** Changing only the flow-matching noise seed flips 25 of 200 episode outcomes, so 200 episodes per condition cannot resolve differences below roughly 6 points.

Not done yet: combining fewer iterations with their actual latency (the direct test of "compression buys back what latency costs"), a second fine-tuned checkpoint, and real hardware. Details and limits are in [docs/results.md](docs/results.md) (Korean).

</details>

> **상태:** 2026년 10월에 시작해 기준선 확정과 1차 민감도 실험(반복 횟수, 지연, 양자화, 언어 지시)까지 정리했다. 하지 않은 것과 그 이유는 [한계와 다음 단계](#한계와-다음-단계)에 있다.

## 대상 시스템

```mermaid
flowchart LR
    obs["카메라 2대<br/>로봇 상태<br/>언어 지시"] --> vis["비전 인코더<br/>SigLIP · 86M<br/>지연의 10%"]
    vis --> lm["언어 모델<br/>SmolLM2 앞 16층<br/>지연의 9%"]
    lm -- "prefix<br/>(KV cache)" --> ex["action expert · 98M<br/>flow matching 10회 반복<br/>지연의 81%"]
    ex --> chunk["행동 chunk<br/>50스텝 (2.5초)"]
    chunk --> exec["앞 10스텝만 실행<br/>제어 주기 20Hz"]
    exec -- "다시 관측" --> obs
```

- **모델:** `lerobot/smolvla_libero` (SmolVLA를 LIBERO에 파인튜닝한 공개 체크포인트)
- **환경:** LIBERO 4개 suite(Spatial / Object / Goal / Long), suite마다 작업 10개
- **지연 수치:** RTX 5060 Ti에서 chunk 1회 추론 200ms 기준. 제어 한 스텝은 50ms다

## 결과

| | 결과 | 근거 |
|---|---|---|
| 1 | 공개 체크포인트의 기본 설정이 논문보다 낮은 원인은 모델이 아니라 실행 방식이다 | 실행 길이만 바꿔 60.0% → 81.7% |
| 2 | 새 기준선은 4개 suite 평균 82.5%다 | 800 에피소드 |
| 3 | 추론 지연의 약 80%는 action expert의 반복 계산이다 | GPU 2대에서 같은 비율 |
| 4 | 에피소드 결과는 수치 오차에도 뒤집힌다 | 노이즈 시드만 바꿔도 200개 중 25개 |
| 5 | 그 반복을 10회에서 1회로 줄여도 성공률이 유지된다 | 80.5% 대 82.0%, 지연 199ms → 65ms |
| 6 | 추론 지연은 성공률을 깎는다 | 200ms에서 -6.5%p, 500ms에서 -15.5%p |
| 7 | 4비트 양자화에 무너지는 것은 언어 모델뿐이다 | 36.0%. action expert와 비전 인코더는 유지 |
| 8 | 모델은 언어를 실제로 쓴다. 단, suite마다 다르다 | 지시를 바꾸면 Goal의 84%가 그 지시를 따름 |

5~8은 기준선과 같은 200개 에피소드를 조건마다 다시 돌려 짝지어 비교한 것이다. 표, suite별 수치, 한계는 [docs/results.md](docs/results.md).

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

같은 시드와 같은 초기 상태라도, 부동소수점 설정(TF32)만 다르면 120개 에피소드 중 9개의 성공 여부가 바뀐다. GPU가 다르면 60개 중 8개가 바뀐다. flow matching의 노이즈 시드만 바꾸면 200개 중 25개가 바뀐다. 방향은 대칭이라(개선 13 / 악화 12) 성공률은 거의 같다.

같은 PC에서 같은 설정으로 다시 돌리면 40개 모두 성공 여부가 같고, 38개는 스텝 수까지 같다.

그래서 이 레포의 짝지은 비교는 같은 PC, 같은 수치 설정의 실행끼리만 하고, 뒤집힌 개수가 아니라 한쪽으로 치우친 정도를 본다. 조건당 200개로는 대략 6%p보다 작은 차이를 가려내지 못한다는 것도 여기서 나온다.

### 5. 지연의 80%인 반복 계산은 10회에서 1회로 줄여도 성공률이 유지된다

![반복 횟수별 지연과 성공률](docs/figures/flow_steps.png)

- flow matching의 denoise 반복을 10 → 5 → 3 → 2 → 1회로 줄여도, 어느 조건도 기준선과 구분되지 않는다. 네 조건을 합친 800개로 봐도 80.9% 대 82.0%다(p = 0.36).
- 추론 지연은 199ms에서 **65ms**로 줄어든다. 제어 스텝으로는 4스텝에서 2스텝이다.
- 1회에서는 65ms 가운데 43ms가 비전 인코더와 언어 모델이다. 다음 병목은 prefix로 옮겨간다.

### 6. 추론 지연은 성공률을 깎는다: 200ms에 6.5%p, 500ms에 15.5%p

![지연과 성공률](docs/figures/delay.png)

- 지금까지의 성공률은 시뮬레이터가 추론을 기다려 준 값이다. chunk가 늦게 도착하고 그동안 직전 chunk를 계속 실행하도록 지연을 주입했다.
- 같은 모델이 RTX 5060 Ti의 지연(200ms)에서는 75.5%, RTX 3060의 지연(500ms)에서는 66.5%가 된다. 이 범위에서는 100ms당 약 3%p씩 떨어진다.
- 긴 작업이 더 많이 잃는다. 500ms에서 LIBERO-Long은 70% → 48%다.

### 7. 4비트 양자화에 무너지는 것은 지연의 9%뿐인 언어 모델이다

![구성요소별 양자화](docs/figures/quantization.png)

- 구성요소 하나의 가중치만 낮은 비트로 바꿔 민감도를 쟀다(속도가 아니라 정밀도 손실만 측정).
- 8비트는 전체에 걸어도 손실이 없다. 4비트에서는 action expert(80.5%)와 비전 인코더(78.5%)가 기준선과 구분되지 않고, **언어 모델만 36.0%로 무너진다.**
- **가장 비싼 곳이 가장 덜 민감하다.** 지연의 81%인 action expert는 반복 1회에도 4비트에도 버틴다.
- 오프라인 오차는 어느 조건이 더 나쁜지는 맞히지만 무너지는 지점은 알려주지 못한다. 비전 4비트는 오차가 2.3배인데 3.5%p만 내려가고, 언어 모델 4비트는 3.3배인데 46%p가 내려간다.

### 8. 모델은 언어를 실제로 쓴다. 다만 suite마다 다르다

| 지시 | Spatial | Object | Goal | Long |
|---|---|---|---|---|
| 원본 | 80% | 84% | 94% | 70% |
| 빈 지시 | 0% | 4% | 0% | 2% |
| 다른 작업의 지시 (원래 작업 성공률) | 0% | 38% | 0% | 0% |

- 지시를 지우면 어느 suite에서도 작업을 하지 못한다(1.5%). "장면만 보고 할 일을 맞힐 것"이라는 실험 전 가설은 틀렸다.
- **LIBERO-Goal**(10개 작업이 같은 장면)에서 다른 작업의 지시를 주면, 원래 작업은 한 번도 하지 않고 **84%(42/50)가 지시받은 작업을 수행한다.**
- **LIBERO-Object**에서는 지시받은 물체를 옮긴 적이 없다(25개 중 0개). 지시가 틀려도 38%는 원래 물체를 옮긴다.
- 결과 7과 맞물린다. 언어 모델을 4비트로 만들면 Goal이 가장 크게(94% → 14%), Object가 가장 작게(84% → 64%) 떨어진다.

### 결과들이 만드는 그림

제어 주기는 20Hz(50ms)인데 chunk 1회 추론은 RTX 5060 Ti에서 200ms, RTX 3060에서 461ms다.

- **지연은 실제로 성공률을 깎는다** (결과 6). 82%는 추론을 기다려 준 값이고, 지연을 넣으면 GPU에 따라 75.5%나 66.5%가 된다.
- **그 지연의 대부분은 줄여도 되는 계산이다** (결과 3, 5, 7). 반복을 1회로 줄이면 지연이 1/3이 되고 성공률은 유지된다.
- **줄이면 안 되는 곳은 따로 있다** (결과 7, 8). 언어 모델은 지연의 9%뿐이지만 정밀도를 낮추면 지시를 따르는 능력부터 무너진다.

여기서 나오는 가설은 이렇다. **경량화의 가치는 모델 크기를 줄이는 데 있지 않고, 지연으로 잃는 성공률을 되찾는 데 있다.** 위 결과는 이 가설의 두 절반(지연이 성공률을 깎는다, 지연은 손실 없이 줄일 수 있다)을 따로 보인 것이다. 둘을 한 실험에서 함께 거는 직접 검증은 아직 하지 않았다([한계와 다음 단계](#한계와-다음-단계)).

## 측정 원칙

- **짝지은 비교:** 에피소드 k는 항상 초기 상태 k와 시드 1000+k로 시작한다. 조건을 바꿔도 같은 에피소드를 다시 돌리고, 기준선에서 실패하던 것이 성공으로(개선), 성공하던 것이 실패로(악화) 바뀐 수를 센다.
- **불확실성:** 성공률에는 Wilson 95% 신뢰구간을, 짝지은 비교에는 정확 McNemar 검정을 붙인다.
- **노이즈 바닥을 먼저 잰다:** 같은 설정의 재실행과 노이즈 시드 변경으로 "아무것도 바꾸지 않아도 뒤집히는 수"를 재고, 그보다 작은 차이는 결론으로 쓰지 않는다.
- **결과 파일 하나에서 표와 그래프까지:** 실행 하나가 `results/`에 에피소드 단위 기록을 남기고, 이 README의 그래프는 모두 그 파일에서 `scripts/make_figures.py`로 만든다. 파일 형식은 [results/README.md](results/README.md).
- **틀린 가설과 효과 없는 조건도 적는다:** 실험 전 가설이 틀린 경우(결과 8)와 차이가 없던 조건(해상도, 스텝 제한)을 그대로 남겼다.

## 연구 질문

| | 질문 | 핵심 실험 | 상태 |
|---|---|---|---|
| RQ1 | 언어는 실제로 행동을 바꾸는가? | LIBERO-Goal 지시 교체·제거, action expert의 토큰 그룹별 attention·KV ablation | 행동 실험 완료 (결과 8). 메커니즘 실험 예정 |
| RQ2 | 오차는 어디서 생기고 어떻게 쌓이는가? | 오프라인 오차 vs teacher-forced vs free-running, 구간별(접근·파지·이동·놓기) 민감도 | 오프라인과 closed-loop가 어긋나는 사례 2개 (결과 1, 7) |
| RQ3 | 계산은 어디에 쓰이고, 어디를 덜 써도 되는가? | 단계별 프로파일, 구성요소 × 기법(양자화·층·토큰·flow step) 민감도 지도 | 프로파일, 반복 횟수, 양자화 완료 (결과 3, 5, 7). 층·토큰 예정 |
| RQ4 | 지연은 성공률을 얼마나 깎고, 경량화는 얼마를 되찾는가? | 지연 주입 평가, chunk 실행 전략(그대로·앙상블·RTC) | 지연의 영향 측정 완료 (결과 6). 경량화와의 조합 예정 |

전체 계획과 방법론은 [PLAN.md](PLAN.md), 실험을 다시 돌리는 방법은 [docs/experiments.md](docs/experiments.md).

## 직접 만든 것

| 도구 | 하는 일 |
|---|---|
| 평가 하네스 ([eval_libero.py](src/vla_lite/eval_libero.py)) | LIBERO closed-loop 롤아웃. 에피소드 k는 항상 초기 상태 k와 시드 1000+k로 시작해서, 두 조건을 같은 시작점에서 짝지어 비교할 수 있다. 같은 PC와 같은 수치 설정에서 다시 돌리면 성공 여부가 재현된다(40개 중 40개). 에피소드마다 바로 기록해 중단 후 이어서 돈다 |
| 지연 주입 ([chunk_exec.py](src/vla_lite/chunk_exec.py)) | 추론 결과가 몇 스텝 늦게 도착하는 상황을 재현. 그동안 직전 chunk를 계속 실행하고, 도착한 chunk의 지난 행동은 버린다. 지연 0이면 기존 실행과 같다 |
| 구성요소별 양자화 ([quantize.py](src/vla_lite/quantize.py)) | 비전 인코더 / 언어 모델 / action expert 가운데 하나의 가중치만 낮은 비트로 반올림. 채널마다 오차가 가장 작은 범위를 탐색 |
| 지시 교체와 추종 판정 ([eval_libero.py](src/vla_lite/eval_libero.py)) | 지시를 지우거나 다른 작업의 지시로 바꾸고, 지시받은 작업의 목표에 도달했는지를 같은 장면에서 판정 |
| 짝지은 실험 실행기 ([run_experiments.py](scripts/run_experiments.py)) | 조건마다 기준선과 같은 에피소드를 다시 돌려, 개선·악화 수와 검정 결과를 표로 출력 |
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

GPU 없이 바로 해 볼 수 있는 것:

```bash
# 커밋된 결과 파일에서 표와 그래프를 다시 만든다
uv run python scripts/run_experiments.py --report-only
uv run python scripts/make_figures.py

# 지연 주입과 양자화의 단위 테스트 (CPU)
uv run pytest -q tests/test_chunk_exec.py tests/test_quantize.py
```

GPU와 시뮬레이터가 필요한 것:

```bash
# 결과 3: 단계별 지연
uv run python scripts/profile_smolvla.py --model lerobot/smolvla_libero

# 결과 1 (왼쪽): 오프라인 chunk 오차. 시뮬레이터 불필요
uv run python scripts/diag_offline_chunk_error.py --model lerobot/smolvla_libero

# 결과 1 (오른쪽): 설정을 하나씩 바꾼 closed-loop 비교
uv run python scripts/diag_eval_gap.py --conditions base nact10 nact1 obs256 long hfvla

# 결과 2: 기준선. 4개 suite × 10개 작업 × 20 에피소드, 95% Wilson 신뢰구간
uv run python scripts/eval_baseline.py --n-episodes 20 --n-action-steps 10

# 결과 5~8: 기준선과 같은 에피소드에서 설정 하나씩 변경 (조건당 200 에피소드)
uv run python scripts/run_experiments.py --groups check seed flow
uv run python scripts/run_experiments.py --groups delay quant lang

# 결과 5, 7의 짝: 반복 횟수별 지연, 양자화한 모델의 오프라인 오차
uv run python scripts/profile_smolvla.py --num-steps 1
uv run python scripts/diag_offline_chunk_error.py --quant lm:4
```

- `eval_baseline.py`에는 `--n-action-steps`를 반드시 지정한다. 지정하지 않으면 체크포인트 기본값(50)으로 돈다.
- 에피소드 단위 결과는 GPU와 수치 설정에 따라 달라진다(결과 4). 다른 PC에서 결과 5~8을 재현하려면 기준선부터 그 PC에서 다시 측정해야 짝지어 비교할 수 있다. 성공률 수준은 재현되지만 에피소드 하나하나가 같지는 않다.
- 조건별 설명과 예상 시간은 [docs/experiments.md](docs/experiments.md).

## 구조

```
src/vla_lite/     평가 하네스, 지연 주입, 양자화, 통계, 프로파일러, 데이터셋 리더
scripts/          설치·점검, 평가, 진단, 짝지은 실험, 파인튜닝, 그래프 생성
tests/            지연 주입과 양자화의 단위 테스트(CPU), 가짜 환경을 쓰는 통합 테스트(GPU)
results/          실험 결과 JSON (커밋 대상). 표와 그래프는 여기서 자동 생성
docs/             진단 기록(eval_gap.md), 실험 결과(results.md), 실험 재현 안내(experiments.md), 설치(SETUP.md), 그래프
```

## 한계와 다음 단계

**지금 결과로 말할 수 없는 것**

- **체크포인트 하나, 벤치마크 하나다.** 모든 결과는 `lerobot/smolvla_libero`와 LIBERO 시뮬레이션에서 나왔다. 직접 파인튜닝한 두 번째 모델로 같은 결과가 나오는지는 확인하지 않았다(학습 스크립트만 있고 돌리지 않았다). 실제 로봇 실험은 없다.
- **핵심 가설의 직접 검증이 없다.** "경량화가 지연으로 잃은 성공률을 되찾는다"는 반복 횟수와 지연을 따로 바꾼 결과에서 나온 가설이다. 둘을 함께 건 조건은 아직 돌리지 않았다.
- **양자화는 가중치를 반올림한 시뮬레이션이다.** 정밀도 손실에 대한 민감도만 재고 속도 이득은 재지 않았다. 활성값 양자화, 보정 데이터, 양자화 인식 학습도 쓰지 않았다. 그래서 "언어 모델은 4비트가 불가능하다"가 아니라 "같은 방식을 걸었을 때 언어 모델이 가장 약하다"까지만 말할 수 있다.
- **조건당 200 에피소드로는 약 6%p 이하의 차이를 가려내지 못한다.** "유지된다"는 "큰 하락은 없다"는 뜻이다.
- **지연 모델이 단순하다.** 추론 지연만 넣었고 카메라·통신 지연은 없다. chunk가 바뀌는 지점을 잇는 처리(시간 앙상블, RTC)도 하지 않았다.
- **실패의 내용을 보지 않았다.** 판정은 최종 목표 달성 여부뿐이고, 롤아웃 영상과 구간별(접근·파지·이동·놓기) 분석은 없다.

**다음 단계 (우선순위 순)**

1. **경량화 × 지연 조합:** 반복 1회 + 지연 2스텝 대 반복 10회 + 지연 4스텝. 기대되는 차이가 3%p 안팎이라 800 에피소드로 돌린다
2. **실행 길이:** 5 · 20 · 30스텝 (5스텝은 150개까지 돌았고 10스텝과 구분되지 않는다)
3. **두 번째 모델:** 공개 체크포인트와 같은 조건으로 직접 파인튜닝해 결과 5~8을 다시 확인
4. **prefix 줄이기:** 반복 1회에서는 지연의 2/3가 비전 인코더와 언어 모델이다. 시각 토큰 수, 언어 모델 층 수, 연속 chunk 사이의 prefix 재사용
5. **언어 경로의 메커니즘:** action expert의 토큰 그룹별 attention, 언어 토큰 KV ablation, 지시 변형(무작위 토큰, 바꿔 말하기)
6. **chunk 연결 방식:** 지연이 있을 때 시간 앙상블과 RTC가 성공률을 얼마나 지키는지

1~3은 코드가 준비돼 있고 명령은 [docs/experiments.md](docs/experiments.md)에 있다.

## 참고 문헌

- Shukor et al., [SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics](https://arxiv.org/abs/2506.01844), 2025. 대상 모델과 논문 보고치(Table 13)
- Liu et al., [LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning](https://arxiv.org/abs/2306.03310), 2023. 벤치마크
- Cadene et al., [LeRobot](https://github.com/huggingface/lerobot). 모델 구현, 체크포인트, 데이터셋(`lerobot/libero`)
- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), 2022. action expert의 생성 방식
- Black et al., [π0: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164), 2024. prefix + flow matching action expert 구조
- Zhao et al., [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705), 2023. action chunking과 시간 앙상블
- Black, Galliker, Levine, [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339), 2025. 추론 지연이 있을 때의 chunk 실행(RTC)
- Fei et al., [LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models](https://arxiv.org/abs/2510.13626), 2025. 언어 지시 변화에 대한 둔감성 보고(RQ1의 출발점)

## 환경과 라이선스

Python 3.12 · PyTorch 2.11 (CUDA 12.8) · LeRobot 0.6.1 · LIBERO · MuJoCo 3.8 · uv

코드는 [MIT 라이선스](LICENSE)다. 모델 체크포인트, LIBERO, LeRobot은 각자의 라이선스를 따른다.
