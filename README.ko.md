# vla-lite

[English](README.md) | 한국어

vla-lite는 SmolVLA가 LIBERO 벤치마크에서 추론 시간을 어디에 쓰는지 측정하고, 그 계산 가운데 어느 부분을 줄여도 closed-loop 성공률이 떨어지지 않는지 확인하는 저장소입니다. SmolVLA는 파라미터가 약 4.5억 개인 VLA(vision-language-action) 모델입니다. 평가 대상은 공개 체크포인트 `lerobot/smolvla_libero`입니다. 모델, 체크포인트, 시뮬레이터는 LeRobot과 LIBERO에서 가져왔고, 평가 하네스, 지연 주입, 구성요소별 가중치 양자화, 단계별 프로파일러, 통계는 이 저장소에 들어 있습니다.

조건을 바꿀 때마다 기준선과 같은 에피소드(같은 초기 상태, 같은 시드)를 다시 돌리고, Wilson 95% 신뢰구간과 정확 McNemar 검정으로 비교합니다. 아래 closed-loop 수치는 모두 RTX 5060 Ti에서 측정했습니다.

![구성요소별 지연 비중과 4비트 민감도](docs/figures/overview.png)

## 결과

| | 실험 | 결과 |
| --- | --- | --- |
| 1 | chunk당 실행 스텝 수(`n_action_steps`) | 같은 120개 에피소드에서 체크포인트 기본값 50은 60.0%, 10은 81.7% |
| 2 | `n_action_steps=10` 기준선 | 800개 에피소드에서 82.5% (SmolVLA 논문 Table 13의 같은 설정은 82.8) |
| 3 | 단계별 지연 | chunk 1회 추론은 200ms. 그중 81%가 action expert의 denoise 10회 |
| 4 | 실행 간 변동 | 노이즈 시드만 바꿔도 200개 에피소드 중 25개의 성공 여부가 바뀜 |
| 5 | denoise 반복 10회 → 1회 | 82.0% → 80.5% (p = 0.66), 지연 199ms → 65ms |
| 6 | 추론 지연 주입 | 100ms에서 78.5%, 200ms에서 75.5%, 500ms에서 66.5% |
| 7 | 구성요소 하나씩 4비트 가중치 | action expert 80.5%, 비전 인코더 78.5%, 언어 모델 36.0% |
| 8 | 지시 제거와 교체 | 빈 지시는 1.5%. LIBERO-Goal에서는 50개 중 42개가 바꿔 준 지시의 작업을 수행 |

5~8번은 조건당 200개 에피소드(4개 suite × 작업 10개 × 초기 상태 5개)를 씁니다. 이 200개의 기준선 성공률은 82.0%입니다. 전체 표, suite별 수치, 한계는 [docs/results.md](docs/results.md)와 [docs/eval_gap.md](docs/eval_gap.md)에 있습니다.

### 1. 실행 길이와 기준선

![오프라인 chunk 오차와 closed-loop 성공률](docs/figures/eval_gap.png)

- `lerobot/smolvla_libero`를 기본 설정으로 평가하면 LIBERO-Spatial 성공률이 64%입니다. 논문 보고치는 90%입니다. 기본 설정에서는 예측한 50스텝(2.5초)을 모두 실행한 뒤에야 다시 관측합니다. 논문의 시뮬레이션 수치는 행동 하나를 실행할 때마다 다시 예측해서 얻은 것입니다.
- `n_action_steps`만 50에서 10으로 바꾸면 같은 120개 에피소드(LIBERO-Spatial과 LIBERO-Long, 각각 작업 3개 × 에피소드 20개)에서 성공률이 60.0%에서 81.7%로 오릅니다. 30개가 실패에서 성공으로, 4개가 성공에서 실패로 바뀝니다(p < 0.001).
- 학습 데이터에서는 예측한 chunk의 49번째 스텝이 첫 스텝만큼 정확합니다(왼쪽 그래프). 따라서 실패는 피드백 없이 chunk를 실행하는 데서 나옵니다(오른쪽 그래프).
- 매 스텝 다시 예측하면 LIBERO-Long 성공률이 10스텝마다 예측할 때보다 낮습니다(58% 대 73%).
- 스텝 제한, 제어 주기, 평가 코드, 렌더링 해상도도 확인했지만 주원인이 아니었습니다. 기록은 [docs/eval_gap.md](docs/eval_gap.md)에 있습니다.

아래 실험의 기준선은 `n_action_steps=10`, 4개 suite × 작업 10개 × 에피소드 20개입니다.

| | Spatial | Object | Goal | Long | 평균 |
| --- | --- | --- | --- | --- | --- |
| 이 저장소 | 80.5% | 89.5% | 89.5% | 70.5% | 82.5% |
| 95% 신뢰구간 | 74.5~85.4 | 84.5~93.0 | 84.5~93.0 | 63.8~76.4 | 79.7~85.0 |
| 논문 Table 13 (10스텝) | 89 | 94 | 91 | 57 | 82.8 |

### 2. 단계별 지연

![GPU 두 대의 단계별 지연](docs/figures/latency_breakdown.png)

- 파라미터 수는 언어 모델이 action expert의 약 두 배입니다(205M과 98M). 그런데 action expert는 chunk마다 10회 실행되어, 두 GPU 모두에서 지연의 79~81%를 차지합니다.
- 제어 주기는 50ms(20Hz)입니다. chunk 1회 추론은 RTX 5060 Ti에서 200ms, RTX 3060에서 461ms가 걸립니다.

### 3. 실행 간 변동

- 같은 PC에서 같은 설정으로 기준선을 다시 돌리면 40개 에피소드 모두 성공 여부가 같고, 38개는 스텝 수까지 같습니다.
- 시드가 같아도 TF32를 켜면 120개 중 9개의 성공 여부가 바뀌고, GPU가 다르면 60개 중 8개가 바뀝니다.
- flow matching의 노이즈 시드만 바꾸면 200개 중 25개가 바뀝니다(개선 13개, 악화 12개). 성공률은 82.5% 대 82.0%로 거의 같습니다.
- 그래서 같은 PC, 같은 수치 설정에서 돌린 실행끼리만 비교합니다. 바뀌는 에피소드가 25개 안팎일 때 p < 0.05가 되려면 한쪽으로 18개 이상 쏠려야 하므로, 조건당 200개로는 약 6%p보다 작은 차이를 가려낼 수 없습니다. 아래에서 성공률이 유지된다는 말은 큰 하락이 없다는 뜻입니다.

### 4. denoise 반복 횟수

![반복 횟수별 지연과 성공률](docs/figures/flow_steps.png)

- 반복이 5, 3, 2, 1회일 때 성공률은 83.0%, 78.0%, 82.0%, 80.5%입니다. 어느 조건도 기준선과 유의한 차이가 없습니다(p = 0.79, 0.10, 1.00, 0.66). 네 조건을 합치면 80.9% 대 82.0%입니다(p = 0.36).
- 지연은 199ms에서 65ms로 줄어듭니다. 제어 스텝으로는 4스텝에서 2스텝이 됩니다.
- 1회일 때는 65ms 중 43ms를 비전 인코더와 언어 모델이 차지합니다.

### 5. 추론 지연

![주입한 지연과 성공률](docs/figures/delay.png)

- 위 실험에서는 시뮬레이터가 추론을 기다려 줍니다. 지연을 주입하면 chunk가 요청 시점보다 `delay` 제어 스텝 늦게 도착합니다. 그동안은 직전 chunk를 계속 실행하고, 새 chunk에서 이미 지난 시점의 행동은 버립니다.
- 지연 0, 100, 200, 500ms에서 성공률은 82.0%, 78.5%, 75.5%, 66.5%입니다. 200ms(p = 0.015)와 500ms(p < 0.001)의 하락은 유의하고, 100ms의 하락은 유의하지 않습니다(p = 0.23).
- 200ms는 RTX 5060 Ti에서 잰 지연입니다. 500ms는 RTX 3060의 지연(461ms)을 제어 스텝 단위로 올림한 값입니다.
- 500ms에서 LIBERO-Long은 70%에서 48%로, 나머지 세 suite는 86.0%에서 72.7%로 떨어집니다.

### 6. 가중치 양자화

![양자화한 구성요소별 오프라인 오차와 closed-loop 성공률](docs/figures/quantization.png)

- 구성요소 하나의 Linear·Conv 가중치만 채널별 격자로 반올림하고 나머지는 그대로 둡니다. 모델은 계속 부동소수점으로 실행되므로, 이 실험은 정밀도 손실에 얼마나 민감한지만 재고 속도는 재지 않습니다.
- 모든 구성요소를 8비트로 바꾸면 84.0%입니다(p = 0.34).
- 4비트에서는 action expert가 80.5%(p = 0.71), 비전 인코더가 78.5%(p = 0.30), 언어 모델이 36.0%(p < 0.001)입니다. 가중치의 상대 오차는 셋이 비슷합니다(0.10~0.13).
- 오프라인 chunk 오차는 조건의 순서를 closed-loop 결과와 같게 매기지만, 어디서 무너지는지는 보여 주지 못합니다. 비전 인코더 4비트는 오프라인 오차가 2.3배이고 성공률이 3.5%p 내려갑니다. 언어 모델 4비트는 오차가 3.3배이고 46%p 내려갑니다.
- 언어 모델이 4비트일 때 LIBERO-Goal은 94%에서 14%로, LIBERO-Object는 84%에서 64%로 떨어집니다.

### 7. 언어 지시

| 정책에 준 지시 | Spatial | Object | Goal | Long |
| --- | --- | --- | --- | --- |
| 원래 지시 | 80% | 84% | 94% | 70% |
| 빈 지시 | 0% | 4% | 0% | 2% |
| 다른 작업의 지시 (원래 작업의 성공률) | 0% | 38% | 0% | 0% |

- 지시를 비우면 200개 중 3개만 성공합니다.
- LIBERO-Goal은 작업 10개가 한 장면을 씁니다. 다음 작업의 지시를 주면 50개 중 42개에서 지시받은 작업을 수행하고, 원래 작업을 수행한 경우는 없습니다.
- LIBERO-Object에서 지시받은 물체가 장면에 있는 에피소드는 25개입니다. 정책은 그 물체를 한 번도 옮기지 않았고, 7개에서는 원래 물체를 옮겼습니다.
- 실험 전에는 작업마다 장면이 다른 suite(Spatial, Object)는 지시가 없어도 동작할 것으로 예상했습니다. 결과는 그렇지 않았습니다.

## 코드

| 파일 | 하는 일 |
| --- | --- |
| [src/vla_lite/eval_libero.py](src/vla_lite/eval_libero.py) | LIBERO closed-loop 롤아웃을 실행합니다. 에피소드 k는 항상 초기 상태 k와 시드 1000 + k로 시작합니다. 에피소드가 끝날 때마다 `episodes.jsonl`에 기록하므로 중단한 실행을 이어서 돌릴 수 있습니다. 지시를 바꾸는 기능과, 지시받은 작업의 목표에 도달했는지 판정하는 기능도 여기 있습니다 |
| [src/vla_lite/chunk_exec.py](src/vla_lite/chunk_exec.py) | 지연을 주입합니다. 지연이 0이면 기존 경로와 같은 방식으로 chunk를 실행합니다 |
| [src/vla_lite/quantize.py](src/vla_lite/quantize.py) | 비전 인코더, 언어 모델, action expert 중 하나의 가중치를 양자화합니다. 채널마다 클리핑 범위를 탐색합니다 |
| [src/vla_lite/stats.py](src/vla_lite/stats.py) | Wilson 신뢰구간과 정확 McNemar 검정을 계산합니다 |
| [src/vla_lite/profiling.py](src/vla_lite/profiling.py) | 비전 인코더, 언어 모델 prefix, denoise 반복의 지연을 잽니다 |
| [src/vla_lite/libero_dataset.py](src/vla_lite/libero_dataset.py) | LIBERO 학습 데이터(`lerobot/libero`)를 parquet와 영상 파일에서 읽습니다 |
| [src/vla_lite/libero_utils.py](src/vla_lite/libero_utils.py) | LIBERO와 robosuite가 Windows에서 실행되지 않는 문제 네 가지를 우회합니다 |
| [scripts/run_experiments.py](scripts/run_experiments.py) | 조건마다 기준선의 에피소드를 다시 돌리고 짝지은 비교를 출력합니다 |
| [scripts/eval_baseline.py](scripts/eval_baseline.py), [scripts/diag_eval_gap.py](scripts/diag_eval_gap.py) | 기준선을 측정합니다. 1절의 비교(설정을 하나씩 바꾸기)를 실행합니다 |
| [scripts/diag_offline_chunk_error.py](scripts/diag_offline_chunk_error.py) | 시뮬레이터 없이 학습 데이터에서 chunk 안의 위치별 예측 오차를 잽니다 |
| [scripts/make_figures.py](scripts/make_figures.py) | 이 README의 모든 그래프를 `results/`의 파일로 만듭니다 |

하네스는 LeRobot의 `lerobot-eval`과 같은 초기 상태에서 비교해 확인했습니다. 10개 에피소드(작업 2개 × 5) 중 9개의 성공 여부가 같았습니다.

## 설치

```bash
git clone https://github.com/MZUI3/vla-lite.git && cd vla-lite
bash scripts/setup.sh                                         # Linux / WSL2
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1    # Windows
```

설치 스크립트는 `uv`가 없으면 설치하고, `uv sync`(Python 3.12, CUDA 12.8용 PyTorch 2.11, LeRobot 0.6.1, LIBERO, MuJoCo)를 실행한 뒤 `scripts/check_env.py`로 환경을 점검합니다. 버전은 `uv.lock`에 고정되어 있습니다. Windows에서는 영문으로만 된 경로에 clone해야 합니다. MuJoCo가 한글 등 비ASCII 문자가 든 경로를 열지 못하기 때문입니다. 요구 사항과 알려진 문제는 [docs/SETUP.md](docs/SETUP.md)에 있습니다.

## 결과 재현

GPU 없이 할 수 있는 것:

```bash
uv run python scripts/run_experiments.py --report-only   # 커밋된 results/exp로 표 출력
uv run python scripts/make_figures.py                    # docs/figures/*.png(한국어)와 docs/figures/en/*.png
uv run pytest -q tests/test_chunk_exec.py tests/test_quantize.py
```

GPU와 시뮬레이터가 필요한 것:

```bash
uv run python scripts/profile_smolvla.py --model lerobot/smolvla_libero              # 2절
uv run python scripts/diag_offline_chunk_error.py --model lerobot/smolvla_libero     # 1절 왼쪽 그래프
uv run python scripts/diag_eval_gap.py --conditions base nact10 nact1 obs256 long hfvla   # 1절 오른쪽 그래프
uv run python scripts/eval_baseline.py --n-episodes 20 --n-action-steps 10           # 기준선, 800개 에피소드
uv run python scripts/run_experiments.py --groups check seed flow                    # 3절과 4절
uv run python scripts/run_experiments.py --groups delay quant lang                   # 5~7절
uv run python scripts/profile_smolvla.py --num-steps 1                               # denoise 1회일 때의 지연
uv run python scripts/diag_offline_chunk_error.py --quant lm:4                       # 언어 모델 4비트의 오프라인 오차
```

- `eval_baseline.py`에는 `--n-action-steps`를 지정해야 합니다. 지정하지 않으면 체크포인트 기본값 50으로 실행됩니다.
- 에피소드 하나하나의 결과는 GPU와 수치 설정에 따라 달라집니다(3절). 다른 PC에서는 기준선부터 그 PC에서 측정하고 그 기준선과 비교합니다.
- 실행마다 `results/` 아래에 `episodes.jsonl`과 `meta.json`이 생깁니다. 필드 설명은 [results/README.md](results/README.md)에, 조건별 설명과 실행 시간은 [docs/experiments.md](docs/experiments.md)에 있습니다.

## 프로젝트 구조

```
src/vla_lite/    # 하네스, 지연 주입, 양자화, 통계, 프로파일러, 데이터셋 리더
scripts/         # 설치와 점검, 평가, 진단, 짝지은 실험, 파인튜닝, 그래프
tests/           # 지연 주입과 양자화의 단위 테스트(CPU), 가짜 환경 통합 테스트(GPU)
results/         # 커밋한 결과 파일. 표와 그래프는 여기서 만듭니다
docs/            # results.md, eval_gap.md, experiments.md, SETUP.md, figures/
PLAN.md          # 연구 질문과 계획
```

## 한계

- 체크포인트 하나와 벤치마크 하나를 시뮬레이션에서만 다뤘습니다. 직접 파인튜닝한 두 번째 모델도, 실제 로봇 실험도 없습니다. `scripts/finetune_libero.py`는 작성만 하고 실행하지 않았습니다.
- denoise 반복 횟수와 지연 주입은 따로 측정했습니다. 둘을 함께 건 조건(반복 1회에 그때의 지연 100ms, 반복 10회에 200ms)은 실행하지 않았습니다. 따라서 모델이 빨라지면 지연으로 잃은 성공률을 되찾는다는 주장은 아직 검증하지 못했습니다.
- 양자화는 가중치만 반올림합니다. 활성값 양자화, 보정 데이터, 양자화 인식 학습은 쓰지 않았습니다. 이 결과는 같은 방식을 적용했을 때 어느 구성요소가 가장 약한지를 보여 줄 뿐, 언어 모델을 4비트로 쓸 수 없다는 뜻은 아닙니다.
- 조건당 200개 에피소드로는 약 6%p보다 작은 차이를 가려낼 수 없습니다.
- 추론 지연만 주입했습니다. 카메라와 통신 지연은 넣지 않았고, chunk가 바뀌는 지점을 잇는 처리(시간 앙상블, RTC)도 하지 않았습니다.
- 성공 여부는 최종 목표 달성만으로 판정했습니다. 롤아웃을 직접 보지 않았기 때문에 실패한 에피소드에서 정책이 무엇을 했는지는 모릅니다.
- `tests/test_run_episode_fake_env.py`는 GPU가 필요하고, 실행 결과를 기록하지 못했습니다. CI에서는 린트와 CPU 단위 테스트만 실행합니다.

## 아직 실행하지 않은 것

1. denoise 1회에 지연 2스텝을 건 조건과 denoise 10회에 지연 4스텝을 건 조건의 비교(800개 에피소드). 예상되는 차이가 약 3%p라서 200개로는 가려낼 수 없습니다.
2. 실행 길이 5, 20, 30스텝. 5스텝은 155개 에피소드까지 실행했고, 지금까지는 10스텝과 차이가 없습니다.
3. 공개 체크포인트와 같은 설정으로 두 번째 모델을 파인튜닝하고 4~7절을 반복하기.
4. prefix 줄이기(시각 토큰 수, 언어 모델 층 수, 연속한 chunk 사이의 prefix 재사용), 언어 토큰의 attention과 KV ablation, 지연이 있을 때의 시간 앙상블과 RTC.

1~3의 명령은 [docs/experiments.md](docs/experiments.md)에 있습니다.

## 참고 문헌

- Shukor et al., [SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics](https://arxiv.org/abs/2506.01844), 2025
- Liu et al., [LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning](https://arxiv.org/abs/2306.03310), 2023
- Cadene et al., [LeRobot](https://github.com/huggingface/lerobot), 2024
- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), 2022
- Black et al., [π0: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164), 2024
- Zhao et al., [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705), 2023
- Black, Galliker, Levine, [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339), 2025
- Fei et al., [LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models](https://arxiv.org/abs/2510.13626), 2025

## 라이선스

MIT입니다([LICENSE](LICENSE)). 체크포인트, LIBERO, LeRobot은 각자의 라이선스를 따릅니다.
