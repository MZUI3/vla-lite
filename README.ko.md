# vla-lite

[![CI](https://github.com/MZUI3/vla-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/MZUI3/vla-lite/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.7+](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)
[![License: MIT](https://img.shields.io/github/license/MZUI3/vla-lite)](LICENSE)

[English](README.md) | 한국어

vla-lite는 SmolVLA가 LIBERO 벤치마크에서 추론 시간을 어디에 쓰는지 측정하고, 그 계산 가운데 어느 부분을 줄여도 closed-loop 성공률이 떨어지지 않는지 확인하는 저장소입니다. SmolVLA는 파라미터가 약 4.5억 개인 VLA(vision-language-action) 모델입니다. 정책은 자기가 낸 행동의 결과를 다시 입력으로 받기 때문에, 오프라인 오차로는 문제없어 보이는 변경도 closed-loop에서는 실패할 수 있습니다. 에피소드 하나하나의 결과도 실행할 때마다 달라집니다. 그래서 모든 변경은 기준선과 같은 에피소드를 다시 돌린 뒤 두 실행을 에피소드 단위로 비교해 판단합니다. 모델, 체크포인트, 시뮬레이터는 [LeRobot](https://github.com/huggingface/lerobot)과 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)에서 가져왔고, 평가 하네스, 지연 주입, 구성요소별 가중치 양자화, 단계별 프로파일러, 통계는 이 저장소에 들어 있습니다.

![구성요소별 지연 비중과 4비트 민감도](docs/figures/overview.png)

## 결과

실험 조건:

- **모델:** `lerobot/smolvla_libero`. SmolVLA를 LIBERO에 파인튜닝한 공개 체크포인트입니다.
- **벤치마크:** LIBERO의 4개 suite(Spatial, Object, Goal, Long) × 작업 10개. 제어 주기는 20Hz(스텝당 50ms)입니다.
- **장비:** closed-loop 실행은 모두 RTX 5060 Ti 한 대에서 했습니다. 지연은 RTX 3060에서도 쟀습니다.
- **기준선:** 예측한 chunk에서 10스텝만 실행하는 설정(`n_action_steps=10`)입니다. 작업당 초기 상태 20개, 에피소드 800개에서 82.5%입니다(95% 신뢰구간 79.7~85.0). SmolVLA 논문이 같은 설정으로 보고한 값은 82.8입니다(Table 13).
- **비교:** 조건마다 모든 작업의 초기 상태 0~4(200개 에피소드)를 기준선과 같은 시드로 다시 돌립니다. 이 200개의 기준선 성공률은 82.0%입니다. "개선 / 악화"는 실패에서 성공으로, 성공에서 실패로 바뀐 에피소드 수이고, p는 이 두 수로 계산한 정확 McNemar 검정의 값입니다.
- **검출 한계:** 노이즈 시드만 바꿔도 200개 중 25개의 결과가 뒤집힙니다. 이 정도로 뒤집히면 200개로는 약 6%p보다 작은 차이를 가려낼 수 없습니다. 아래에서 성공률이 유지된다는 말은 큰 하락이 없다는 뜻입니다.

| 조건 | 성공률 (95% 신뢰구간) | 개선 / 악화 | p |
|---|---|---|---|
| 기준선: denoise 10회, 지연 없음, 원래 가중치 | 82.0% (76.1~86.7) | | |
| 노이즈 시드 변경 | 82.5% (76.6~87.1) | 13 / 12 | 1.00 |
| denoise 5회 (chunk당 151ms, 기준선은 199ms) | 83.0% (77.2~87.6) | 8 / 6 | 0.79 |
| denoise 3회 (106ms) | 78.0% (71.8~83.2) | 5 / 13 | 0.10 |
| denoise 2회 (87ms) | 82.0% (76.1~86.7) | 11 / 11 | 1.00 |
| denoise 1회 (**65ms**) | 80.5% (74.5~85.4) | 9 / 12 | 0.66 |
| 지연 100ms 주입 | 78.5% (72.3~83.6) | 9 / 16 | 0.23 |
| 지연 200ms | 75.5% (69.1~80.9) | 6 / 19 | 0.015 |
| 지연 500ms | **66.5%** (59.7~72.7) | 6 / 37 | < 0.001 |
| 8비트 가중치, 모든 구성요소 | 84.0% (78.3~88.4) | 7 / 3 | 0.34 |
| 4비트 가중치, action expert | 80.5% (74.5~85.4) | 13 / 16 | 0.71 |
| 4비트 가중치, 비전 인코더 | 78.5% (72.3~83.6) | 13 / 20 | 0.30 |
| 4비트 가중치, 언어 모델 | **36.0%** (29.7~42.9) | 7 / 99 | < 0.001 |
| 빈 지시 | 1.5% (0.5~4.3) | 0 / 161 | < 0.001 |
| 다른 작업의 지시 | 9.5% (6.2~14.4) | 3 / 148 | < 0.001 |

suite별 수치와 전체 기록은 [docs/results.md](docs/results.md)와 [docs/eval_gap.md](docs/eval_gap.md)에 있습니다. 에피소드 단위 원본은 `results/`에 있습니다.

**기본 설정이 60%인 이유: 실행 길이**

![오프라인 chunk 오차와 closed-loop 성공률](docs/figures/eval_gap.png)

- 체크포인트를 기본 설정으로 평가하면 LIBERO-Spatial 성공률이 64%이고, 논문 보고치는 90%입니다. 기본 설정에서는 예측한 50스텝(2.5초)을 모두 실행한 뒤에야 다시 관측합니다. 논문의 시뮬레이션 수치는 행동 하나를 실행할 때마다 다시 예측해서 얻은 것입니다.
- `n_action_steps`만 50에서 10으로 바꾸면 같은 120개 에피소드(LIBERO-Spatial과 LIBERO-Long, 각각 작업 3개 × 에피소드 20개)에서 성공률이 60.0%에서 81.7%로 오릅니다. 30개가 실패에서 성공으로, 4개가 성공에서 실패로 바뀝니다(p < 0.001).
- 학습 데이터에서는 예측한 chunk의 49번째 스텝이 첫 스텝만큼 정확합니다(왼쪽 그래프). 예측에는 문제가 없습니다. 실패는 실행 중에 쌓이는 작은 위치 오차를 2.5초 동안 고치지 못하는 데서 나옵니다(오른쪽 그래프).
- 피드백이 잦다고 늘 좋은 것은 아닙니다. 매 스텝 다시 예측하면 LIBERO-Long 성공률이 58%로, 10스텝마다 예측할 때의 73%보다 낮습니다. 매번 새 노이즈로 뽑은 chunk들이 서로 다른 궤적을 고르기 때문일 수 있지만, 확인하지는 않았습니다.
- 스텝 제한, 제어 주기, 평가 코드, 렌더링 해상도도 확인했지만 주원인이 아니었습니다.

**시간이 쓰이는 곳: action expert, 그리고 대부분 줄일 수 있음**

![반복 횟수별 지연과 성공률](docs/figures/flow_steps.png)

- 파라미터 수는 언어 모델이 action expert의 약 두 배입니다(205M과 98M). 그런데 action expert는 chunk마다 10회 실행되어, RTX 5060 Ti에서는 200ms의 81%, RTX 3060에서는 461ms의 79%를 차지합니다.
- denoise 반복이 5, 3, 2, 1회인 조건 가운데 기준선과 유의한 차이가 나는 것은 없습니다. 네 조건을 합치면 80.9% 대 82.0%입니다(p = 0.36). 3회의 78.0%는 더 높은 5, 2, 1회 사이에 끼어 있어서 반복 횟수의 효과로 보기 어렵습니다.
- 1회일 때 지연은 65ms입니다. 기준선은 제어 4스텝이 걸리고, 1회는 2스텝이 걸립니다. 이 체크포인트는 LIBERO에서 적분 한 번으로 충분해 보이는데, 그 이유는 조사하지 않았습니다.
- 1회일 때는 65ms 중 43ms를 비전 인코더와 언어 모델이 차지합니다. 다음에 줄일 대상은 prefix입니다.

**지연의 비용**

![주입한 지연과 성공률](docs/figures/delay.png)

- 지금까지의 수치는 시뮬레이터가 추론을 기다려 준 결과입니다. 실제 로봇은 기다려 주지 않습니다. 지연을 주입하면 chunk가 요청 시점보다 `delay` 제어 스텝 늦게 도착합니다. 그동안은 직전 chunk를 계속 실행하고, 새 chunk에서 이미 지난 시점의 행동은 버립니다.
- 이 범위에서 성공률은 100ms당 약 3%p씩 떨어집니다. 200ms에서 6.5%p, 500ms에서 15.5%p입니다.
- 200ms는 RTX 5060 Ti에서 잰 지연이고, 500ms는 RTX 3060의 지연(461ms)을 제어 스텝 단위로 올림한 값입니다. 같은 체크포인트의 성공률이 GPU에 따라 75.5%와 66.5%로 갈립니다.
- 긴 작업일수록 더 많이 떨어집니다. 500ms에서 LIBERO-Long은 70%에서 48%로, 나머지 세 suite는 86.0%에서 72.7%로 떨어집니다.

**4비트에서 성공률이 떨어지는 곳: 언어 모델**

![양자화한 구성요소별 오프라인 오차와 closed-loop 성공률](docs/figures/quantization.png)

- 구성요소 하나의 가중치만 낮은 비트의 격자로 반올림하고 나머지는 그대로 둡니다. 모델은 계속 부동소수점으로 실행되므로, 이 실험은 정밀도 손실에 얼마나 민감한지만 재고 속도는 재지 않습니다.
- 8비트는 모든 구성요소에 한꺼번에 적용해도 손실이 없습니다.
- 4비트에서 가중치의 상대 오차는 세 구성요소가 비슷합니다(0.10~0.13). 그런데 성공률이 떨어지는 것은 언어 모델뿐이고, 46%p 떨어집니다. 지연의 81%를 차지하는 action expert는 denoise 1회와 4비트 가중치를 모두 견딥니다.
- 오프라인 chunk 오차는 조건의 순서를 closed-loop 결과와 같게 매기지만, 어디서 크게 떨어지는지는 보여 주지 못합니다. 비전 인코더 4비트는 오프라인 오차가 2.3배이고 성공률이 3.5%p 내려갑니다. 언어 모델 4비트는 오차가 3.3배이고 46%p 내려갑니다.

**지시를 쓰는지: suite마다 다름**

| 정책에 준 지시 | Spatial | Object | Goal | Long |
|---|---|---|---|---|
| 원래 지시 | 80% | 84% | 94% | 70% |
| 빈 지시 | 0% | 4% | 0% | 2% |
| 다른 작업의 지시 (원래 작업의 성공률) | 0% | 38% | 0% | 0% |

- LIBERO-Goal은 작업 10개가 한 장면을 씁니다. 다음 작업의 지시를 주면 **50개 중 42개**에서 지시받은 작업을 수행하고, 원래 작업을 수행한 경우는 없습니다.
- LIBERO-Object에서 지시받은 물체가 장면에 있는 에피소드는 25개입니다. 정책은 그 물체를 한 번도 옮기지 않았고, 7개에서는 원래 물체를 옮겼습니다. 이 suite에서는 지시보다 장면의 영향이 더 큽니다.
- 양자화 결과와도 맞습니다. 언어 모델이 4비트일 때 LIBERO-Goal은 94%에서 14%로 떨어지고, LIBERO-Object는 84%에서 64%로만 떨어집니다.
- 실험 전에는 작업마다 장면이 다른 suite(Spatial, Object)는 지시가 없어도 동작할 것으로 예상했습니다. 결과는 그렇지 않았습니다. 지시를 비우면 200개 중 3개만 성공합니다.

## 측정하면서 겪은 문제

실험하는 동안 아래 문제들이 나왔습니다. 모두 에러 없이 지나가고, 그대로 두었다면 위 표에 틀린 숫자가 들어갔을 것들입니다.

- **체크포인트 기본값이 피드백 없는 설정입니다.** `lerobot-eval`과, `--n-action-steps`를 주지 않은 `eval_baseline.py`는 모두 chunk당 50스텝을 실행합니다. 그러면 60%가 나오고, 모델이나 하네스가 잘못된 것처럼 보입니다.
- **수치 설정 하나로 에피소드 결과가 바뀝니다.** 평가 스크립트 두 개 중 하나만 TF32를 켜고 있었습니다. 시드가 같은데도 120개 중 9개의 결과가 달랐습니다(한쪽으로 5개, 반대쪽으로 4개). 지금은 이 설정을 하네스 한 곳에서 정하고, 같은 PC와 같은 설정에서 돌린 실행끼리만 짝지어 비교합니다. GPU가 다르면 60개 중 8개가 바뀝니다.
- **롤아웃 중에 기록한 지연은 모델의 지연이 아닙니다.** 두 실험이 GPU를 같이 쓸 때는 같은 모델의 chunk당 지연이 224~386ms로 기록됐습니다. 이 README의 지연 수치는 프로파일러를 단독으로 돌려 잰 값입니다.
- **빈 지시는 학습 분포 밖의 입력입니다.** 정책은 학습 때 빈 문자열을 본 적이 없습니다. 그래서 1.5%라는 결과만으로는 정책이 지시를 읽는다고 말할 수 없습니다. 그 근거는 LIBERO-Goal의 지시 교체 결과입니다.
- **"지시받은 작업을 했는가"를 모든 suite에서 판정할 수 있는 것은 아닙니다.** LIBERO-Spatial은 모든 작업의 목표가 같은 이름의 물체로 정의되어 있어서, 다른 작업의 목표에 도달했다는 판정이 의미가 없습니다. LIBERO-Object와 LIBERO-Long에서는 지시받은 물체가 장면에 있는 25개와 5개 에피소드에서만 판정했습니다.
- **두 번째 공개 체크포인트는 결과에서 뺐습니다.** `HuggingFaceVLA/smolvla_libero`는 55.8%이고 오프라인 오차가 6배입니다. 모델 카드에 학습 데이터셋이 적혀 있지 않아, 입력 형식이 이 체크포인트가 기대하는 것과 같은지 확인하지 못했습니다. 이 체크포인트로는 결론을 내리지 않았습니다.

## 빠른 시작

요구 사항: 드라이버 570 이상의 NVIDIA GPU(추론 시 최대 VRAM은 0.9GB이고, RTX 3060과 RTX 5060 Ti에서 확인했습니다), Windows 11 또는 Linux / WSL2, Git. Python과 패키지는 `uv`가 `uv.lock`을 보고 설치합니다.

```bash
git clone https://github.com/MZUI3/vla-lite.git && cd vla-lite
bash scripts/setup.sh                                         # Linux / WSL2
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1    # Windows
uv run python scripts/run_experiments.py --report-only        # 커밋된 results/exp로 결과 표 출력
uv run python scripts/make_figures.py                         # results/로 모든 그래프 생성
```

설치 스크립트는 `uv`가 없으면 설치하고, `uv sync`(Python 3.12, CUDA 12.8용 PyTorch 2.11, LeRobot 0.6.1, LIBERO, MuJoCo)를 실행한 뒤 `scripts/check_env.py`로 환경을 점검합니다. 마지막 두 명령은 GPU도 시뮬레이터도 필요하지 않습니다. Windows에서는 영문으로만 된 경로에 clone해야 합니다. MuJoCo가 한글 등 비ASCII 문자가 든 경로를 열지 못하기 때문입니다. 그 밖의 알려진 문제는 [docs/SETUP.md](docs/SETUP.md)에 있습니다.

## 사용법

- `scripts/eval_baseline.py`는 체크포인트를 측정하고 `results/eval/<tag>/`에 기록합니다. `--n-action-steps`는 chunk당 실행할 스텝 수입니다. 주지 않으면 체크포인트 기본값 50을 씁니다. `--n-episodes`는 작업당 초기 상태 수(기본 50)이고, `--suites`와 `--tasks`로 일부만 고를 수 있습니다.
- `scripts/run_experiments.py`는 설정 하나를 바꿔 기준선의 에피소드를 다시 돌리고 짝지은 비교를 출력합니다. `--groups`에는 `check`, `seed`, `flow`, `delay`, `quant`, `lang`, `exec`를 줄 수 있습니다. `--adhoc NAME:key=value,...`는 조건 하나를 즉석에서 추가하며, 키는 `num_steps`, `n_action_steps`, `delay`, `seed`, `quant`, `instruction`입니다. `--n-episodes`는 작업당 초기 상태 수입니다(기본 5). `--report-only`는 `results/exp`에 이미 있는 파일로 표만 출력합니다.
- `scripts/diag_eval_gap.py`는 첫 번째 결과에 쓴 비교(설정을 하나씩 바꾸기)를 실행합니다. 조건은 `base`, `nact10`, `nact1`, `obs256`, `long`, `hfvla`입니다.
- `scripts/profile_smolvla.py`는 chunk 1회 추론을 단계별로 재고 `results/profile/`에 기록합니다. `--num-steps`는 denoise 반복 횟수입니다.
- `scripts/diag_offline_chunk_error.py`는 시뮬레이터 없이 학습 데이터에서 chunk 안의 위치별 예측 오차를 잽니다. `--quant <vision|lm|expert|other|all>:<bits>`와 `--num-steps`로 closed-loop 실행과 같은 변경을 적용합니다. 처음 실행할 때 학습 데이터 영상 약 2GB를 내려받습니다.
- `scripts/finetune_libero.py`는 공개 체크포인트의 `train_config.json`에서 읽은 설정으로 `smolvla_base`를 파인튜닝합니다. 아직 실행하지 않았습니다.
- `scripts/make_figures.py`는 `docs/figures/*.png`(한국어 라벨)와 `docs/figures/en/*.png`를 만듭니다.

```bash
uv run python scripts/eval_baseline.py --n-episodes 20 --n-action-steps 10                       # 기준선, 800개 에피소드
uv run python scripts/run_experiments.py --groups check seed flow                               # 재실행, 노이즈 시드, denoise 반복
uv run python scripts/run_experiments.py --groups delay quant lang                              # 지연, 양자화, 지시
uv run python scripts/run_experiments.py --adhoc steps1_delay2:num_steps=1,delay=2 --n-episodes 20   # 두 설정을 함께 건 조건
uv run python scripts/run_experiments.py --adhoc q_expert6:quant=expert:6 --suites libero_goal  # suite 하나, action expert 6비트
uv run python scripts/profile_smolvla.py --num-steps 1
uv run python scripts/diag_offline_chunk_error.py --quant lm:4
```

closed-loop 실행은 모두 `episodes.jsonl`과 `meta.json`을 남깁니다. `episodes.jsonl`은 에피소드가 끝날 때마다 한 줄씩 덧붙이므로, 중단한 실행은 같은 명령으로 이어서 돌릴 수 있습니다. `meta.json`에는 설정, GPU, 패키지 버전, 커밋이 들어 있습니다. 에피소드 하나하나의 결과는 GPU와 수치 설정에 따라 달라집니다. 다른 PC에서는 기준선부터 그 PC에서 측정하고 `--reference`로 그 기록을 지정합니다. 실행 시간과 실행 순서는 [docs/experiments.md](docs/experiments.md)에, 파일 형식은 [results/README.md](results/README.md)에 있습니다.

## 측정 항목

| 항목 | 뜻 |
|---|---|
| 성공률 | 스텝 제한 안에 LIBERO의 작업 목표 조건이 참이 된 에피소드의 비율. Wilson 95% 신뢰구간을 붙입니다. |
| 개선 / 악화 | 기준선에서 실패하고 그 조건에서 성공한 에피소드 수와, 그 반대인 에피소드 수. suite, 작업, 초기 상태가 같은 에피소드끼리 짝짓습니다. |
| p | 위 두 수로 계산한 양측 정확 McNemar 검정. 두 실행에서 결과가 같은 에피소드는 계산에 들어가지 않습니다. |
| 추론 지연 | 행동 chunk 1회 추론(카메라 2대, 상태, 지시를 받아 행동 50개를 냄)의 시간 중앙값. 계측 없이, GPU에 다른 작업이 없을 때 잰 값입니다. |
| 단계별 지연 | 비전 인코더, 언어 모델 prefix, denoise 반복의 평균 시간. 계측을 넣은 별도 실행에서 잽니다. |
| 제어 스텝 | 지연을 제어 주기 50ms 단위로 올림한 값. 지연 주입의 `delay`로 씁니다. |
| 오프라인 chunk 오차 | 학습 데이터 관측 480개에서 예측한 chunk와 데모 행동의 평균 차이. 단위는 데이터셋 전체의 행동 표준편차입니다. |
| 지시받은 작업 수행 | 지시를 바꿨을 때, 같은 장면에서 지시받은 작업의 목표 조건이 참이 됐는지 여부. 그 작업의 물체가 장면에 있고 시작할 때 목표가 이미 참이 아닌 경우에만 기록합니다. |

## 동작 방식

- **에피소드 짝짓기.** 각 작업의 에피소드 k는 항상 LIBERO의 초기 상태 k와 시드 1000 + k로 시작하고, 이 시드가 flow matching의 노이즈도 정합니다. 그래서 조건과 기준선은 같은 상태와 같은 노이즈에서 시작하고, 바꾼 설정만 다릅니다.
- **지연 주입** ([chunk_exec.py](src/vla_lite/chunk_exec.py)). 새 chunk는 10스텝마다 요청합니다. 스텝 t에 요청한 chunk는 t + `delay`부터 쓸 수 있고, 그때부터 스텝 s에서는 그 chunk의 s − t번째 행동을 실행합니다. 첫 chunk는 바로 쓸 수 있습니다. 로봇이 계획 없이 움직이기 시작하지는 않기 때문입니다. 지연이 0이면 기존 경로와 똑같이 실행하며, `check_async` 조건으로 확인했습니다(40개 중 40개의 결과가 같음).
- **가중치 양자화** ([quantize.py](src/vla_lite/quantize.py)). 구성요소 하나의 `nn.Linear`와 `nn.Conv2d` 가중치를, 출력 채널마다 스케일이 하나인 대칭 격자로 반올림합니다. 채널의 스케일은 클리핑 범위를 탐색해 제곱 오차가 가장 작은 것으로 정합니다. 가장 큰 가중치에 스케일을 맞추면 격자의 대부분을 이상치 몇 개에 쓰게 되어 손실이 실제보다 크게 나옵니다.
- **지시 교체** ([eval_libero.py](src/vla_lite/eval_libero.py)). 정책에 주는 글만 바꿉니다. 성공 여부는 원래 작업의 목표로 판정하고, 지시받은 작업의 목표에 도달해도 에피소드를 끝냅니다.
- **수치 설정.** TF32와 cuDNN 자동 선택을 켜는 설정을 하네스 한 곳에서 정합니다. 그래서 모든 스크립트가 모델을 같은 방식으로 실행합니다.

단순화한 점:

- 지연은 제어 스텝 수로 고정한 값입니다. 카메라와 통신 지연은 넣지 않았고, 연속한 chunk를 잇는 처리(시간 앙상블, RTC)도 하지 않았습니다.
- 양자화는 가중치만 다룹니다. 활성값 양자화, 보정 데이터, 양자화 인식 학습은 쓰지 않았습니다.
- 성공 여부는 최종 목표 조건으로만 판정합니다. 롤아웃을 직접 보지 않았기 때문에 실패한 에피소드에서 정책이 무엇을 했는지는 모릅니다.
- 다른 작업의 지시는 항상 같은 suite의 다음 작업 지시입니다.

## 프로젝트 구조

```
src/vla_lite/eval_libero.py                       # 롤아웃, 에피소드 짝짓기, 지시 교체
src/vla_lite/chunk_exec.py, quantize.py           # 지연 주입, 가중치 양자화
src/vla_lite/stats.py, eval_report.py             # Wilson 신뢰구간, McNemar 검정, 요약
src/vla_lite/profiling.py, smolvla_utils.py       # 단계별 시간 측정, 모델 불러오기
src/vla_lite/libero_dataset.py, libero_utils.py   # 학습 데이터 리더, Windows 우회 처리
scripts/eval_baseline.py, run_experiments.py, diag_eval_gap.py          # closed-loop 실행
scripts/profile_smolvla.py, diag_offline_chunk_error.py                 # 지연, 오프라인 오차
scripts/finetune_libero.py, make_figures.py                             # 파인튜닝, 그래프
scripts/setup.sh, setup.ps1, check_env.py, smoke_*.py                   # 설치와 점검
results/                                          # 커밋한 에피소드 기록, 요약, 프로파일
docs/                                             # results.md, eval_gap.md, experiments.md, SETUP.md, figures/
tests/                                            # test_chunk_exec.py, test_quantize.py, test_run_episode_fake_env.py
PLAN.md                                           # 연구 질문과 계획
```

## 테스트

```bash
uv run pytest -q                                                    # 전체. GPU 테스트는 CUDA가 없으면 건너뜀
uv run pytest -q tests/test_chunk_exec.py tests/test_quantize.py    # CPU만 사용, 24개
```

`test_chunk_exec.py`는 스케줄러의 시간 규칙을 확인합니다. `test_quantize.py`는 지정한 구성요소만 바뀌는지, 채널마다 2^bits개 이하의 값만 쓰는지, 이상치가 있을 때 클리핑 탐색이 최댓값 기준 스케일보다 나은지 확인합니다. `test_run_episode_fake_env.py`는 실제 모델을 GPU에 올려 시뮬레이터 대신 가짜 환경에서 돌립니다. 이 테스트의 실행 결과는 기록하지 못했습니다. CI에서는 린트와 CPU 테스트를 실행합니다.

## 한계

- 체크포인트 하나와 벤치마크 하나를 시뮬레이션에서만 다뤘습니다. 직접 파인튜닝한 두 번째 모델도, 실제 로봇 실험도 없습니다.
- denoise 반복 횟수와 지연 주입은 따로 측정했습니다. 둘을 함께 건 조건(반복 1회에 그때의 지연 100ms, 반복 10회에 200ms)은 실행하지 않았습니다. 따라서 모델이 빨라지면 지연으로 잃은 성공률을 되찾는다는 주장은 아직 검증하지 못했습니다. 예상되는 차이가 약 3%p라서 800개 에피소드가 필요합니다.
- 10스텝 이외의 실행 길이는 일부만 측정했습니다(5스텝, 155개 에피소드, 지금까지는 차이 없음).

아직 실행하지 않은 실험의 명령은 [docs/experiments.md](docs/experiments.md)에 있습니다.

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
