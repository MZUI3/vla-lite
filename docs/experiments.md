# 다음 실험

기준선(`n_action_steps=10`, 82.5%, 800 에피소드)을 확정한 뒤 돌릴 실험 목록이다. 위에서부터 순서대로 돌린다.

모든 실험은 설정 하나만 바꾸고 기준선과 **같은 에피소드**(suite / 작업 / 초기 상태 / 시드)를 다시 돌려, 기준선 기록과 짝지어 비교한다. 에피소드 단위 결과는 GPU와 수치 설정이 같아야 비교할 수 있으므로([eval_gap.md](eval_gap.md)의 재현성 절), **기준선을 측정한 PC(RTX 5060 Ti)에서 돌린다.**

## 준비된 실험 (`scripts/run_experiments.py`)

```bash
git pull
uv run python scripts/run_experiments.py --groups check seed flow   # 약 3~4시간
uv run python scripts/run_experiments.py --groups lang exec         # 약 4시간
uv run python scripts/run_experiments.py --report-only              # 표만 다시 출력
```

기본값은 4개 suite × 10개 작업 × 초기 상태 0~4, 조건당 200개 에피소드다. 중단해도 같은 명령으로 이어서 돈다. 결과는 `results/exp/<조건>/`에 쌓인다. 시간은 기준선 측정 때의 에피소드당 시간으로 어림한 값이다.

| 순서 | 그룹 | 조건 | 답하려는 질문 | 예상 시간 |
|---|---|---|---|---|
| 1 | `check` | 기준선과 같은 설정, 작업당 1개(40개) | 같은 PC에서 기준선이 그대로 재현되는가. 재현되지 않으면 뒤 실험의 짝지은 비교를 믿을 수 없다 | 10분 |
| 2 | `seed` | 노이즈 시드만 변경 | flow matching의 초기 노이즈만 달라도 에피소드가 몇 개나 뒤집히는가. 이후 모든 비교의 노이즈 바닥이 된다 | 40분 |
| 3 | `flow` | denoise 반복 10 → 5, 3, 2, 1 | 지연의 80%를 차지하는 반복을 몇 번까지 줄여도 성공률이 유지되는가 (RQ3의 첫 축) | 2.5시간 |
| 4 | `lang` | 지시를 빈 문자열로 / 같은 suite의 다른 작업 지시로 | 모델이 언어를 실제로 쓰는가. 지시를 지워도 성공하면 장면만 보고 움직이는 것이다 (RQ1) | 1.5시간 |
| 5 | `exec` | 실행 길이 10 → 5, 20, 30 | 실행 길이의 최적 구간이 어디인가 (RQ4의 출발점) | 2.5시간 |

### 결과에서 볼 것

- **`check`:** "same outcome 40/40, same steps 40/40"이 나와야 한다. 기준선은 cuDNN 자동 선택을 켠 채 측정했기 때문에 실행마다 조금 달라질 가능성이 있다. 다르게 나오면 그 개수가 "같은 설정을 두 번 돌렸을 때의 차이"다.
- **`seed`:** 성공률은 기준선과 비슷하고, 뒤집힌 에피소드는 양쪽으로 비슷한 수여야 한다. 이 "개선 / 악화" 수가 이후 실험을 읽는 기준이다.
- **`flow`:** 성공률이 꺾이기 시작하는 반복 횟수. suite별로 다른지(Long이 먼저 무너지는지)도 본다. 지연은 아래 프로파일 명령으로 따로 잰다.
- **`lang`:** suite별 차이가 핵심이다. 가설은 "작업마다 장면이 다른 Spatial·Object에서는 지시를 지워도 성공률이 유지되고, 장면이 같고 목표만 다른 Goal에서는 무너진다"이다. `lang_wrong`의 성공률은 "틀린 지시를 받고도 원래 작업을 한 비율"이다.
- **`exec`:** 5스텝이 10스텝보다 나은지, 20스텝에서 얼마나 떨어지는지.

### 같이 잴 지연 (각 1분)

`flow` 결과를 "성공률 대 지연" 그래프로 만들려면 반복 횟수별 지연이 필요하다. 다른 실행과 겹치지 않게 단독으로 돌린다.

```bash
uv run python scripts/profile_smolvla.py --num-steps 5
uv run python scripts/profile_smolvla.py --num-steps 3
uv run python scripts/profile_smolvla.py --num-steps 2
uv run python scripts/profile_smolvla.py --num-steps 1
```

### 끝나면

```bash
git add results
git commit -m "experiments: check, seed, flow, lang, exec"
git push
```

## 주의

- `run_experiments.py`와 하네스의 지시 교체 기능은 시뮬레이터에서 실행해 본 적이 없다. 결과 집계 부분만 가짜 기록으로 확인했다. 그래서 `check`를 맨 먼저 돌린다.
- 다른 무거운 작업과 GPU를 같이 쓰면 평가 중 지연 수치가 부풀려진다. 성공률에는 영향이 없다.

## 아직 구현하지 않은 실험

| 실험 | 내용 | 먼저 필요한 것 |
|---|---|---|
| 지연 주입 (RQ4의 핵심) | 추론하는 동안에도 로봇이 직전 chunk를 계속 실행하게 만들어, 지연 200ms(5060 Ti)와 461ms(3060)가 성공률을 얼마나 깎는지 측정 | 하네스에 비동기 실행 구현. 지연 0일 때 기준선과 일치하는지로 검증. `exec` 결과가 실행 길이 선택의 근거가 된다 |
| 구성요소별 양자화 (RQ3) | 비전 / 언어 모델 / action expert를 하나씩 INT8·INT4로 | `flow`와 `seed` 결과(노이즈 바닥)를 본 뒤 설계 |
| 지시 추종률 (RQ1) | 틀린 지시를 줬을 때 그 지시의 작업을 실제로 수행했는지 판정 | `lang`에서 언어를 쓰는 suite가 확인된 뒤. 다른 작업의 성공 조건을 같은 장면에서 평가해야 한다 |
| 직접 파인튜닝 | 공개 체크포인트 대신 직접 학습한 모델로 기준선 재현 | 16GB에서 수 시간~하루. 공용 PC에서는 중단 후 재개 계획 필요 |

## 하지 않기로 한 것

- **`long` 조건의 Long suite:** Spatial에서 실패 20개 중 0개가 회복돼 결론이 났다. 그리고 수치 설정을 통일하면서, 이어서 돌린 에피소드는 예전 `base`와 짝지을 수 없게 됐다.
