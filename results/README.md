# results

실행 하나가 남긴 기록을 그대로 커밋한 폴더다. README와 `docs/`의 표와 그래프는 모두 여기서 나온다.

```bash
uv run python scripts/run_experiments.py --report-only   # results/exp → 표, summary.json
uv run python scripts/make_figures.py                    # results → docs/figures/*.png
```

모든 closed-loop 기록은 RTX 5060 Ti에서 측정했다. 실행마다 `meta.json`에 GPU, torch·LeRobot 버전, 코드 커밋이 들어 있다.

## 폴더

| 경로 | 내용 | 만든 스크립트 |
|---|---|---|
| `eval/lerobot_smolvla_libero__nact10/` | 기준선. 4개 suite × 10개 작업 × 20 에피소드 = 800개 | `eval_baseline.py` |
| `eval/lerobot_smolvla_libero__nact50_partial/` | 체크포인트 기본 설정(50스텝 실행)의 초기 측정. 일부만 돌았다 | `eval_baseline.py` |
| `diag/eval_gap/<조건>/` | 기준선 격차 진단. 설정을 하나씩 바꾼 6개 조건, 조건당 120개 | `diag_eval_gap.py` |
| `diag/offline_chunk_error__*.json` | 학습 데이터 관측 480개에서의 chunk 예측 오차 (원본, 반복 횟수별, 양자화별) | `diag_offline_chunk_error.py` |
| `exp/<조건>/` | 민감도 실험. 조건마다 기준선과 같은 에피소드를 다시 돌린 기록 | `run_experiments.py` |
| `exp/summary.json` | `exp/` 전체의 조건별 성공률, 신뢰구간, 기준선과의 짝지은 비교 | `run_experiments.py --report-only` |
| `profile/*.json` | chunk 1회 추론의 단계별 지연 (GPU별, 반복 횟수별) | `profile_smolvla.py` |

`exp/`의 조건 이름:

| 조건 | 바꾼 것 |
|---|---|
| `check`, `check_async` | 없음. 기준선 재실행(기존 경로 / 지연 0의 지연 주입 경로), 40개 |
| `seed2000` | flow matching 노이즈 시드 |
| `steps5`, `steps3`, `steps2`, `steps1` | denoise 반복 횟수 |
| `delay2`, `delay4`, `delay10` | 주입한 추론 지연(제어 스텝). 100 / 200 / 500ms |
| `q_all8`, `q_vision4`, `q_lm4`, `q_expert4` | 가중치 양자화 대상과 비트 수 |
| `lang_empty`, `lang_wrong` | 빈 지시 / 같은 suite의 다음 작업 지시 |
| `nact5` | 실행 길이 5스텝. 155개에서 멈춘 부분 결과 |

## `episodes.jsonl`

한 줄이 에피소드 하나다. 실행 중에 한 줄씩 덧붙이기 때문에, 중단된 실행도 끝난 에피소드까지는 남는다.

| 필드 | 뜻 |
|---|---|
| `suite`, `task_id`, `init_state` | 에피소드의 식별자. 짝지은 비교는 이 세 값이 같은 기록끼리 한다 |
| `task` | 그 작업의 원래 지시문 |
| `instruction` | 정책에 실제로 준 지시문 (`exp/`만. 지시 실험이 아니면 `task`와 같다) |
| `seed` | 에피소드의 시드. 1000 + `init_state` |
| `success` | 원래 작업의 목표를 달성했는가 |
| `alt_success` | 지시받은 다른 작업의 목표를 달성했는가 (`lang_wrong`만. 판정할 수 없는 장면이면 없다) |
| `steps`, `max_steps` | 실행한 제어 스텝 수와 제한 |
| `n_chunks` | 추론 횟수 |
| `chunk_ms` | 추론마다 잰 지연(ms). 다른 실행과 GPU를 같이 쓰면 부풀려지므로, 지연 수치는 `profile/`의 값을 쓴다 |
| `wall_s` | 에피소드에 걸린 시간(초) |
| `delay`, `max_staleness` | 주입한 지연(스텝)과, 실행한 행동 가운데 가장 오래된 관측으로 만든 것의 나이(스텝). 지연 주입 경로만 |

## 그 밖의 파일

- **`meta.json`:** 조건의 설정(`policy_overrides`, `delay_steps`, `quant`, `instruction_mode`, `seed`)과 환경(GPU, 버전, 커밋, 시작 시각).
- **`summary.json`:** 성공 수와 Wilson 95% 신뢰구간(`ci95`). `exp/summary.json`에는 같은 에피소드의 기준선 성공률(`baseline_rate_same_episodes`)과 짝지은 비교(`vs_baseline`: 둘 다 성공 `both`, 기준선만 성공 `only_a`(악화), 이 조건만 성공 `only_b`(개선), 둘 다 실패 `neither`, 정확 McNemar 검정의 `p_value`)가 함께 들어 있다.
- **`profile/*.json`:** `stages`의 단계별 `ms_per_chunk`와 호출 횟수, 계측 없이 잰 전체 지연 `end_to_end_ms`, 구성요소별 파라미터 수 `params_m`, 최대 VRAM.
- **`diag/offline_chunk_error__*.json`:** chunk 안의 위치별 이동 오차 `motion_err_by_h`(행동 표준편차 단위)와 그리퍼 명령 일치율 `gripper_agree_by_h`. 양자화한 모델은 `quant`에 대상 가중치 수와 가중치 상대 오차가 있다.
