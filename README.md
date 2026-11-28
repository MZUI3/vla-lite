# vla-lite

English | [한국어](README.ko.md)

vla-lite measures where SmolVLA, a vision-language-action model with about 450M parameters, spends its inference time on the LIBERO benchmark, and which parts of that computation can be reduced without lowering the closed-loop success rate. It evaluates the public checkpoint `lerobot/smolvla_libero`. The model, the checkpoint and the simulator come from LeRobot and LIBERO. The evaluation harness, latency injection, per-component weight quantization, stage profiler and statistics are part of this repository.

Every condition is rerun on the same episodes as the baseline (same initial states and seeds), and the two are compared with Wilson 95% confidence intervals and an exact McNemar test. All closed-loop numbers below were measured on an RTX 5060 Ti.

![Latency share and 4-bit sensitivity of each component](docs/figures/en/overview.png)

## Results

| | Experiment | Result |
| --- | --- | --- |
| 1 | Steps executed per chunk (`n_action_steps`) | 60.0% at the checkpoint default of 50, 81.7% at 10, on the same 120 episodes |
| 2 | Baseline with `n_action_steps=10` | 82.5% over 800 episodes (SmolVLA paper, Table 13, same setting: 82.8) |
| 3 | Latency by stage | One chunk takes 200 ms. The 10 denoising steps of the action expert take 81% of it |
| 4 | Run-to-run variation | A different noise seed changes the outcome of 25 of 200 episodes |
| 5 | Denoising steps 10 → 1 | 82.0% → 80.5% (p = 0.66), latency 199 ms → 65 ms |
| 6 | Injected inference latency | 78.5% at 100 ms, 75.5% at 200 ms, 66.5% at 500 ms |
| 7 | 4-bit weights, one component at a time | Action expert 80.5%, vision encoder 78.5%, language model 36.0% |
| 8 | Instruction removed or swapped | 1.5% with an empty instruction. On LIBERO-Goal the policy does the swapped-in task in 42 of 50 episodes |

Rows 5 to 8 use 200 episodes per condition (4 suites × 10 tasks × 5 initial states). The baseline on those 200 episodes is 82.0%. Full tables, per-suite numbers and limits are in [docs/results.md](docs/results.md) and [docs/eval_gap.md](docs/eval_gap.md), both in Korean.

### 1. Execution length and the baseline

![Offline chunk error and closed-loop success rate](docs/figures/en/eval_gap.png)

- With its default config, `lerobot/smolvla_libero` reaches 64% on LIBERO-Spatial. The paper reports 90%. The default executes all 50 predicted steps (2.5 s) before observing again, while the paper's simulation numbers were obtained by predicting again after every executed action.
- Changing only `n_action_steps` from 50 to 10 raises the success rate from 60.0% to 81.7% on the same 120 episodes (LIBERO-Spatial and LIBERO-Long, 3 tasks × 20 episodes each). 30 episodes go from failure to success and 4 the other way (p < 0.001).
- On training data the predicted chunk is as accurate at step 49 as at step 0 (left plot), so the failures come from executing it without feedback (right plot).
- Predicting again at every step is worse than every 10 steps on LIBERO-Long (58% against 73%).
- The step limit, the control frequency, the evaluation code and the render resolution were also checked and ruled out as the main cause. The record is in [docs/eval_gap.md](docs/eval_gap.md).

The baseline for the experiments below is `n_action_steps=10`, 4 suites × 10 tasks × 20 episodes:

| | Spatial | Object | Goal | Long | Mean |
| --- | --- | --- | --- | --- | --- |
| This repository | 80.5% | 89.5% | 89.5% | 70.5% | 82.5% |
| 95% CI | 74.5 to 85.4 | 84.5 to 93.0 | 84.5 to 93.0 | 63.8 to 76.4 | 79.7 to 85.0 |
| Paper, Table 13 (10 steps) | 89 | 94 | 91 | 57 | 82.8 |

### 2. Latency by stage

![Latency by stage on two GPUs](docs/figures/en/latency_breakdown.png)

- The language model has about twice the parameters of the action expert (205M and 98M), but the action expert runs 10 times per chunk and takes 79% to 81% of the latency on both GPUs.
- The control period is 50 ms (20 Hz). One chunk inference takes 200 ms on the RTX 5060 Ti and 461 ms on the RTX 3060.

### 3. Run-to-run variation

- Rerunning the baseline on the same PC with the same settings gives the same outcome in 40 of 40 episodes and the same step count in 38.
- With the same seeds, turning TF32 on changes the outcome of 9 of 120 episodes, and a different GPU changes 8 of 60.
- Changing only the flow-matching noise seed changes 25 of 200 (13 improve, 12 get worse). The success rate stays at 82.5% against 82.0%.
- For this reason, runs are compared only when they come from the same PC and the same numerical settings. With about 25 changed episodes, p < 0.05 needs 18 or more of them on one side, so 200 episodes per condition cannot resolve differences below about 6 points. Where a result below says the success rate is kept, it means there is no large drop.

### 4. Denoising steps

![Latency and success rate by number of denoising steps](docs/figures/en/flow_steps.png)

- With 5, 3, 2 and 1 steps the success rate is 83.0%, 78.0%, 82.0% and 80.5%. None differs significantly from the baseline (p = 0.79, 0.10, 1.00, 0.66). Pooled over the four conditions it is 80.9% against 82.0% (p = 0.36).
- Latency falls from 199 ms to 65 ms, which is from 4 control steps to 2.
- At 1 step, 43 of the 65 ms are the vision encoder and the language model.

### 5. Inference latency

![Success rate under injected latency](docs/figures/en/delay.png)

- In the runs above the simulator waits for inference. With latency injection a chunk arrives `delay` control steps after it was requested. The previous chunk keeps executing in the meantime, and the actions of the new chunk that are already in the past are dropped.
- The success rate is 82.0%, 78.5%, 75.5% and 66.5% at 0, 100, 200 and 500 ms. The drops at 200 ms (p = 0.015) and 500 ms (p < 0.001) are significant. The drop at 100 ms is not (p = 0.23).
- 200 ms is the measured latency of the RTX 5060 Ti. 500 ms corresponds to the RTX 3060 (461 ms, rounded up to control steps).
- At 500 ms LIBERO-Long falls from 70% to 48%, and the other three suites from 86.0% to 72.7%.

### 6. Weight quantization

![Offline error and closed-loop success rate per quantized component](docs/figures/en/quantization.png)

- The Linear and Conv weights of one component are rounded to a per-channel grid and the rest of the model is left unchanged. The model still runs in floating point, so this measures sensitivity to precision loss and says nothing about speed.
- 8-bit weights in every component give 84.0% (p = 0.34).
- At 4 bits the action expert gives 80.5% (p = 0.71), the vision encoder 78.5% (p = 0.30) and the language model 36.0% (p < 0.001). The relative weight error is similar for the three (0.10 to 0.13).
- The offline chunk error orders the conditions the same way as the closed-loop result but does not show where it breaks. The vision encoder at 4 bits has 2.3 times the offline error and loses 3.5 points. The language model at 4 bits has 3.3 times the error and loses 46 points.
- With the language model at 4 bits, LIBERO-Goal falls from 94% to 14% and LIBERO-Object from 84% to 64%.

### 7. Language instruction

| Instruction given to the policy | Spatial | Object | Goal | Long |
| --- | --- | --- | --- | --- |
| Original | 80% | 84% | 94% | 70% |
| Empty | 0% | 4% | 0% | 2% |
| Another task's instruction (success on the original task) | 0% | 38% | 0% | 0% |

- With an empty instruction 3 of 200 episodes succeed.
- In LIBERO-Goal the 10 tasks share one scene. Given the next task's instruction, the policy does the instructed task in 42 of 50 episodes and the original task in none.
- In LIBERO-Object the instructed object is present in the scene in 25 episodes. The policy never moves it, and it moves the original object in 7 of them.
- Before the experiment the expectation was that suites with a different scene per task (Spatial, Object) would still work without the instruction. They do not.

## Code

| File | What it does |
| --- | --- |
| [src/vla_lite/eval_libero.py](src/vla_lite/eval_libero.py) | Closed-loop LIBERO rollouts. Episode k always starts from initial state k with seed 1000 + k. Each episode is written to `episodes.jsonl` as it finishes, so an interrupted run resumes. Also replaces the instruction and checks whether the goal of the instructed task was reached |
| [src/vla_lite/chunk_exec.py](src/vla_lite/chunk_exec.py) | Latency injection. With a delay of 0 it executes chunks the same way as the normal path |
| [src/vla_lite/quantize.py](src/vla_lite/quantize.py) | Weight quantization of the vision encoder, the language model or the action expert, with a per-channel search for the clipping range |
| [src/vla_lite/stats.py](src/vla_lite/stats.py) | Wilson confidence interval, exact McNemar test |
| [src/vla_lite/profiling.py](src/vla_lite/profiling.py) | Latency of the vision encoder, the language-model prefix pass and the denoising steps |
| [src/vla_lite/libero_dataset.py](src/vla_lite/libero_dataset.py) | Reads the LIBERO training data (`lerobot/libero`) from parquet and video files |
| [src/vla_lite/libero_utils.py](src/vla_lite/libero_utils.py) | Workarounds for four problems that stop LIBERO and robosuite from running on Windows |
| [scripts/run_experiments.py](scripts/run_experiments.py) | Runs each condition on the baseline episodes and prints the paired comparison |
| [scripts/eval_baseline.py](scripts/eval_baseline.py), [scripts/diag_eval_gap.py](scripts/diag_eval_gap.py) | Baseline measurement, and the one-setting-at-a-time comparison of section 1 |
| [scripts/diag_offline_chunk_error.py](scripts/diag_offline_chunk_error.py) | Prediction error by position in the chunk on training data, without the simulator |
| [scripts/make_figures.py](scripts/make_figures.py) | Builds every figure in this README from the files in `results/` |

The harness was checked against LeRobot's `lerobot-eval` from the same initial states: 9 of 10 episodes (2 tasks × 5) had the same outcome.

## Installation

```bash
git clone https://github.com/MZUI3/vla-lite.git && cd vla-lite
bash scripts/setup.sh                                         # Linux / WSL2
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1    # Windows
```

The setup script installs `uv` if it is missing, runs `uv sync` (Python 3.12, PyTorch 2.11 with CUDA 12.8, LeRobot 0.6.1, LIBERO, MuJoCo) and then `scripts/check_env.py`. Versions are pinned in `uv.lock`. On Windows, clone into a path without non-ASCII characters, because MuJoCo cannot open such paths. Requirements and known problems are in [docs/SETUP.md](docs/SETUP.md) (Korean).

## Reproducing the results

Without a GPU:

```bash
uv run python scripts/run_experiments.py --report-only   # tables from the committed results/exp
uv run python scripts/make_figures.py                    # docs/figures/*.png (Korean) and docs/figures/en/*.png
uv run pytest -q tests/test_chunk_exec.py tests/test_quantize.py
```

With a GPU and the simulator:

```bash
uv run python scripts/profile_smolvla.py --model lerobot/smolvla_libero              # section 2
uv run python scripts/diag_offline_chunk_error.py --model lerobot/smolvla_libero     # section 1, left plot
uv run python scripts/diag_eval_gap.py --conditions base nact10 nact1 obs256 long hfvla   # section 1, right plot
uv run python scripts/eval_baseline.py --n-episodes 20 --n-action-steps 10           # baseline, 800 episodes
uv run python scripts/run_experiments.py --groups check seed flow                    # sections 3 and 4
uv run python scripts/run_experiments.py --groups delay quant lang                   # sections 5 to 7
uv run python scripts/profile_smolvla.py --num-steps 1                               # latency at 1 denoising step
uv run python scripts/diag_offline_chunk_error.py --quant lm:4                       # offline error, language model at 4 bits
```

- `eval_baseline.py` needs `--n-action-steps`. Without it the checkpoint default of 50 is used.
- Outcomes of single episodes depend on the GPU and the numerical settings (section 3). On another PC, measure the baseline there first and compare against that.
- Each run writes `episodes.jsonl` and `meta.json` under `results/`. The fields are described in [results/README.md](results/README.md), and the conditions and run times in [docs/experiments.md](docs/experiments.md) (both in Korean).

## Project structure

```
src/vla_lite/    # harness, latency injection, quantization, statistics, profiler, dataset reader
scripts/         # setup and checks, evaluation, diagnostics, paired experiments, fine-tuning, figures
tests/           # unit tests for latency injection and quantization (CPU), fake-env integration test (GPU)
results/         # committed result files; the tables and figures are generated from them
docs/            # results.md, eval_gap.md, experiments.md, SETUP.md, figures/
PLAN.md          # research questions and plan (Korean)
```

## Limitations

- One checkpoint and one benchmark, in simulation. There is no second fine-tuned model and no real robot. `scripts/finetune_libero.py` exists but has not been run.
- Fewer denoising steps and injected latency were measured separately. The condition that combines them (1 step with its own 100 ms latency, against 10 steps with 200 ms) has not been run, so the claim that a faster model recovers the success rate lost to latency is not tested yet.
- Quantization rounds weights only. There is no activation quantization, no calibration data and no quantization-aware training. The result says which component is weakest under this method. It does not say that the language model cannot run at 4 bits.
- 200 episodes per condition cannot resolve differences below about 6 points.
- Only inference latency is injected. Camera and communication latency are not modeled, and chunks are not blended at the switch (no temporal ensembling or RTC).
- Success is judged by the final goal only. The rollouts were not inspected, so what the policy does in failed episodes is not known.
- `tests/test_run_episode_fake_env.py` needs a GPU and its result was not recorded. CI runs lint and the CPU unit tests.

## Not run yet

1. 1 denoising step with a delay of 2 steps against 10 denoising steps with a delay of 4, over 800 episodes. The expected difference is about 3 points, which 200 episodes cannot resolve.
2. Execution lengths of 5, 20 and 30 steps. 5 steps ran for 155 episodes and does not differ from 10 steps so far.
3. Fine-tuning a second model under the same settings as the public checkpoint and repeating sections 4 to 7.
4. Shrinking the prefix (number of visual tokens, language-model layers, reusing the prefix between consecutive chunks), attention and KV ablation of language tokens, temporal ensembling and RTC under latency.

The commands for 1 to 3 are in [docs/experiments.md](docs/experiments.md).

## References

- Shukor et al., [SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics](https://arxiv.org/abs/2506.01844), 2025
- Liu et al., [LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning](https://arxiv.org/abs/2306.03310), 2023
- Cadene et al., [LeRobot](https://github.com/huggingface/lerobot), 2024
- Lipman et al., [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), 2022
- Black et al., [π0: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164), 2024
- Zhao et al., [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705), 2023
- Black, Galliker and Levine, [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339), 2025
- Fei et al., [LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models](https://arxiv.org/abs/2510.13626), 2025

## License

MIT, see [LICENSE](LICENSE). The checkpoint, LIBERO and LeRobot have their own licenses.
