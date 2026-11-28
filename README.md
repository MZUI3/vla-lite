# vla-lite

[![CI](https://github.com/MZUI3/vla-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/MZUI3/vla-lite/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.7+](https://img.shields.io/badge/PyTorch-2.7%2B-EE4C2C?logo=pytorch&logoColor=white)
[![License: MIT](https://img.shields.io/github/license/MZUI3/vla-lite)](LICENSE)

English | [한국어](README.ko.md)

vla-lite measures where SmolVLA, a vision-language-action model with about 450M parameters, spends its inference time on the LIBERO benchmark, and which parts of that computation can be reduced without lowering the closed-loop success rate. A policy acts on its own outputs, so a change that looks harmless in offline error can still fail in closed loop, and outcomes of single episodes flip from run to run. For that reason every change is judged by rerunning the same episodes as the baseline and comparing the two runs episode by episode. The model, the checkpoint and the simulator come from [LeRobot](https://github.com/huggingface/lerobot) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). The evaluation harness, latency injection, per-component weight quantization, stage profiler and statistics are part of this repository.

![Latency share and 4-bit sensitivity of each component](docs/figures/en/overview.png)

## Results

The setup:

- **Model:** `lerobot/smolvla_libero`, the public SmolVLA checkpoint fine-tuned on LIBERO.
- **Benchmark:** LIBERO, 4 suites (Spatial, Object, Goal, Long) × 10 tasks, controlled at 20 Hz (50 ms per step).
- **Hardware:** all closed-loop runs on one RTX 5060 Ti. Latency was also profiled on an RTX 3060.
- **Baseline:** 10 actions executed per predicted chunk (`n_action_steps=10`), 20 initial states per task, 800 episodes: 82.5% (95% CI 79.7 to 85.0). The SmolVLA paper reports 82.8 for the same setting (Table 13).
- **Comparison:** each condition reruns initial states 0 to 4 of every task (200 episodes) with the same seeds as the baseline, which scores 82.0% on those episodes. "Improved / worsened" counts the episodes that changed from failure to success and from success to failure, and p is the exact McNemar test on those two counts.
- **Resolution:** changing only the noise seed already flips 25 of 200 episodes. With that many flips, 200 episodes cannot resolve differences below about 6 points, so "the success rate holds" below means "no large drop".

| Condition | Success rate (95% CI) | Improved / worsened | p |
|---|---|---|---|
| baseline: 10 denoising steps, no latency, original weights | 82.0% (76.1 to 86.7) | | |
| different noise seed | 82.5% (76.6 to 87.1) | 13 / 12 | 1.00 |
| 5 denoising steps (151 ms per chunk, baseline 199 ms) | 83.0% (77.2 to 87.6) | 8 / 6 | 0.79 |
| 3 denoising steps (106 ms) | 78.0% (71.8 to 83.2) | 5 / 13 | 0.10 |
| 2 denoising steps (87 ms) | 82.0% (76.1 to 86.7) | 11 / 11 | 1.00 |
| 1 denoising step (**65 ms**) | 80.5% (74.5 to 85.4) | 9 / 12 | 0.66 |
| 100 ms of injected latency | 78.5% (72.3 to 83.6) | 9 / 16 | 0.23 |
| 200 ms | 75.5% (69.1 to 80.9) | 6 / 19 | 0.015 |
| 500 ms | **66.5%** (59.7 to 72.7) | 6 / 37 | < 0.001 |
| 8-bit weights, all components | 84.0% (78.3 to 88.4) | 7 / 3 | 0.34 |
| 4-bit weights, action expert | 80.5% (74.5 to 85.4) | 13 / 16 | 0.71 |
| 4-bit weights, vision encoder | 78.5% (72.3 to 83.6) | 13 / 20 | 0.30 |
| 4-bit weights, language model | **36.0%** (29.7 to 42.9) | 7 / 99 | < 0.001 |
| empty instruction | 1.5% (0.5 to 4.3) | 0 / 161 | < 0.001 |
| another task's instruction | 9.5% (6.2 to 14.4) | 3 / 148 | < 0.001 |

Per-suite numbers and the full record are in [docs/results.md](docs/results.md) and [docs/eval_gap.md](docs/eval_gap.md) (both in Korean). The raw episodes are in `results/`.

**Why the default setting scores 60%: execution length**

![Offline chunk error and closed-loop success rate](docs/figures/en/eval_gap.png)

- With its default config the checkpoint reaches 64% on LIBERO-Spatial, and the paper reports 90%. The default executes all 50 predicted steps (2.5 s) before it observes again. The paper's simulation numbers were obtained by predicting again after every executed action.
- Changing only `n_action_steps` from 50 to 10 raises the success rate from 60.0% to **81.7%** on the same 120 episodes (LIBERO-Spatial and LIBERO-Long, 3 tasks × 20 episodes each). 30 episodes go from failure to success and 4 the other way (p < 0.001).
- On training data the predicted chunk is as accurate at step 49 as at step 0 (left plot). The prediction is fine. What fails is executing it for 2.5 s without correcting the small position errors that build up on the way (right plot).
- More feedback is not always better. Predicting again at every step scores 58% on LIBERO-Long against 73% for every 10 steps. A likely reason is that consecutive chunks, each sampled from new noise, pick different trajectories. This was not verified.
- The step limit, the control frequency, the evaluation code and the render resolution were checked as well and are not the main cause.

**Where the time goes: the action expert, and most of it can be cut**

![Latency and success rate by number of denoising steps](docs/figures/en/flow_steps.png)

- The language model has about twice the parameters of the action expert (205M and 98M). The action expert, however, runs 10 times per chunk, and it takes 81% of the 200 ms on the RTX 5060 Ti and 79% of the 461 ms on the RTX 3060.
- With 5, 3, 2 or 1 denoising steps no condition differs significantly from the baseline. Pooled over the four it is 80.9% against 82.0% (p = 0.36). The 78.0% at 3 steps sits between better results at 5, 2 and 1, so it does not look like an effect of the step count.
- At 1 step the latency is 65 ms, which is 2 control steps where the baseline needs 4. One integration step seems to be enough for this checkpoint on LIBERO. Why it is enough was not investigated.
- At 1 step, 43 of the 65 ms are the vision encoder and the language model, so the next thing to shrink is the prefix.

**What latency costs**

![Success rate under injected latency](docs/figures/en/delay.png)

- The numbers so far come from a simulator that waits for inference. A robot does not wait. With latency injection a chunk arrives `delay` control steps after it was requested, the previous chunk keeps executing in the meantime, and the actions of the new chunk that are already in the past are dropped.
- The success rate falls by about 3 points per 100 ms in this range: 6.5 points at 200 ms and 15.5 points at 500 ms.
- 200 ms is the measured latency of the RTX 5060 Ti, and 500 ms corresponds to the RTX 3060 (461 ms, rounded up to control steps). The same checkpoint is a 75.5% policy on one GPU and a 66.5% policy on the other.
- Long tasks lose more. At 500 ms LIBERO-Long falls from 70% to 48%, and the other three suites from 86.0% to 72.7%.

**What breaks at 4 bits: the language model**

![Offline error and closed-loop success rate per quantized component](docs/figures/en/quantization.png)

- The weights of one component are rounded to a low-bit grid and the rest of the model is left unchanged. The model still runs in floating point, so this measures sensitivity to precision loss and says nothing about speed.
- 8 bits cost nothing, even in every component at once.
- At 4 bits the relative weight error is similar for the three components (0.10 to 0.13), but only the language model loses success rate, and it loses 46 points. The action expert, which takes 81% of the latency, is the component that tolerates both 1 denoising step and 4-bit weights.
- The offline chunk error orders the conditions the same way as the closed-loop result but does not show where it breaks. The vision encoder at 4 bits has 2.3 times the offline error and loses 3.5 points. The language model has 3.3 times the error and loses 46.

**Whether the instruction is used: it depends on the suite**

| Instruction given to the policy | Spatial | Object | Goal | Long |
|---|---|---|---|---|
| original | 80% | 84% | 94% | 70% |
| empty | 0% | 4% | 0% | 2% |
| another task's instruction (success on the original task) | 0% | 38% | 0% | 0% |

- In LIBERO-Goal the 10 tasks share one scene. Given the next task's instruction, the policy does the instructed task in **42 of 50** episodes and the original task in none.
- In LIBERO-Object the instructed object is in the scene in 25 episodes. The policy never moves it, and in 7 of them it moves the original object. Here the scene decides more than the text does.
- This matches the quantization result. With the language model at 4 bits, LIBERO-Goal falls from 94% to 14% and LIBERO-Object only from 84% to 64%.
- Before the experiment the expectation was that suites with a different scene per task (Spatial, Object) would still work without the instruction. They do not: with an empty instruction 3 of 200 episodes succeed.

## Measurement notes

These problems came up along the way. None of them raises an error, and each one would have put a wrong number in the tables above.

- **The checkpoint's default is the open-loop setting.** `lerobot-eval` and `eval_baseline.py` without `--n-action-steps` both execute 50 steps per chunk, which gives 60% and looks like a broken model or a broken harness.
- **A numerical flag changes single episodes.** One of two evaluation scripts enabled TF32. With identical seeds, 9 of 120 episodes had a different outcome (5 one way, 4 the other). The flags now live in the harness, and paired comparisons are made only between runs from the same PC and the same settings. A different GPU changes 8 of 60.
- **Latency recorded during a rollout is not the model's latency.** With two experiments sharing the GPU, the same model logged 224 to 386 ms per chunk. The latency numbers in this README come from the profiler run on its own.
- **An empty instruction is out of distribution.** The policy never saw an empty string in training, so the 1.5% alone does not show that it reads the instruction. The evidence for that is the swapped instruction on LIBERO-Goal.
- **"Did the instructed task instead" cannot be judged everywhere.** Every LIBERO-Spatial goal is defined on an object with the same name, so reaching another task's goal means nothing there. In LIBERO-Object and LIBERO-Long it is judged only in the 25 and 5 episodes where the instructed objects are in the scene.
- **A second public checkpoint was left out.** `HuggingFaceVLA/smolvla_libero` scores 55.8% and has 6 times the offline error. Its model card does not name the training dataset, so it could not be confirmed that the inputs are in the format it expects. No conclusion is drawn from it.

## Quick start

Requirements: an NVIDIA GPU with driver 570 or newer (inference peaks at 0.9 GB of VRAM; tested on an RTX 3060 and an RTX 5060 Ti), Windows 11 or Linux / WSL2, and Git. Python and the packages are installed by `uv` from `uv.lock`.

```bash
git clone https://github.com/MZUI3/vla-lite.git && cd vla-lite
bash scripts/setup.sh                                         # Linux / WSL2
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1    # Windows
uv run python scripts/run_experiments.py --report-only        # the Results table, from the committed results/exp
uv run python scripts/make_figures.py                         # every figure, from results/
```

The setup script installs `uv` if it is missing, runs `uv sync` (Python 3.12, PyTorch 2.11 with CUDA 12.8, LeRobot 0.6.1, LIBERO, MuJoCo) and then `scripts/check_env.py`. The last two commands need neither a GPU nor the simulator. On Windows, clone into a path without non-ASCII characters, because MuJoCo cannot open such paths. Other known problems are in [docs/SETUP.md](docs/SETUP.md) (Korean).

## Usage

- `scripts/eval_baseline.py` measures a checkpoint and writes `results/eval/<tag>/`. `--n-action-steps` sets the steps executed per chunk. Without it the checkpoint default of 50 is used. `--n-episodes` is the number of initial states per task (default 50), and `--suites` and `--tasks` select a subset.
- `scripts/run_experiments.py` reruns the baseline episodes under one changed setting and prints the paired comparison. `--groups` takes `check`, `seed`, `flow`, `delay`, `quant`, `lang` and `exec`. `--adhoc NAME:key=value,...` adds a one-off condition with the keys `num_steps`, `n_action_steps`, `delay`, `seed`, `quant` and `instruction`. `--n-episodes` is the number of initial states per task (default 5). `--report-only` prints the table from the files already in `results/exp`.
- `scripts/diag_eval_gap.py` runs the one-setting-at-a-time comparison behind the first result (`base`, `nact10`, `nact1`, `obs256`, `long`, `hfvla`).
- `scripts/profile_smolvla.py` times one chunk inference by stage and writes `results/profile/`. `--num-steps` sets the number of denoising steps.
- `scripts/diag_offline_chunk_error.py` measures prediction error by position in the chunk on training data, without the simulator. `--quant <vision|lm|expert|other|all>:<bits>` and `--num-steps` apply the same changes as the closed-loop runs. The first run downloads about 2 GB of training videos.
- `scripts/finetune_libero.py` fine-tunes `smolvla_base` with the settings read from the public checkpoint's `train_config.json`. It has not been run.
- `scripts/make_figures.py` writes `docs/figures/*.png` (Korean labels) and `docs/figures/en/*.png`.

```bash
uv run python scripts/eval_baseline.py --n-episodes 20 --n-action-steps 10                       # the baseline, 800 episodes
uv run python scripts/run_experiments.py --groups check seed flow                               # reruns, noise seed, denoising steps
uv run python scripts/run_experiments.py --groups delay quant lang                              # latency, quantization, instruction
uv run python scripts/run_experiments.py --adhoc steps1_delay2:num_steps=1,delay=2 --n-episodes 20   # a combined condition
uv run python scripts/run_experiments.py --adhoc q_expert6:quant=expert:6 --suites libero_goal  # one suite, 6-bit action expert
uv run python scripts/profile_smolvla.py --num-steps 1
uv run python scripts/diag_offline_chunk_error.py --quant lm:4
```

Every closed-loop run writes `episodes.jsonl` (one line per episode, appended as each episode ends, so an interrupted run resumes with the same command) and `meta.json` (the settings, GPU, package versions and commit). Outcomes of single episodes depend on the GPU and the numerical settings, so on another PC measure the baseline there first and pass it with `--reference`. Run times and the order used here are in [docs/experiments.md](docs/experiments.md), and the file format in [results/README.md](results/README.md) (both in Korean).

## What is measured

| Quantity | Meaning |
|---|---|
| Success rate | Share of episodes in which LIBERO's goal predicate for the task holds before the step limit. 95% Wilson interval. |
| Improved / worsened | Episodes that fail in the baseline and succeed in the condition, and the reverse. Episodes are matched by suite, task and initial state. |
| p | Exact two-sided McNemar test on those two counts. Episodes with the same outcome in both runs do not enter it. |
| Inference latency | Median wall time of one action-chunk inference (two cameras, state and instruction in, 50 actions out), measured without instrumentation and with nothing else on the GPU. |
| Latency by stage | Mean time of the vision encoder, the language-model prefix pass and the denoising steps, from a separate instrumented run. |
| Control steps | Latency rounded up to the control period of 50 ms. This is the `delay` that latency injection uses. |
| Offline chunk error | Mean difference between the predicted chunk and the demonstrated actions at 480 training observations, in units of the dataset's action standard deviation. |
| Did the instructed task | With a swapped instruction, whether the goal predicate of the instructed task holds in the same scene. Recorded only where the scene contains that task's objects and the goal does not already hold at the start. |

## How it works

- **Paired episodes.** Episode k of a task always starts from LIBERO's initial state k with seed 1000 + k, which also fixes the flow-matching noise. A condition and the baseline therefore start from the same state with the same noise and differ only in the changed setting.
- **Latency injection** ([chunk_exec.py](src/vla_lite/chunk_exec.py)). A new chunk is requested every 10 steps. A chunk requested at step t becomes usable at t + `delay`, and from then on step s executes its action number s − t. The first chunk is available at once, because a robot does not start moving without a plan. With a delay of 0 the scheduler executes exactly what the normal path does, which the `check_async` condition confirms (40 of 40 outcomes).
- **Weight quantization** ([quantize.py](src/vla_lite/quantize.py)). The `nn.Linear` and `nn.Conv2d` weights of one component are rounded to a symmetric grid with one scale per output channel. The scale of each channel comes from a search over clipping ranges that minimises the squared error. Scaling to the largest weight would spend most of the levels on a few outliers and overstate the damage.
- **Instruction replacement** ([eval_libero.py](src/vla_lite/eval_libero.py)). Only the text given to the policy changes. Success is still judged by the original task's goal, and the episode also ends when the goal of the instructed task is reached.
- **Numerical settings** are set in one place in the harness (TF32 and cuDNN autotuning on), so all scripts run the model the same way.

Simplifications to keep in mind:

- Latency is a fixed number of control steps. Camera and communication latency are not modeled, and consecutive chunks are not blended (no temporal ensembling or RTC).
- Quantization covers weights only: no activation quantization, no calibration data, no quantization-aware training.
- Success is the final goal predicate. The rollouts were not inspected, so what the policy does in failed episodes is not known.
- The wrong instruction is always the next task of the same suite.

## Project structure

```
src/vla_lite/eval_libero.py                       # rollouts, paired episodes, instruction replacement
src/vla_lite/chunk_exec.py, quantize.py           # latency injection, weight quantization
src/vla_lite/stats.py, eval_report.py             # Wilson interval, McNemar test, summaries
src/vla_lite/profiling.py, smolvla_utils.py       # stage timing, model loading
src/vla_lite/libero_dataset.py, libero_utils.py   # training-data reader, Windows workarounds
scripts/eval_baseline.py, run_experiments.py, diag_eval_gap.py          # closed-loop runs
scripts/profile_smolvla.py, diag_offline_chunk_error.py                 # latency, offline error
scripts/finetune_libero.py, make_figures.py                             # fine-tuning, figures
scripts/setup.sh, setup.ps1, check_env.py, smoke_*.py                   # installation and checks
results/                                          # committed episode records, summaries, profiles
docs/                                             # results.md, eval_gap.md, experiments.md, SETUP.md, figures/
tests/                                            # test_chunk_exec.py, test_quantize.py, test_run_episode_fake_env.py
PLAN.md                                           # research questions and plan (Korean)
```

## Tests

```bash
uv run pytest -q                                                    # everything; the GPU test skips itself without CUDA
uv run pytest -q tests/test_chunk_exec.py tests/test_quantize.py    # CPU only, 24 tests
```

`test_chunk_exec.py` checks the timing rules of the scheduler. `test_quantize.py` checks that only the named component changes, that each channel uses at most 2^bits levels, and that the clipping search beats scaling to the largest weight when there are outliers. `test_run_episode_fake_env.py` loads the real model on a GPU and runs it against a fake environment in place of the simulator. Its result was not recorded for this README. CI runs lint and the CPU tests.

## Limits

- One checkpoint and one benchmark, in simulation. There is no second fine-tuned model and no real robot.
- Fewer denoising steps and injected latency were measured separately. The condition that combines them (1 step with its own 100 ms, against 10 steps with 200 ms) has not been run, so the claim that a faster model recovers the success rate lost to latency is not tested yet. The expected difference is about 3 points, which needs 800 episodes.
- Execution lengths other than 10 were only partly measured (5 steps, 155 episodes, no difference so far).

The commands for the runs that are still open are in [docs/experiments.md](docs/experiments.md).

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
