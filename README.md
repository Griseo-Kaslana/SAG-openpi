# SAG-openpi

Implementation of **Speculative Action Generation (SAG)** for the PyTorch π₀.₅ model in [openpi](https://github.com/Physical-Intelligence/openpi).

[![Paper arXiv](https://img.shields.io/badge/Paper-arXiv-b31b1b)](https://arxiv.org/abs/2611.36009) [![Project Page](https://img.shields.io/badge/Project-Page-2563eb)](https://sag-wam.github.io/) [![SAG Main Repository](https://img.shields.io/badge/SAG-Main_Repository-24292f)](https://github.com/Griseo-Kaslana/SAG)

## Table of Contents

- [1. Installation](#1-installation)
- [2. Pretrained Checkpoints](#2-pretrained-checkpoints)
- [3. Task Performance Evaluation](#3-task-performance-evaluation)
- [4. Inference Latency Evaluation](#4-inference-latency-evaluation)
- [5. Training](#5-training)
- [6. Acknowledgements and License](#6-acknowledgements-and-license)
- [7. Citation](#7-citation)

## 1. Installation

We support two evaluation modes, each with a corresponding installation setup:

- **Direct:** The model and simulator run in the same process, using one environment containing both model and simulator dependencies.
- **Server–client:** The model runs on a WebSocket server, while simulator clients send observations and receive actions. The server and clients use separate environments, allowing multiple clients to share one model instance.

Both modes support LIBERO, LIBERO-Plus, and RoboTwin 2.0.

We manage the model environment with [uv](https://docs.astral.sh/uv/), using Python 3.11 and PyTorch 2.7.1, following the original openpi configuration.

First, clone the repository:

```bash
git clone --recurse-submodules https://github.com/Griseo-Kaslana/SAG-openpi.git
cd SAG-openpi
```

### 1.1 Model Environment

```bash
GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11 --link-mode copy
cp -r src/openpi/models_pytorch/transformers_replace/* \
  .venv/lib/python3.11/site-packages/transformers/
```

The Transformers replacement files are required by openpi's PyTorch model.

### 1.2 Simulator Setup

- **Direct:** Add the selected simulator to the model environment, following [Direct setup](docs/INSTALLATION.md#direct-evaluation).
- **Server–client:** Install a separate [client environment](docs/INSTALLATION.md#simulator-clients) for each benchmark.

For more details, see the [installation guide](docs/INSTALLATION.md).

## 2. Pretrained Checkpoints

SAG uses the original model weights without additional training.

### 2.1 LIBERO and LIBERO-Plus

Download the official π₀.₅ LIBERO checkpoint and convert it with openpi's conversion script:

```bash
JAX_CHECKPOINT=$(uv run python -c \
  "from openpi.shared.download import maybe_download; print(maybe_download('gs://openpi-assets/checkpoints/pi05_libero'))")

uv run examples/convert_jax_model_to_pytorch.py \
  --checkpoint-dir "$JAX_CHECKPOINT" \
  --config-name pi05_libero \
  --output-path checkpoints/pi05_libero_pytorch
```

The converted checkpoint includes the normalization assets. LIBERO-Plus uses the same checkpoint.

### 2.2 RoboTwin 2.0

Download the [Motus π₀.₅ RoboTwin checkpoint](https://huggingface.co/motus-robotics/pi0.5_robotwin2), which is already in PyTorch format:

```bash
uvx --from huggingface-hub hf download motus-robotics/pi0.5_robotwin2 \
  --local-dir checkpoints/pi05_robotwin2_motus
```

Keep the `assets/` directory alongside `model.safetensors` for action normalization.

## 3. Task Performance Evaluation

Set `METHOD` to one of the following:

| Method | Inference&nbsp;Mode | Description |
| --- | --- | --- |
| Base | `base` | Original openpi Euler sampler. |
| [**SAG&#8209;Residual**](src/openpi/models_pytorch/flow_speculative.py) | `sag_residual` | Adapts speculative sampling to deterministic action denoising using a local residual criterion for acceptance and Euler updates for correction. |
| [**SAG&#8209;Coupling**](src/openpi/models_pytorch/flow_speculative.py) | `sag_coupling` | Reformulates action denoising as a stochastic differential equation to enable probabilistic acceptance and uses reflection maximal coupling for correction. |

See `PI0Pytorch.sample_actions()` in [pi0_pytorch.py](src/openpi/models_pytorch/pi0_pytorch.py) for the sampler dispatch.

- **Direct evaluation:** Use the benchmark worker with `--local-policy`. Each worker loads its own model through the [same policy factory as the server](src/openpi/serving/local_eval_policy.py).
- **Server–client evaluation:**

  - **Automatic launch:** Starts the servers and clients on the same machine and stops the servers when evaluation finishes. `NUM_GPUS` sets the GPU count, with one model server per GPU. `CLIENTS_PER_GPU` sets parallel simulator clients per server.
  - **Manual launch:** Start the policy server first, then run the simulator client in a separate terminal. Use `CUDA_VISIBLE_DEVICES` to select the server GPU. Sampling settings are controlled by the server.

Automatic launch uses `.venv/bin/python` for the model and `.venvs/<benchmark>-client/bin/python` for clients. Set `SERVER_PYTHON` and `CLIENT_PYTHON` for custom environments. Use `GPU_IDS=0,2` to select specific GPUs and `BASE_PORT=8000` to choose the starting port.

### 3.1 Sampling Settings

The defaults below apply to both task and latency evaluation.

<details>
<summary>Default parameters and overrides</summary>

| Parameter | Symbol | LIBERO / Plus | RoboTwin |
| --- | :---: | :---: | :---: |
| `num_inference_steps` | $K$ | 10 | 10 |
| `sag_residual_window_size` | $M$ | 4 | 8 |
| `sag_residual_threshold` | $\delta$ | 0.40 | 0.40 |
| `sag_coupling_window_size` | $M$ | 4 | 4 |
| `sag_coupling_lambda` | $\lambda$ | 0.1 | 0.1 |
| `sag_coupling_lambda_last_step` | — | None | 0.01 |

For automatic launch, set the corresponding uppercase environment variable. For Direct, manual model servers, and latency evaluation, append the corresponding hyphenated option:

```bash
SAG_RESIDUAL_WINDOW_SIZE=8 bash scripts/run_libero_eval.sh sag_residual
# Direct / model server / latency run: append --sag-residual-window-size 8
```

Use a new output directory when changing model or evaluation settings. π₀.₅ retains openpi's linear integration schedule.

</details>

### 3.2 LIBERO

By default, evaluation covers all four suites, with 50 trials per task. It retains openpi's seed 7, ten settling steps, and five executed actions per policy call.

<details>
<summary>Direct evaluation</summary>

```bash
source .venv/bin/activate
METHOD=sag_residual
OUTPUT_ROOT="outputs/libero/direct/$METHOD"

for SUITE in libero_spatial libero_object libero_goal libero_10; do
  python examples/libero/eval_worker.py \
    --local-policy --action-infer-mode "$METHOD" \
    --task-suite-name "$SUITE" --task-ids 0,1,2,3,4,5,6,7,8,9 \
    --num-trials-per-task 50 --seed 7 \
    --output-file "$OUTPUT_ROOT/results/$SUITE.jsonl"
done
python scripts/summarize_libero_eval.py "$OUTPUT_ROOT"
```

</details>

<details>
<summary>Server–client: automatic launch (same machine)</summary>

```bash
METHOD=sag_residual
NUM_GPUS=1 CLIENTS_PER_GPU=2 \
  bash scripts/run_libero_eval.sh "$METHOD"

# Select suites or change the trial count:
# SUITES=libero_spatial,libero_goal NUM_TRIALS_PER_TASK=50 \
#   bash scripts/run_libero_eval.sh "$METHOD"
```

</details>

<details>
<summary>Server–client: manual launch</summary>

**Terminal 1 — Start the policy server:**

```bash
METHOD=sag_residual

CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve_policy.py \
  --host 0.0.0.0 --port 8000 \
  --action-infer-mode "$METHOD" --num-inference-steps 10 \
  --disable-pytorch-compile \
  policy:checkpoint --policy.config pi05_libero \
  --policy.dir checkpoints/pi05_libero_pytorch
```

**Terminal 2 — Run evaluation clients:**

```bash
source .venvs/libero-client/bin/activate
METHOD=sag_residual
OUTPUT_ROOT="outputs/libero/manual/$METHOD"

for SUITE in libero_spatial libero_object libero_goal libero_10; do
  python examples/libero/eval_worker.py \
    --host 127.0.0.1 --port 8000 \
    --task-suite-name "$SUITE" --task-ids 0,1,2,3,4,5,6,7,8,9 \
    --num-trials-per-task 50 --seed 7 \
    --output-file "$OUTPUT_ROOT/results/$SUITE.jsonl"
done
python scripts/summarize_libero_eval.py "$OUTPUT_ROOT"
```

</details>

<details>
<summary>Outputs</summary>

`summary.json` records per-suite and overall success rates. Episode records include task IDs, seeds, outcomes, and inference timings.

</details>

### 3.3 LIBERO-Plus

Evaluation uses the fixed 15% subset in `tasks.txt`, covering 1,506 task instances with one rollout per instance.

Use `--tasks-file` to select another manifest containing `suite,task_id` lines.

<details>
<summary>Direct evaluation</summary>

Activate an environment containing both the model and LIBERO-Plus.

```bash
METHOD=sag_residual
OUTPUT_ROOT="outputs/libero-plus/direct/$METHOD"

python examples/libero_plus/eval_worker.py \
  --local-policy --action-infer-mode "$METHOD" \
  --tasks-file tasks.txt --seed 42 \
  --output-dir "$OUTPUT_ROOT/results"
python scripts/summarize_libero_plus_eval.py "$OUTPUT_ROOT"
```

</details>

<details>
<summary>Server–client: automatic launch (same machine)</summary>

```bash
METHOD=sag_residual
NUM_GPUS=1 CLIENTS_PER_GPU=2 \
  bash scripts/run_libero_plus_eval.sh "$METHOD"

# TASK_FILE=tasks.txt bash scripts/run_libero_plus_eval.sh "$METHOD"  # Replace with a custom task list.
```

</details>

<details>
<summary>Server–client: manual launch</summary>

**Terminal 1 — Start the policy server:**

```bash
METHOD=sag_residual

CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve_policy.py \
  --host 0.0.0.0 --port 8000 \
  --action-infer-mode "$METHOD" --num-inference-steps 10 \
  --disable-pytorch-compile \
  policy:checkpoint --policy.config pi05_libero \
  --policy.dir checkpoints/pi05_libero_pytorch
```

**Terminal 2 — Run evaluation clients:**

```bash
source .venvs/libero-plus-client/bin/activate
METHOD=sag_residual
OUTPUT_ROOT="outputs/libero-plus/manual/$METHOD"

python examples/libero_plus/eval_worker.py \
  --host 127.0.0.1 --port 8000 \
  --tasks-file tasks.txt --seed 42 \
  --output-dir "$OUTPUT_ROOT/results"
python scripts/summarize_libero_plus_eval.py "$OUTPUT_ROOT"
```

</details>

<details>
<summary>Outputs</summary>

`summary.json` records per-category, per-suite, and overall success rates.

</details>

### 3.4 RoboTwin 2.0

Evaluation covers 50 tasks in the clean and randomized settings, with 100 episodes per task and setting and `unseen` instructions. π₀.₅ predicts and executes 32 actions per policy call.

<details>
<summary>Direct evaluation</summary>

Activate an environment containing both the model and RoboTwin. Prepare the seed lists once, then evaluate each task and setting:

```bash
REPO_ROOT="$PWD"
export ROBOTWIN_ROOT="$REPO_ROOT/third_party/RoboTwin"
METHOD=sag_residual
OUTPUT_ROOT="$REPO_ROOT/outputs/robotwin/direct/$METHOD"

python scripts/prepare_robotwin_seeds.py --episode-count 100 --seed 42

for SEED_LIST in "$REPO_ROOT"/outputs/robotwin/seeds/*.json; do
  [[ "$SEED_LIST" == *.config.json ]] && continue
  CONDITION=$(basename "$SEED_LIST" .json)
  TASK=${CONDITION%_*}
  SETTING=${CONDITION##*_}
  (
    cd "$ROBOTWIN_ROOT"
    python "$REPO_ROOT/examples/robotwin/eval_worker.py" \
      --local-policy --action-infer-mode "$METHOD" \
      --checkpoint-dir "$REPO_ROOT/checkpoints/pi05_robotwin2_motus" \
      --seed-list "$SEED_LIST" --episode-count 100 --replan-steps 32 \
      --episodes-output "$OUTPUT_ROOT/conditions/$CONDITION/episodes.jsonl" \
      -- --config "$REPO_ROOT/examples/robotwin/deploy_policy.yml" \
      --overrides --task_name "$TASK" --task_config "demo_$SETTING" \
      --ckpt_setting "$METHOD" --seed 42 --instruction_type unseen
  )
done
python scripts/summarize_robotwin_eval.py "$OUTPUT_ROOT"
```

</details>

<details>
<summary>Server–client: automatic launch (same machine)</summary>

```bash
METHOD=sag_residual
export ROBOTWIN_ROOT="$PWD/third_party/RoboTwin"

NUM_GPUS=1 CLIENTS_PER_GPU=2 \
  bash scripts/run_robotwin_eval.sh "$METHOD"

# Select tasks, settings, or the episode count:
# CONDITIONS=adjust_bottle,click_bell SETTINGS=clean EPISODES_PER_CONDITION=100 \
#   bash scripts/run_robotwin_eval.sh "$METHOD"
```

</details>

<details>
<summary>Server–client: manual launch</summary>

**Terminal 1 — Start the policy server:**

```bash
METHOD=sag_residual

CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve_policy.py \
  --host 0.0.0.0 --port 8000 \
  --action-infer-mode "$METHOD" --num-inference-steps 10 \
  --disable-pytorch-compile \
  --sag-residual-window-size 8 --sag-residual-threshold 0.40 \
  --sag-coupling-window-size 4 --sag-coupling-lambda 0.1 \
  --sag-coupling-lambda-last-step 0.01 \
  policy:checkpoint --policy.config pi05_robotwin \
  --policy.dir checkpoints/pi05_robotwin2_motus
```

**Terminal 2 — Run evaluation clients:**

```bash
source .venvs/robotwin-client/bin/activate
REPO_ROOT="$PWD"
export ROBOTWIN_ROOT="$REPO_ROOT/third_party/RoboTwin"
METHOD=sag_residual
OUTPUT_ROOT="$REPO_ROOT/outputs/robotwin/manual/$METHOD"

python scripts/prepare_robotwin_seeds.py --episode-count 100 --seed 42

for SEED_LIST in "$REPO_ROOT"/outputs/robotwin/seeds/*.json; do
  [[ "$SEED_LIST" == *.config.json ]] && continue
  CONDITION=$(basename "$SEED_LIST" .json)
  TASK=${CONDITION%_*}
  SETTING=${CONDITION##*_}
  (
    cd "$ROBOTWIN_ROOT"
    python "$REPO_ROOT/examples/robotwin/eval_worker.py" \
      --host 127.0.0.1 --port 8000 \
      --seed-list "$SEED_LIST" --episode-count 100 --replan-steps 32 \
      --episodes-output "$OUTPUT_ROOT/conditions/$CONDITION/episodes.jsonl" \
      -- --config "$REPO_ROOT/examples/robotwin/deploy_policy.yml" \
      --overrides --task_name "$TASK" --task_config "demo_$SETTING" \
      --ckpt_setting "$METHOD" --seed 42 --instruction_type unseen
  )
done
python scripts/summarize_robotwin_eval.py "$OUTPUT_ROOT"
```

</details>

<details>
<summary>Outputs and RoboTwin notes</summary>

- `summary.csv`: Per-task and per-setting success rates and `successes/valid` counts.
- `summary.json`: Clean and Randomized summaries, including their mean.
- `episodes.jsonl`: Per-episode seeds, status, outcomes, action counts, and elapsed time.

**Seed preparation:** The first run prepares scene seeds and instructions using RoboTwin's expert and initialization checks and saves them under `outputs/robotwin/seeds/`. Later runs reuse these lists across methods and modes. To prepare a subset, append `--tasks adjust_bottle click_bell --settings clean` to `scripts/prepare_robotwin_seeds.py`. Use a new `--output-dir` when changing the random seed or episode count. Point the evaluation commands to that directory, or set `SEED_LIST_DIR` for automatic launch.

**Metrics:** Initialization errors are retried up to three additional times. Persistent initialization errors and timeouts are excluded from success rates. Partial runs still report the rate and `successes/valid` count, such as `61.22% (60/98)`.

**Comparison:** Check `episodes.jsonl` to confirm matching valid seeds and episode indices across methods.

**Hangs & resuming:** During automatic launch, if no episode is recorded for 600 seconds, the launcher stops the worker, records the timeout, and resumes the remaining episodes. Rerunning with the same output directory retains recorded episodes.

</details>

## 4. Inference Latency Evaluation

We evaluate the action generation and overall inference latency of Base, SAG-Residual, and SAG-Coupling using the same saved observations.

### 4.1 Evaluation Setup

Capture observations in the simulator environment, then run measurements in the model environment. Direct environments support both steps.

Measurements use eager inference, batch size 1, and CUDA events. Image preprocessing, text encoding, and action postprocessing are excluded. Defaults are 5 warmup runs and 10 timed runs per observation and random stream.

Append `--warmup` or `--iterations` to `run` to change the measurement counts. For integration steps and SAG parameters, see [Sampling Settings](#31-sampling-settings).

- **Inputs:** `outputs/latency/<benchmark>/inputs/` by default. Override with `--input-dir` in both `capture` and `run`.
- **Outputs:** `outputs/latency/<benchmark>/` by default. Override with `--output-dir` in `run`.

### 4.2 LIBERO

Capture four observations, one per suite from the first task and its first official initial state. SAG-Coupling uses eight random streams per observation. Base and SAG-Residual use one.

<details>
<summary>Capture inputs and measure latency</summary>

```bash
source .venvs/libero-client/bin/activate

# Capture inputs
python scripts/run_latency_evaluation.py capture --benchmark libero

# Switch to the model environment
source .venv/bin/activate

# Evaluate latency
python scripts/run_latency_evaluation.py run --benchmark libero
```

To select another task per suite, append `--tasks libero_spatial:0,libero_object:0,libero_goal:0,libero_10:0` to `capture` and edit the task IDs.

</details>

### 4.3 LIBERO-Plus

Use the LIBERO-Plus environment and capture a separate set of inputs. Task selection and measurement options follow [LIBERO](#42-libero).

<details>
<summary>Capture inputs and measure latency</summary>

```bash
source .venvs/libero-plus-client/bin/activate
python scripts/run_latency_evaluation.py capture --benchmark libero-plus

# Switch to the model environment
source .venv/bin/activate
python scripts/run_latency_evaluation.py run --benchmark libero-plus
```

</details>

### 4.4 RoboTwin 2.0

Capture nine observations, six clean and three randomized, at the first policy request of each selected task and setting. Existing evaluation seeds are reused. Otherwise, capture prepares one valid scene per selected task and setting. Reuse the saved observations across methods.

<details>
<summary>Capture inputs and measure latency</summary>

```bash
source .venvs/robotwin-client/bin/activate

# Capture inputs
python scripts/run_latency_evaluation.py capture --benchmark robotwin

# Switch to the model environment
source .venv/bin/activate

# Evaluate latency
python scripts/run_latency_evaluation.py run --benchmark robotwin
```

Use `--conditions` on `capture` and `--suites` on `run` to select the same comma-separated task/setting names. RoboTwin uses one random stream per observation.

</details>

### 4.5 Outputs

- `summary.csv`: Mean and standard deviation of inference latency in milliseconds.
- `summary.json`: Aggregated timings and individual timing samples.
- `<method>/<input>.json`: Per-input timings, random streams, and sampling settings.

Pass `--methods base` to `run` to measure only the original sampler.

## 5. Training

SAG requires no additional training. For users who want to fine-tune π₀.₅, we retain the original [openpi training pipeline](https://github.com/Physical-Intelligence/openpi#fine-tuning-base-models-on-your-own-data).

<details>
<summary>openpi training instructions</summary>

The `pi05_libero` config uses the [LIBERO LeRobot dataset](https://huggingface.co/datasets/physical-intelligence/libero), which the data loader downloads on first use.

```bash
JAX_BASE=$(uv run python -c \
  "from openpi.shared.download import maybe_download; print(maybe_download('gs://openpi-assets/checkpoints/pi05_base'))")

uv run examples/convert_jax_model_to_pytorch.py \
  --checkpoint-dir "$JAX_BASE" --config-name pi05_libero \
  --output-path checkpoints/pi05_base_pytorch

uv run scripts/compute_norm_stats.py --config-name pi05_libero
uv run scripts/train_pytorch.py pi05_libero \
  --exp-name pi05_libero_finetune \
  --pytorch-weight-path checkpoints/pi05_base_pytorch
```

The upstream JAX trainer is also retained in `scripts/train.py`. RoboTwin uses an externally trained Motus checkpoint, rather than an openpi training recipe.

</details>

## 6. Acknowledgements and License

This repository builds on [openpi](https://github.com/Physical-Intelligence/openpi). We thank the authors of openpi, LIBERO, LIBERO-Plus, RoboTwin, and Motus for their open-source contributions.

This repository follows openpi's [Apache-2.0 License](LICENSE).

## 7. Citation

If you find SAG useful for your research, please cite:

```bibtex
@misc{xiu2026speculative,
  title         = {Speculative Action Generation for World Action Models},
  author        = {Xiu, Lingkun and Wang, Xiaobo and Wei, Bingwen and Zhao, Ruoyu and Ning, Jiahong and Li, Maoqing and Wan, Renquan and Zhang, Xiao-Ping and Yu, Jincheng and Chen, Xinlei},
  year          = {2026},
  eprint        = {2611.36009},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.36009}
}
```
