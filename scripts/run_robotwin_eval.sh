#!/usr/bin/env bash
# RoboTwin frozen-seed evaluation for openpi pi05 (base / SAG-Residual / SAG-Coupling).
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

METHOD="${1:?usage: scripts/run_robotwin_eval.sh base|sag_residual|sag_coupling}"
case "${METHOD}" in
  base|sag_residual|sag_coupling) ;;
  *) echo "Unsupported method: ${METHOD}" >&2; exit 2 ;;
esac

# ---- External RoboTwin prerequisites (never copied into this repository) ----
ROBOTWIN_ROOT="${ROBOTWIN_ROOT:-${REPO_ROOT}/third_party/RoboTwin}"
SEED_LIST_DIR="${SEED_LIST_DIR:-${REPO_ROOT}/outputs/robotwin/seeds}"
BENCHMARK="robotwin"
source "${REPO_ROOT}/scripts/eval_common.sh"
WORKER_PYTHON="${CLIENT_PYTHON}"
CUDA_TOOLCHAIN="${CUDA_TOOLCHAIN:-}"

# ---- Eval configuration ----
EPISODES_PER_CONDITION="${EPISODES_PER_CONDITION:-100}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-10}"
REPLAN_STEPS="${REPLAN_STEPS:-32}"
# Paper defaults for pi0.5 on RoboTwin.
SAG_RESIDUAL_WINDOW_SIZE="${SAG_RESIDUAL_WINDOW_SIZE:-8}"
SAG_RESIDUAL_THRESHOLD="${SAG_RESIDUAL_THRESHOLD:-0.40}"
SAG_COUPLING_LAMBDA="${SAG_COUPLING_LAMBDA:-0.1}"
SAG_COUPLING_LAMBDA_LAST_STEP="${SAG_COUPLING_LAMBDA_LAST_STEP:-0.01}"
SAG_COUPLING_WINDOW_SIZE="${SAG_COUPLING_WINDOW_SIZE:-4}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/robotwin/${METHOD}}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${REPO_ROOT}/checkpoints/pi05_robotwin2_motus}"
mkdir -p "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/conditions"

IFS=',' read -r -a TASK_LIST <<< "${CONDITIONS:-all}"
IFS=',' read -r -a SETTING_LIST <<< "${SETTINGS:-clean,randomized}"
"${CLIENT_PYTHON}" scripts/prepare_robotwin_seeds.py \
  --robotwin-root "${ROBOTWIN_ROOT}" --output-dir "${SEED_LIST_DIR}" \
  --tasks "${TASK_LIST[@]}" --settings "${SETTING_LIST[@]}" \
  --episode-count "${EPISODES_PER_CONDITION}" --seed 42

for d in "${ROBOTWIN_ROOT}/script" "${SEED_LIST_DIR}"; do
  [ -d "${d}" ] || { echo "missing: ${d}" >&2; exit 1; }
done
if [[ "${WORKER_PYTHON}" == */* ]]; then
  [ -x "${WORKER_PYTHON}" ] || { echo "worker python missing: ${WORKER_PYTHON}" >&2; exit 1; }
else
  command -v "${WORKER_PYTHON}" >/dev/null || { echo "worker python missing: ${WORKER_PYTHON}" >&2; exit 1; }
fi

# ---- SAG parameters per method ----
EXTRA_SERVER_ARGS=()
case "${METHOD}" in
  sag_residual)
    EXTRA_SERVER_ARGS+=(--sag-residual-threshold "${SAG_RESIDUAL_THRESHOLD}" --sag-residual-window-size "${SAG_RESIDUAL_WINDOW_SIZE}")
    ;;
  sag_coupling)
    EXTRA_SERVER_ARGS+=(--sag-coupling-lambda "${SAG_COUPLING_LAMBDA}" --sag-coupling-window-size "${SAG_COUPLING_WINDOW_SIZE}" --sag-coupling-lambda-last-step "${SAG_COUPLING_LAMBDA_LAST_STEP}")
    ;;
esac

SERVER_PIDS=()
WORKER_PIDS=()
cleanup() {
  for pid in "${WORKER_PIDS[@]}"; do kill -TERM -- "-${pid}" 2>/dev/null || true; done
  for pid in "${SERVER_PIDS[@]}"; do kill -TERM -- "-${pid}" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

BASE_PORT="${BASE_PORT:-8000}"
for gpu in "${GPU_LIST[@]}"; do
  port=$((BASE_PORT + gpu))
  if ss -ltn | grep -q ":${port} "; then
    echo "Port ${port} must be free before starting the evaluation." >&2
    exit 1
  fi
done

for gpu in "${GPU_LIST[@]}"; do
  port=$((BASE_PORT + gpu))
  setsid env CUDA_VISIBLE_DEVICES="${gpu}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    "${SERVER_PYTHON}" scripts/serve_policy.py \
      --port "${port}" \
      --action-infer-mode "${METHOD}" \
      --num-inference-steps "${NUM_INFERENCE_STEPS}" \
      --disable-pytorch-compile \
      "${EXTRA_SERVER_ARGS[@]}" \
      policy:checkpoint \
      --policy.config=pi05_robotwin \
      --policy.dir="${CHECKPOINT_DIR}" \
      > "${OUTPUT_ROOT}/logs/server_gpu${gpu}.log" 2>&1 &
  SERVER_PIDS+=("$!")
done

ready=0
for _ in $(seq 1 150); do
  all_up=1
  for gpu in "${GPU_LIST[@]}"; do
    port=$((BASE_PORT + gpu))
    curl -fsS "http://127.0.0.1:${port}/healthz" >/dev/null 2>&1 || all_up=0
  done
  [ "${all_up}" -eq 1 ] && { ready=1; break; }
  for pid in "${SERVER_PIDS[@]}"; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "A policy server exited during startup; inspect ${OUTPUT_ROOT}/logs." >&2
      exit 1
    fi
  done
  sleep 2
done
if [ "${ready}" -ne 1 ]; then
  echo "Policy servers did not become ready in time." >&2
  exit 1
fi
echo "servers ready"

# ---- Build worker -> conditions assignment ----
TASKS_FILE="${OUTPUT_ROOT}/tasks.txt"
"${SERVER_PYTHON}" - "${SEED_LIST_DIR}" "${EPISODES_PER_CONDITION}" "${TASKS_FILE}" "${CONDITIONS:-}" "${SETTINGS:-clean,randomized}" <<'PY'
import json
import pathlib
import sys

seed_dir = pathlib.Path(sys.argv[1])
count = int(sys.argv[2])
out = pathlib.Path(sys.argv[3])
only = set(filter(None, sys.argv[4].split(",")))
if only == {"all"}:
    only = set()
settings = set(sys.argv[5].split(","))
conditions = []
for path in sorted(p for p in seed_dir.glob("*.json") if p.stem.endswith(("_clean", "_randomized"))):
    task = path.stem.rsplit("_", 1)[0]
    if path.stem.rsplit("_", 1)[1] not in settings:
        continue
    if only and task not in only:
        continue
    condition = path.stem  # <task>_<setting>
    frozen = json.loads(path.read_text())
    n = min(count, len(frozen["episodes"]))
    conditions.append((condition, n))
chunk = int(__import__("os").environ.get("CHUNK_EPISODES", "0") or 0)
with out.open("w") as f:
    for condition, n in conditions:
        if chunk > 0 and n > chunk:
            for start in range(0, n, chunk):
                f.write(f"{condition},{start},{min(chunk, n - start)}\n")
        else:
            f.write(f"{condition},0,{n}\n")
print(f"conditions={len(conditions)}")
PY

TOTAL_WORKERS=$((NUM_GPUS * CLIENTS_PER_GPU))
for worker in $(seq 0 $((TOTAL_WORKERS - 1))); do
  gpu=${GPU_LIST[$((worker % NUM_GPUS))]}
  port=$((BASE_PORT + gpu))
  setsid bash -c '
    set -euo pipefail
    WORKER_ID="$1"; GPU="$2"; PORT="$3"
    export CUDA_VISIBLE_DEVICES="${GPU}"
    export OPENPI_CLEAR_CACHE_FREQ=1
    if [ -n "'"${CUDA_TOOLCHAIN}"'" ]; then
      export CUDA_HOME="'"${CUDA_TOOLCHAIN}"'/targets/x86_64-linux"
      export PATH="${CUDA_HOME}/bin:'"${CUDA_TOOLCHAIN}"'/nvvm/bin:'"${CUDA_TOOLCHAIN}"'/bin:$PATH"
      export LD_LIBRARY_PATH="${CUDA_HOME}/lib:'"${CUDA_TOOLCHAIN}"'/nvvm/lib64:'"${CUDA_TOOLCHAIN}"'/lib:${LD_LIBRARY_PATH:-}"
    fi
    export WARP_CACHE_PATH="'"${OUTPUT_ROOT}"'/warp_cache/gpu${GPU}"
    export PYTHONUNBUFFERED=1
    export PYTHONPATH="'"${REPO_ROOT}"'/src:'"${REPO_ROOT}"'/packages/openpi-client/src"
    cd "'"${ROBOTWIN_ROOT}"'"
    WATCHDOG_IDLE="'"${WATCHDOG_IDLE_SECONDS:-600}"'"
    count_records() {
      local f="$1" lo="$2" hi="$3"
      [ -f "$f" ] || { echo 0; return; }
      "${SERVER_PYTHON}" "'"${REPO_ROOT}"'/scripts/robotwin_first_missing.py" --count-only "$f" "${lo}" "${hi}"
    }
    first_missing() {
      "${SERVER_PYTHON}" "'"${REPO_ROOT}"'/scripts/robotwin_first_missing.py" --inflight "$1" "$4"
    }
    child=""
    trap '"'"'if [ -n "${child}" ]; then kill -TERM "${child}" 2>/dev/null || true; fi; exit 130'"'"' INT TERM
    i=0
    worker_failed=0
    while IFS="," read -r condition ep_start n_eps; do
      if (( i % '"${TOTAL_WORKERS}"' != WORKER_ID )); then i=$((i+1)); continue; fi
      i=$((i+1))
      ep_start="${ep_start:-0}"
      task="${condition%_*}"
      setting="${condition##*_}"
      out_dir="'"${OUTPUT_ROOT}"'/conditions/${condition}"
      mkdir -p "${out_dir}"
      jsonl="${out_dir}/episodes.jsonl"
      echo "[worker ${WORKER_ID}] start ${condition} (gpu ${GPU}, port ${PORT})"
      crashes=0
      while true; do
        done_now=$(count_records "${jsonl}" "${ep_start}" "$((ep_start + n_eps))")
        if [ "${done_now}" -ge "${n_eps}" ]; then break; fi
        before_done=${done_now}
        worker_status=0
        timed_out=0
        "'"${WORKER_PYTHON}"'" "'"${REPO_ROOT}"'/examples/robotwin/eval_worker.py" \
          --seed-list "'"${SEED_LIST_DIR}"'/${condition}.json" \
          --start-index "${ep_start}" \
          --episode-count "${n_eps}" \
          --episodes-output "${jsonl}" \
          --host 127.0.0.1 --port "${PORT}" \
          --replan-steps "'"${REPLAN_STEPS}"'" \
          -- \
          --config "'"${REPO_ROOT}"'/examples/robotwin/deploy_policy.yml" \
          --overrides \
          --task_config "demo_${setting}" \
          --task_name "${task}" \
          --ckpt_setting "'"${METHOD}"'" \
          --seed 42 \
          --policy_name pi05_openpi \
          --instruction_type unseen \
          --eval_num_episodes "${n_eps}" \
          --eval_output_dir "${out_dir}/scratch" \
          >> "'"${OUTPUT_ROOT}"'/logs/worker_${WORKER_ID}.log" 2>&1 &
        child=$!
        last_done=$(count_records "${jsonl}" "${ep_start}" "$((ep_start + n_eps))")
        last_change=$(date +%s)
        while true; do
          if ! kill -0 "${child}" 2>/dev/null; then
            if wait "${child}" 2>/dev/null; then worker_status=0; else worker_status=$?; fi
            break
          fi
          sleep 15
          now_done=$(count_records "${jsonl}" "${ep_start}" "$((ep_start + n_eps))")
          if [ "${now_done}" != "${last_done}" ]; then
            last_done="${now_done}"
            last_change=$(date +%s)
          elif (( $(date +%s) - last_change > WATCHDOG_IDLE )); then
            missing=$(first_missing "${jsonl}" "'"${SEED_LIST_DIR}"'/${condition}.json" "${n_eps}" "${ep_start}")
            echo "[worker ${WORKER_ID}] WATCHDOG kill ${condition}, in-flight: ${missing}" \
              >> "'"${OUTPUT_ROOT}"'/logs/worker_${WORKER_ID}.log"
            timed_out=1
            kill -KILL -- "${child}" 2>/dev/null || true
            wait "${child}" 2>/dev/null || true
            if [ -n "${missing}" ]; then
              "${SERVER_PYTHON}" "'"${REPO_ROOT}"'/scripts/robotwin_mark_timeout.py" "${jsonl}" ${missing}
            fi
            break
          fi
        done
        child=""
        done_now=$(count_records "${jsonl}" "${ep_start}" "$((ep_start + n_eps))")
        if [ "${done_now}" -ge "${n_eps}" ]; then
          if [ "${worker_status}" -ne 0 ] && [ "${timed_out}" -eq 0 ]; then worker_failed=1; fi
          break
        fi
        if [ "${done_now}" -gt "${before_done}" ]; then
          crashes=0
        else
          crashes=$((crashes + 1))
        fi
        if [ "${crashes}" -gt 3 ]; then
          echo "[worker ${WORKER_ID}] CONDITION FAILED after ${crashes} attempts without progress: ${condition} (${done_now}/${n_eps}), exit=${worker_status}" \
            >> "'"${OUTPUT_ROOT}"'/logs/worker_${WORKER_ID}.log"
          worker_failed=1
          break
        fi
      done
    done < "'"${TASKS_FILE}"'"
    exit "${worker_failed}"
  ' _ "${worker}" "${gpu}" "${port}" > /dev/null 2>&1 &
  WORKER_PIDS+=("$!")
done

status=0
for pid in "${WORKER_PIDS[@]}"; do
  if ! wait "${pid}"; then status=1; fi
done

for pid in "${SERVER_PIDS[@]}"; do kill -TERM -- "-${pid}" 2>/dev/null || true; done
SERVER_PIDS=()

# Keep partial results even when a worker could not finish.
if ! "${SERVER_PYTHON}" scripts/summarize_robotwin_eval.py "${OUTPUT_ROOT}"; then status=1; fi
if [ "${status}" -ne 0 ]; then
  echo "Evaluation failed; inspect ${OUTPUT_ROOT}/logs. Rerun the same command to resume." >&2
fi
exit "${status}"
