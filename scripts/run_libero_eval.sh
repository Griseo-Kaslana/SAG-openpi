#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

METHOD="${1:?usage: scripts/run_libero_eval.sh base|sag_residual|sag_coupling}"
case "${METHOD}" in
  base|sag_residual|sag_coupling) ;;
  *) echo "Unsupported method: ${METHOD}" >&2; exit 2 ;;
esac

NUM_TRIALS="${NUM_TRIALS_PER_TASK:-50}"
TASK_LIMIT="${TASK_LIMIT:-10}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-10}"

SUITES="${SUITES:-libero_spatial,libero_object,libero_goal,libero_10}"

RESIDUAL_THRESHOLD="${SAG_RESIDUAL_THRESHOLD:-0.40}"
SAG_RESIDUAL_WINDOW_SIZE="${SAG_RESIDUAL_WINDOW_SIZE:-4}"
SAG_COUPLING_WINDOW_SIZE="${SAG_COUPLING_WINDOW_SIZE:-4}"
SAG_COUPLING_LAMBDA="${SAG_COUPLING_LAMBDA:-0.1}"
SAG_COUPLING_LAMBDA_LAST_STEP="${SAG_COUPLING_LAMBDA_LAST_STEP:-None}"
BENCHMARK="libero"
source "${REPO_ROOT}/scripts/eval_common.sh"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${REPO_ROOT}/checkpoints/pi05_libero_pytorch}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/libero/${METHOD}}"
mkdir -p "${OUTPUT_ROOT}/logs" "${OUTPUT_ROOT}/results" "${OUTPUT_ROOT}/tasks"

SITE_DIR="${OUTPUT_ROOT}/site"
mkdir -p "${SITE_DIR}"
cat > "${SITE_DIR}/sitecustomize.py" <<'PY'
import inspect
import websockets.asyncio.server as async_server
import websockets.sync.client as sync_client

_original_serve = async_server.serve
_original_connect = sync_client.connect


def serve_without_keepalive(*args, **kwargs):
    kwargs.setdefault("ping_interval", None)
    kwargs.setdefault("ping_timeout", None)
    return _original_serve(*args, **kwargs)


def connect_without_keepalive(*args, **kwargs):
    # websockets 13.1 (Python 3.8) has no sync-client keepalive options.
    if "ping_interval" in inspect.signature(_original_connect).parameters:
        kwargs.setdefault("ping_interval", None)
        kwargs.setdefault("ping_timeout", None)
    return _original_connect(*args, **kwargs)


async_server.serve = serve_without_keepalive
sync_client.connect = connect_without_keepalive
PY

SERVER_PIDS=()
WORKER_PIDS=()
cleanup() {
  for pid in "${WORKER_PIDS[@]}"; do
    kill -TERM -- "-${pid}" 2>/dev/null || true
  done
  for pid in "${SERVER_PIDS[@]}"; do
    kill -TERM -- "-${pid}" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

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
    PYTHONPATH="${SITE_DIR}" \
    "${SERVER_PYTHON}" scripts/serve_policy.py \
      --port "${port}" \
      --action-infer-mode "${METHOD}" \
      --num-inference-steps "${NUM_INFERENCE_STEPS}" \
      --disable-pytorch-compile \
      --sag-coupling-lambda "${SAG_COUPLING_LAMBDA}" \
      --sag-coupling-window-size "${SAG_COUPLING_WINDOW_SIZE}" \
      --sag-residual-threshold "${RESIDUAL_THRESHOLD}" \
      --sag-residual-window-size "${SAG_RESIDUAL_WINDOW_SIZE}" \
      --sag-coupling-lambda-last-step "${SAG_COUPLING_LAMBDA_LAST_STEP}" \
      policy:checkpoint \
      --policy.config=pi05_libero \
      --policy.dir="${CHECKPOINT_DIR}" \
      > "${OUTPUT_ROOT}/logs/server_gpu${gpu}.log" 2>&1 &
  SERVER_PIDS+=("$!")
done

ready=0
for _ in $(seq 1 150); do
  ready=1
  for gpu in "${GPU_LIST[@]}"; do
    port=$((BASE_PORT + gpu))
    if ! curl -fsS "http://127.0.0.1:${port}/healthz" >/dev/null 2>&1; then
      ready=0
      break
    fi
  done
  if [ "${ready}" -eq 1 ]; then
    break
  fi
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

"${SERVER_PYTHON}" - "${TASK_LIMIT}" "${CLIENTS_PER_GPU}" "${OUTPUT_ROOT}" "${SUITES}" "${#GPU_LIST[@]}" <<'PY'
import pathlib
import sys

limit = int(sys.argv[1])
clients_per_gpu = int(sys.argv[2])
output_root = pathlib.Path(sys.argv[3])
workers = int(sys.argv[5]) * clients_per_gpu
suites = sys.argv[4].split(",")
tasks = [(suite, task_id) for suite in suites for task_id in range(limit)]
for path in (output_root / "tasks").glob("worker_*.tsv"):
    path.unlink()
for worker in range(workers):
    assigned = tasks[worker::workers]
    with (output_root / "tasks" / f"worker_{worker:02d}.tsv").open("w") as f:
        for suite, task_id in assigned:
            f.write(f"{suite}\t{task_id}\n")
PY

for tasks_file in "${OUTPUT_ROOT}"/tasks/worker_*.tsv; do
  if [ ! -s "${tasks_file}" ]; then
    continue
  fi
  worker_name="$(basename "${tasks_file}" .tsv)"
  worker_id="${worker_name#worker_}"
  gpu=${GPU_LIST[$((10#${worker_id} % ${#GPU_LIST[@]}))]}
  port=$((BASE_PORT + gpu))
  setsid bash -c '
    export CUDA_VISIBLE_DEVICES="$7"
    export PYTHONPATH="$6:${PYTHONPATH:-}"
    while IFS=$'"'"'\t'"'"' read -r suite task_id; do
      "$5" examples/libero/eval_worker.py \
        --host 127.0.0.1 \
        --port "$2" \
        --task-suite-name "${suite}" \
        --task-ids "${task_id}" \
        --num-trials-per-task "$4" \
        --output-file "$3/results/${suite}_task${task_id}.jsonl" \
        --seed 7 || exit $?
    done < "$1"
  ' _ "${tasks_file}" "${port}" "${OUTPUT_ROOT}" "${NUM_TRIALS}" "${CLIENT_PYTHON}" "${SITE_DIR}" "${gpu}" \
    > "${OUTPUT_ROOT}/logs/${worker_name}.log" 2>&1 &
  WORKER_PIDS+=("$!")
done

status=0
for pid in "${WORKER_PIDS[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

for pid in "${SERVER_PIDS[@]}"; do
  kill -TERM -- "-${pid}" 2>/dev/null || true
done
SERVER_PIDS=()

if [ "${status}" -eq 0 ]; then
  "${SERVER_PYTHON}" scripts/summarize_libero_eval.py "${OUTPUT_ROOT}"
else
  echo "Evaluation failed; inspect ${OUTPUT_ROOT}/logs. Rerun the same command to resume completed episodes." >&2
fi
exit "${status}"
