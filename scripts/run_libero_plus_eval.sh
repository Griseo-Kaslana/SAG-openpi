#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

METHOD="${1:?usage: scripts/run_libero_plus_eval.sh base|sag_residual|sag_coupling}"
case "${METHOD}" in
  base|sag_residual|sag_coupling) ;;
  *) echo "Unsupported method: ${METHOD}" >&2; exit 2 ;;
esac


NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-10}"
TASK_LIMIT="${TASK_LIMIT:--1}"
TASK_FILE="${TASK_FILE:-${REPO_ROOT}/tasks.txt}"
LIBERO_PLUS_SOURCE_DIR="${LIBERO_PLUS_SOURCE_DIR:-${REPO_ROOT}/third_party/LIBERO-plus}"
LIBERO_PLUS_CLASSIFICATION_PATH="${LIBERO_PLUS_CLASSIFICATION_PATH:-${LIBERO_PLUS_SOURCE_DIR}/libero/libero/benchmark/task_classification.json}"
export LIBERO_PLUS_SOURCE_DIR LIBERO_PLUS_CLASSIFICATION_PATH
if [ ! -f "${TASK_FILE}" ]; then
  echo "LIBERO-Plus task manifest is required but missing: ${TASK_FILE}" >&2
  echo "Set TASK_FILE to an existing manifest before starting evaluation." >&2
  exit 1
fi
RESIDUAL_THRESHOLD="${SAG_RESIDUAL_THRESHOLD:-0.40}"
SAG_RESIDUAL_WINDOW_SIZE="${SAG_RESIDUAL_WINDOW_SIZE:-4}"
SAG_COUPLING_WINDOW_SIZE="${SAG_COUPLING_WINDOW_SIZE:-4}"
SAG_COUPLING_LAMBDA="${SAG_COUPLING_LAMBDA:-0.1}"
SAG_COUPLING_LAMBDA_LAST_STEP="${SAG_COUPLING_LAMBDA_LAST_STEP:-None}"
BENCHMARK="libero-plus"
source "${REPO_ROOT}/scripts/eval_common.sh"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${REPO_ROOT}/checkpoints/pi05_libero_pytorch}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/libero-plus-15pct/${METHOD}}"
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
    echo "Port ${port} must be free before starting evaluation." >&2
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
    curl -fsS "http://127.0.0.1:${port}/healthz" >/dev/null 2>&1 || ready=0
  done
  [ "${ready}" -eq 1 ] && break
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

"${SERVER_PYTHON}" - "${TASK_LIMIT}" "${CLIENTS_PER_GPU}" "${OUTPUT_ROOT}" "${TASK_FILE}" "${NUM_GPUS}" <<'PY'
import hashlib
import json
import pathlib
import sys

task_limit = int(sys.argv[1])
clients_per_gpu = int(sys.argv[2])
output_root = pathlib.Path(sys.argv[3])
task_file = pathlib.Path(sys.argv[4])
valid_suites = {"libero_spatial", "libero_object", "libero_goal", "libero_10"}
tasks = []
if not task_file.is_file():
    raise FileNotFoundError(f"LIBERO-Plus task manifest is missing: {task_file}")
with task_file.open() as f:
    for line_number, line in enumerate(f, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        suite, task_id = stripped.split(",", 1)
        if suite not in valid_suites:
            raise ValueError(f"Unknown suite {suite} at {task_file}:{line_number}")
        tasks.append((suite, int(task_id)))
if task_limit >= 0:
    tasks = tasks[:task_limit]

workers = int(sys.argv[5]) * clients_per_gpu
for path in (output_root / "tasks").glob("worker_*.tsv"):
    path.unlink()
manifest = output_root / "tasks" / "task_manifest.tsv"
with manifest.open("w") as f:
    for suite, task_id in tasks:
        f.write(f"{suite},{task_id}\n")
for worker in range(workers):
    assigned = tasks[worker::workers]
    with (output_root / "tasks" / f"worker_{worker:02d}.tsv").open("w") as f:
        for suite, task_id in assigned:
            f.write(f"{suite},{task_id}\n")
protocol = {
    "source_task_file": str(task_file),
    "source_sha256": hashlib.sha256(task_file.read_bytes()).hexdigest() if task_file.is_file() else None,
    "tasks": len(tasks),
    "workers": workers,
    "clients_per_gpu": clients_per_gpu,
}
(output_root / "tasks" / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
print(f"tasks={len(tasks)} workers={workers}")
PY

for tasks_file in "${OUTPUT_ROOT}"/tasks/worker_*.tsv; do
  if [ ! -s "${tasks_file}" ]; then
    continue
  fi
  worker_name="$(basename "${tasks_file}" .tsv)"
  worker_id="${worker_name#worker_}"
  gpu=${GPU_LIST[$((10#${worker_id} % NUM_GPUS))]}
  port=$((BASE_PORT + gpu))
  setsid bash -c '
    export CUDA_VISIBLE_DEVICES="$2"
    export PYTHONPATH="$7:${PYTHONPATH:-}"
    exec "$6" examples/libero_plus/eval_worker.py \
      --host 127.0.0.1 \
      --port "$3" \
      --tasks-file "$1" \
      --output-dir "$4/results" \
      --seed 42
  ' _ "${tasks_file}" "${gpu}" "${port}" "${OUTPUT_ROOT}" "${worker_name}" "${CLIENT_PYTHON}" "${SITE_DIR}" \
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
  "${SERVER_PYTHON}" scripts/summarize_libero_plus_eval.py "${OUTPUT_ROOT}"
else
  echo "LIBERO-plus evaluation failed; inspect ${OUTPUT_ROOT}/logs. Rerun the same command to resume completed tasks." >&2
fi
exit "${status}"
