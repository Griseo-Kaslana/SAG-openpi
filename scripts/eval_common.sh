#!/usr/bin/env bash
# Shared options for the automatic WebSocket launchers.
NUM_GPUS="${NUM_GPUS:-1}"
CLIENTS_PER_GPU="${CLIENTS_PER_GPU:-2}"
BASE_PORT="${BASE_PORT:-8000}"
SERVER_PYTHON="${SERVER_PYTHON:-${REPO_ROOT}/.venv/bin/python}"
CLIENT_PYTHON="${CLIENT_PYTHON:-${REPO_ROOT}/.venvs/${BENCHMARK}-client/bin/python}"
for value in "${NUM_GPUS}" "${CLIENTS_PER_GPU}" "${BASE_PORT}"; do
  [[ "${value}" =~ ^[1-9][0-9]*$ ]] || { echo "GPU, client and port values must be positive integers." >&2; exit 2; }
done
if [ -n "${GPU_IDS:-}" ]; then
  IFS=',' read -r -a GPU_LIST <<< "${GPU_IDS}"
else
  mapfile -t GPU_LIST < <(seq 0 $((NUM_GPUS - 1)))
fi
NUM_GPUS="${#GPU_LIST[@]}"
declare -A SEEN_GPUS=()
for gpu in "${GPU_LIST[@]}"; do
  [[ "${gpu}" =~ ^[0-9]+$ ]] || { echo "GPU_IDS must contain GPU indices." >&2; exit 2; }
  [ -z "${SEEN_GPUS[$gpu]:-}" ] || { echo "GPU_IDS contains a duplicate GPU." >&2; exit 2; }
  SEEN_GPUS[$gpu]=1
  (( BASE_PORT + gpu <= 65535 )) || { echo "Server port exceeds 65535." >&2; exit 2; }
done
for interpreter in "${SERVER_PYTHON}" "${CLIENT_PYTHON}"; do
  [ -x "${interpreter}" ] || { echo "Python environment missing: ${interpreter}" >&2; exit 2; }
done
export SERVER_PYTHON CLIENT_PYTHON
