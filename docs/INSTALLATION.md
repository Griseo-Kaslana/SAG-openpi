# Installation details

## Model environment

Use the model setup in the [README](../README.md#1-installation). It keeps openpi's Python 3.11, PyTorch 2.7.1, JAX, and Transformers versions. The `copy` link mode keeps the required Transformers replacements inside this environment.

## Simulator clients

### LIBERO

The following uses the separate Python 3.8 client environment from [openpi's LIBERO setup](../examples/libero/README.md#setup):

```bash
uv venv --python 3.8 .venvs/libero-client
uv pip sync --python .venvs/libero-client/bin/python \
  examples/libero/requirements.txt third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 \
  --index-strategy unsafe-best-match
uv pip install --python .venvs/libero-client/bin/python \
  -e packages/openpi-client -e third_party/libero
```

Evaluation and input capture initialize benchmark paths automatically. Existing configurations are preserved. Set `LIBERO_CONFIG_PATH` to use a custom configuration directory.

### LIBERO-Plus

Use a separate environment because LIBERO and LIBERO-Plus both provide the `libero` package:

```bash
git clone https://github.com/sylvestf/LIBERO-plus.git third_party/LIBERO-plus
git -C third_party/LIBERO-plus checkout 4976dc3

uv venv --python 3.8 .venvs/libero-plus-client
uv pip sync --python .venvs/libero-plus-client/bin/python \
  examples/libero/requirements.txt third_party/libero/requirements.txt \
  --extra-index-url https://download.pytorch.org/whl/cu113 \
  --index-strategy unsafe-best-match
uv pip install --python .venvs/libero-plus-client/bin/python \
  -e packages/openpi-client scikit-image wand
uv pip install --python .venvs/libero-plus-client/bin/python \
  --no-deps -e third_party/LIBERO-plus
```

Download and extract the additional assets following the [LIBERO-Plus instructions](https://github.com/sylvestf/LIBERO-plus). On Ubuntu, install ImageMagick with `sudo apt install imagemagick libmagickwand-dev`.

Use a separate configuration directory when initializing or running LIBERO-Plus:

```bash
export LIBERO_CONFIG_PATH="$PWD/.runtime/libero-plus"
mkdir -p "$LIBERO_CONFIG_PATH"
export LIBERO_PLUS_SOURCE_DIR="$PWD/third_party/LIBERO-plus"
```

If LIBERO-Plus is installed elsewhere, set `LIBERO_PLUS_SOURCE_DIR` to that directory. Result summaries use its `task_classification.json` to group tasks.

### RoboTwin 2.0

Create a Python 3.10 simulator environment and install [RoboTwin's dependencies and assets](https://github.com/RoboTwin-Platform/RoboTwin/tree/bf44be51cf5717a5595ce59447f2cf5263d2aa95#installation) there:

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git third_party/RoboTwin
git -C third_party/RoboTwin checkout bf44be51cf5717a5595ce59447f2cf5263d2aa95
uv venv --python 3.10 .venvs/robotwin-client
source .venvs/robotwin-client/bin/activate
export ROBOTWIN_ROOT="$PWD/third_party/RoboTwin"
```

Use `uv pip install` for the upstream Python installation steps. Complete its SAPIEN, motion-planning, robot-asset, and task-asset setup before evaluation. Install the lightweight policy client in the same environment:

```bash
uv pip install -e packages/openpi-client
```

The simulator's PyTorch version is independent of the model server's version. Do not install the model dependencies in the client environment.

## Direct evaluation

Direct evaluation requires the model and the selected simulator in one Python 3.11 environment. For LIBERO, add the simulator runtime packages to the model environment:

```bash
uv pip install --python .venv/bin/python \
  'numpy==1.26.4' 'mujoco==3.2.3' 'robosuite==1.4.1' \
  'bddl==1.0.1' 'gym==0.25.2' 'numba==0.60.0' \
  easydict cloudpickle 'imageio[ffmpeg]' matplotlib
uv pip install --python .venv/bin/python --no-deps -e third_party/libero
```

The simulator and MuJoCo versions match the upstream client. NumPy and Numba use Python 3.11-compatible versions. Use `.venv/bin/python` directly after adding simulator packages so `uv sync` does not remove them.

For LIBERO-Plus, use a separate model environment, install its source instead of LIBERO, and include `scikit-image` and `wand`. For RoboTwin, its simulator extensions must be built against the model environment's Python and PyTorch versions. The separate server–client setup avoids this combined dependency requirement.

## Custom paths

The launchers accept `SERVER_PYTHON` and `CLIENT_PYTHON`. For example:

```bash
SERVER_PYTHON="$PWD/.venv/bin/python" \
CLIENT_PYTHON="$PWD/.venvs/libero-client/bin/python" \
  bash scripts/run_libero_eval.sh sag_residual
```
