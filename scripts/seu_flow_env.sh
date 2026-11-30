#!/usr/bin/env bash
set -euo pipefail

root=$1
external="$root/external/flowmatching-echonetlvh"
source="$external/zea-v0.1.8"
preset="$external/preset-60c13f3/3ch-224x112"
env="$root/envs/flow-zea018-jax0102"
base_python=/seu_share/apps/anaconda3-2024.10-1/bin/python
mkdir -p -- "$root/envs"
exec 9>"$env.install.lock"
flock -x 9
printf '%s  %s\n' \
    fcd406607262be5791531c5bba7c7d5fb13360405d854e458466dbe8cfcde846 "$preset/config.json" \
    1bf5cbaf5d41da61c41e9ac547e7731da4a00d1318cd22deb39e85450e1b0d86 "$preset/model.weights.h5" |
    sha256sum -c -
test -r "$source/zea/models/flow_matching.py"
if [[ ! -x $env/bin/python ]]; then
    "$base_python" -m venv "$env"
fi
export PYTHONNOUSERSITE=1
unset PYTHONPATH
if [[ ! -s $env/flow-versions.txt ]]; then
    "$env/bin/python" -m pip install --disable-pip-version-check --timeout 25 --retries 1 \
        'jax[cuda12-local]==0.10.2' 'keras==3.15.1' psutil "$source"
fi
export JAX_PLATFORMS=cpu KERAS_BACKEND=jax MPLBACKEND=Agg
"$env/bin/python" -m pip check
"$env/bin/python" - "$preset" <<'PY'
import sys
from importlib.metadata import version
from zea.models.flow_matching import FlowMatchingModel

assert sys.version_info >= (3, 11)
assert version("zea") == "0.1.8"
assert version("jax") == "0.10.2"
assert version("keras") == "3.15.1"
model = FlowMatchingModel.from_preset(sys.argv[1])
assert tuple(model.input_shape) == (224, 112, 3)
assert tuple(model.input_range) == (-1, 1)
print("FLOW_WEIGHTS_LOAD_OK", model.input_shape, model.input_range)
PY
"$env/bin/python" -m pip freeze > "$env/flow-versions.tmp"
mv -- "$env/flow-versions.tmp" "$env/flow-versions.txt"
printf 'FLOW_ENV_OK %s\n' "$env"
