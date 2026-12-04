#!/usr/bin/env bash
set -euo pipefail
out="$1/external/echolvfm-linear"
py="$1/envs/fast-belief/bin/python"
mkdir -p -- "$out/dependencies"
exec 9>"$out/.assets.lock"
flock -x 9
test -x "$py"
"$py" -u scripts/seu_echolvfm_assets.py "$out"
if [[ ! -s $out/ready ]]; then
    "$py" -m pip install --timeout 20 --retries 1 --no-deps --target "$out/dependencies" \
        diffusers==0.35.2 huggingface-hub==0.34.4 safetensors==0.6.2 regex importlib-metadata zipp
fi
export PYTHONPATH="$out/dependencies:$PWD/src"
"$py" - "$out" <<'PY'
import importlib.util
from pathlib import Path
import sys
from diffusers import AutoencoderKL
from safetensors import safe_open
root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("echolvfm_pinned_model", root / "model.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert mod.UNet3D and AutoencoderKL
for path in ("linear.safetensors", "vae/diffusion_pytorch_model.safetensors"):
    with safe_open(root / path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        print(path, "tensors", len(keys), "prefixes", sorted({key.split(".")[0] for key in keys}))
PY
printf 'ECHOLVFM_ASSETS_READY\n' > "$out/ready.tmp"
mv -- "$out/ready.tmp" "$out/ready"
echo ECHOLVFM_ASSETS_READY
