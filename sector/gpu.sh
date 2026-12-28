#!/usr/bin/env bash
# Environment only. No network, pretrained model or training dependency.
module load cuda-12.8
cuda_dir=/seu_share/apps/cuda-12.8
export CUDA_HOME="$cuda_dir" CUDA_PATH="$cuda_dir" PATH="$cuda_dir/bin:$PATH"
export LD_LIBRARY_PATH="$cuda_dir/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cudnn_dir=$("$root/envs/casl/bin/python" scripts/seu_casl_cudnn.py "$root")
export LD_LIBRARY_PATH="$cudnn_dir:$LD_LIBRARY_PATH"
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_cuda_data_dir=$cuda_dir"
libs=("$cudnn_dir"/libcudnn*.so.9)
for lib in "${libs[@]}"; do test -r "$lib"; done
preload=$(IFS=:; printf '%s' "${libs[*]}")
export LD_PRELOAD="$preload" JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false NVIDIA_TF32_OVERRIDE=0
nvidia-smi --query-gpu=name,driver_version --format=csv
