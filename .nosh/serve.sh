#!/bin/sh
set -eu
if [ "${NOSH_NVIDIA:-0}" = 1 ]; then
  if ! ./llama-server --list-devices | grep -Eq '^[[:space:]]*CUDA[0-9]+:'; then
    echo 'CUDA unavailable. Check nvidia-smi, NVIDIA Container Toolkit and Compute in Host access, or disable NVIDIA GPU for CPU inference.' >&2
    exit 1
  fi
  set -- --gpu-layers auto "$@"
else
  set -- --device none --gpu-layers 0 "$@"
fi
exec ./llama-server --offline --model /models/model.gguf --host 0.0.0.0 --port 8080 "$@"
