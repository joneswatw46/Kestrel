#!/usr/bin/env bash
# Compile-only SM120 check for the vendored Basalt mistral5 and museglimmer engines.
# Needs nvcc (CUDA 13.0.2 or newer) and does not need a GPU. CPU tp1 does not compile
# GPU-only sources such as third_party/basalt/src/models/mistral5/model.cpp and
# third_party/basalt/src/models/museglimmer/model.cpp.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${1:-$ROOT/build_sm120}"

if ! command -v nvcc >/dev/null 2>&1 && [[ ! -x /usr/local/cuda/bin/nvcc ]]; then
  echo "sm120_compile: nvcc is required (CUDA 13.0.2 or newer)" >&2
  exit 1
fi

# Basalt's host compiler check wants GCC 13+. Pin g++ so a clang default cannot
# take the configure, and so nvcc's host compiler matches the C++ objects.
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DKESTREL_BASALT=ON -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ -DCMAKE_CUDA_HOST_COMPILER=g++
cmake --build "$BUILD" -j"$(nproc)"
echo "sm120_compile: full SM120 CUDA build succeeded"
