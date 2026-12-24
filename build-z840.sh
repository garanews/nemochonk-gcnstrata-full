#!/bin/bash
# Z840: build strata-nemo (gfx906) nel container strata-build:10.1 (HIP 7.16), con shim 4->2 GPU
set -e
SRC=$(cd "$(dirname "$0")" && pwd); BD=build-z840
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$SRC:/src" -w /src strata-build:10.1 bash -c "
 set -e
 cmake -S . -B $BD -G Ninja -DCMAKE_BUILD_TYPE=Release \
   -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx906 \
   -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
   -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
   -DSTRATA_PORTABLE=ON -DGGML_AVX512=OFF -DGGML_AVX_VNNI=OFF
 cmake --build $BD -j 40 --target strata-nemo
 ls -la $BD/strata-nemo
"
