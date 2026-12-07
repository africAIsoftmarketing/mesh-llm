#!/usr/bin/env bash
# Reproducible Linux build of MeshGPU (no Docker needed):
#   llama.cpp b12600 (29b52d398) CPU + RPC, GGML_BACKEND_DL=ON, the ggml-meshllm backend, the Go app
#   (Linux + Windows), and optionally the MinGW diagnostic DLL.
# Usage: scripts/build.sh [WORKDIR]     (CUDA: export LLAMA_EXTRA="-DGGML_CUDA=ON")
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${1:-$ROOT/.build}"
set -a; . "$ROOT/versions.env"; set +a   # LLAMA_TAG, LLAMA_COMMIT, ... (single source of truth)
mkdir -p "$WORK" "$ROOT/dist"
cd "$WORK"

if [[ ! -d llama.cpp ]]; then
  git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp llama.cpp
fi
test "$(git -C llama.cpp rev-parse --short=9 HEAD)" = "$LLAMA_COMMIT" || { echo "mauvais commit llama.cpp"; exit 1; }
for p in "$ROOT"/patches/*.patch; do
  git -C llama.cpp apply --check "$p" 2>/dev/null && git -C llama.cpp apply "$p" || echo "patch déjà appliqué : $(basename "$p")"
done

ARCH_FLAGS=()
[[ "$(uname -m)" == "aarch64" ]] && ARCH_FLAGS=(-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16)
cmake -S llama.cpp -B llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_BACKEND_DL=ON -DBUILD_SHARED_LIBS=ON -DGGML_RPC=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF "${ARCH_FLAGS[@]}" ${LLAMA_EXTRA:-}
cmake --build llama.cpp/build -j"$(nproc)" --target llama-server llama-completion ggml-rpc-server ggml-cpu ggml-rpc

cmake -S "$ROOT/backend/ggml-meshllm" -B build-meshllm -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR="$WORK/llama.cpp" -DGGML_BASE_LIB="$WORK/llama.cpp/build/bin/libggml-base.so"
cmake --build build-meshllm
cp build-meshllm/libggml-meshllm.so llama.cpp/build/bin/

(cd "$ROOT/app" && go test ./... && go build -trimpath -o "$ROOT/dist/meshgpu-linux-$(go env GOARCH)" . \
  && GOOS=windows GOARCH=amd64 go build -trimpath -ldflags "-s -w" -o "$ROOT/dist/MeshGPU.exe" .)

if command -v x86_64-w64-mingw32-gcc >/dev/null; then
  # diagnostic only: the supported Windows DLL is built with MSVC (see .github/workflows/build-backend.yml)
  (echo "LIBRARY ggml-base.dll"; echo EXPORTS
   nm -D --defined-only llama.cpp/build/bin/libggml-base.so | awk '$2=="T"{print "  "$3}') > ggml-base.def
  x86_64-w64-mingw32-dlltool -d ggml-base.def -l libggml-base.dll.a -D ggml-base.dll
  x86_64-w64-mingw32-gcc -O2 -shared -o "$ROOT/dist/ggml-meshllm-mingw-DIAGNOSTIC.dll" \
    "$ROOT/backend/ggml-meshllm/ggml-meshllm.c" -I llama.cpp/ggml/include -I llama.cpp/ggml/src \
    -DGGML_BACKEND_DL -DGGML_BACKEND_SHARED -DGGML_BACKEND_BUILD -DGGML_SHARED -L. -lggml-base.dll -static-libgcc
fi
echo "binaires : $WORK/llama.cpp/build/bin  —  livrables : $ROOT/dist"
