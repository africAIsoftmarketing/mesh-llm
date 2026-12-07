#!/usr/bin/env bash
# Phase A / B proofs on Linux (run after scripts/build.sh). Prints IDENTIQUE/ECART for each case.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${BIN:-$ROOT/.build/llama.cpp/build/bin}"
MODEL="${MODEL:-$ROOT/.build/smollm2-135m-q8.gguf}"
OUT="${OUT:-$ROOT/.build/proofs}"
mkdir -p "$OUT"
[[ -f "$MODEL" ]] || curl -fsSL -o "$MODEL" https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf
cd "$BIN"
APP="$ROOT/dist/meshgpu-linux-$(uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/')"
GEN=(-m "$MODEL" -p "The capital of France is" -n 48 --temp 0 --seed 1 -no-cnv --no-warmup -t "$(nproc)")
PIDS=()
cleanup() { for p in "${PIDS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT
same() { cmp -s "$1" "$2" && echo "IDENTIQUE" || echo "ECART"; }

export GGML_BACKEND_PATH="$BIN/libggml-meshllm.so" MESHLLM_LOG=1
echo "== A1 listing";  MESHLLM_MODE=local MESHLLM_VRAM_GB=4 ./llama-server --list-devices 2>&1 | grep -A2 Available | tee "$OUT/A1.txt"
env -u GGML_BACKEND_PATH ./llama-completion "${GEN[@]}" -ngl 0 -dev none > "$OUT/cpu.out" 2>/dev/null
echo "== A2 réponses identiques (-ngl 4 -dev MeshLLM0, local)"
MESHLLM_MODE=local MESHLLM_VRAM_GB=4 ./llama-completion "${GEN[@]}" -ngl 4 -dev MeshLLM0 > "$OUT/a2.out" 2> "$OUT/a2.err"; same "$OUT/cpu.out" "$OUT/a2.out"
echo "== A3 bloc contigu"; grep -m1 "graph_compute #1" "$OUT/a2.err"

echo "== B étage distant via tunnel chiffré"
rm -rf "$OUT/rpc-cache"; env -u GGML_BACKEND_PATH LLAMA_CACHE="$OUT/rpc-cache" ./ggml-rpc-server -H 127.0.0.1 -p 50152 -c > "$OUT/worker.log" 2>&1 & PIDS+=($!)
head -c 24 /dev/urandom | base64 > "$OUT/token"
"$APP" tunnel serve --listen 127.0.0.1:57443 --forward 127.0.0.1:50152 --token-file "$OUT/token" --cert-dir "$OUT/cert" > "$OUT/tunnel-node.log" 2>&1 & PIDS+=($!)
sleep 2
FP=$(grep -o "empreinte=[0-9a-f]*" "$OUT/tunnel-node.log" | cut -d= -f2)
"$APP" tunnel connect --listen 127.0.0.1:50153 --remote 127.0.0.1:57443 --token-file "$OUT/token" --pin "$FP" > "$OUT/tunnel-pc.log" 2>&1 & PIDS+=($!)
sleep 1
for run in froid chaud; do
  MESHLLM_ENDPOINT=127.0.0.1:50153 ./llama-completion "${GEN[@]}" -ngl 4 -dev MeshLLM0 > "$OUT/b-$run.out" 2> "$OUT/b-$run.err"
  sleep 0.5; echo "run $run : $(same "$OUT/cpu.out" "$OUT/b-$run.out") — $(grep 'session fermée' "$OUT/tunnel-pc.log" | tail -1 | cut -d']' -f2)"
done
