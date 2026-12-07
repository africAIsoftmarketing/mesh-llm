#!/usr/bin/env bash
# MeshGPU container entrypoint.
#   serve         llama-server (+ MeshLLM0) on :8080, Ollama-compatible API on :11434, mesh-llm client console on :3131
#   list-devices  print the devices seen by the engine (CUDA0, MeshLLM0, ...)
#   worker        node-side stage worker (ggml-rpc-server bound to loopback) behind the encrypted tunnel on :7443
set -euo pipefail
cd /opt/llama
PIDS=()

stop_all() {
  # stop children by PID, newest first (llama-server before the tunnel it depends on);
  # never pkill -f: it would also hit unrelated processes
  for ((i=${#PIDS[@]}-1; i>=0; i--)); do
    kill -TERM "${PIDS[i]}" 2>/dev/null || true
    for _ in $(seq 1 50); do kill -0 "${PIDS[i]}" 2>/dev/null || break; sleep 0.2; done
  done
  wait || true
}
trap stop_all TERM INT

bg() { "$@" & PIDS+=("$!"); }

setup_mesh() {
  if [[ "${MESHGPU_MODE:-remote}" == "local" ]]; then
    export MESHLLM_MODE=local
    echo -e "\e[31m[meshgpu] MODE DIAGNOSTIC LOCAL : les couches MeshLLM0 sont calculées sur le PC (ce n'est PAS l'e-GPU)\e[0m"
  else
    : "${NODE_ADDR:?NODE_ADDR requis en mode nœud}"
    bg meshgpu tunnel connect --listen "127.0.0.1:${STAGE_LOCAL_PORT:-50052}" --remote "$NODE_ADDR"
    export MESHLLM_ENDPOINT="127.0.0.1:${STAGE_LOCAL_PORT:-50052}"
    sleep 1
  fi
}

case "${1:-serve}" in
  list-devices)
    setup_mesh
    rc=0; ./llama-server --list-devices || rc=$?; stop_all; exit $rc
    ;;
  worker)
    : "${MESHGPU_TUNNEL_TOKEN:?MESHGPU_TUNNEL_TOKEN requis}"
    unset GGML_BACKEND_PATH
    bg ./ggml-rpc-server -H 127.0.0.1 -p 50052 -c ${WORKER_ARGS:-}
    bg meshgpu tunnel serve --listen "${TUNNEL_LISTEN:-:7443}" --forward 127.0.0.1:50052 --cert-dir "${HOME}/.meshgpu-tunnel"
    wait -n; stop_all
    ;;
  serve)
    : "${MODEL:?MODEL (chemin du GGUF dans /models) requis}"
    setup_mesh
    if [[ "${MESHLLM_VRAM_GB:-0}" == "0" ]]; then unset MESHLLM_VRAM_GB; fi
    if [[ -n "${MESH_JOIN:-}" ]]; then
      printf '%s' "$MESH_JOIN" > "${HOME}/mesh.invite"; chmod 600 "${HOME}/mesh.invite"
      mesh-llm analytics disable >/dev/null 2>&1 || true
      bg mesh-llm client --join-file "${HOME}/mesh.invite" --port "${MESH_API_PORT:-9337}" --console "${MESH_CONSOLE_INTERNAL:-3132}"
      # mesh-llm binds its console to loopback: relay it on the container interface (published on the PC's 127.0.0.1 only)
      bg meshgpu forward "0.0.0.0:${CONSOLE_PORT:-3131}" "127.0.0.1:${MESH_CONSOLE_INTERNAL:-3132}"
    fi
    ARGS=(-m "$MODEL" --host 0.0.0.0 --port "${API_PORT:-8080}" --metrics -c "${CTX:-4096}" -ngl "${NGL:-99}")
    [[ -n "${DEVICES:-}" ]] && ARGS+=(-dev "$DEVICES")
    [[ -n "${TENSOR_SPLIT:-}" ]] && ARGS+=(-ts "$TENSOR_SPLIT")
    # shellcheck disable=SC2206
    [[ -n "${EXTRA_ARGS:-}" ]] && ARGS+=(${EXTRA_ARGS})
    echo "[meshgpu] llama-server ${ARGS[*]}"
    bg meshgpu ollama --listen ":${OLLAMA_PORT:-11434}" --upstream "http://127.0.0.1:${API_PORT:-8080}"
    bg ./llama-server "${ARGS[@]}"
    wait -n; stop_all
    ;;
  *)
    exec "$@"
    ;;
esac
