#!/usr/bin/env bash
# MeshGPU container entrypoint.
#   serve         llama-server (+ MeshLLM0) on :8080, Ollama-compatible API on :11434, mesh-llm client console on :3131
#   list-devices  print the devices seen by the engine (CUDA0, MeshLLM0, ...)
#   worker        node-side executor (ggml-rpc-server on loopback) behind the encrypted tunnel on :7443,
#                 for a manual test; on a mesh-llm node the executor is deployed by "MeshGPU.exe deploy-node"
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
  wait 2>/dev/null || true
}
trap 'stop_all; exit 143' TERM INT

bg() { "$@" & PIDS+=("$!"); }

uses_meshllm() { [[ ",${DEVICES:-MeshLLM0}," == *",MeshLLM0,"* || "${1:-}" == "list" ]]; }

setup_mesh() {
  if [[ "${MESHLLM_VRAM_GB:-0}" == "0" ]]; then unset MESHLLM_VRAM_GB; fi
  if ! uses_meshllm "${1:-}"; then
    # MeshLLM0 not requested (e.g. DEVICES=CUDA0): do not load the backend at all
    unset GGML_BACKEND_PATH
    echo "[meshgpu] MeshLLM0 non demandé (DEVICES=${DEVICES:-}) : backend non chargé"
    return
  fi
  if [[ "${MESHGPU_MODE:-remote}" == "local" ]]; then
    export MESHLLM_MODE=local
    echo -e "\e[31m[meshgpu] MODE DIAGNOSTIC LOCAL : les couches MeshLLM0 sont calculées sur le PC (ce n'est PAS l'e-GPU)\e[0m"
    return
  fi
  : "${NODE_ADDR:?NODE_ADDR requis en mode nœud (hôte:port du tunnel du nœud)}"
  : "${MESHGPU_TUNNEL_PIN:?MESHGPU_TUNNEL_PIN requis (empreinte du certificat du nœud)}"
  : "${MESHGPU_TUNNEL_TOKEN:?MESHGPU_TUNNEL_TOKEN requis (secret partagé)}"
  bg meshgpu tunnel connect --listen "127.0.0.1:${STAGE_LOCAL_PORT:-50052}" --remote "$NODE_ADDR"
  echo "${PIDS[-1]}" > /tmp/meshgpu-tunnel.pid   # read by tests/run-pc.ps1 (T6) to cut the node link by PID
  export MESHLLM_MODE=remote MESHLLM_ENDPOINT="127.0.0.1:${STAGE_LOCAL_PORT:-50052}"
  # the backend itself retries for MESHLLM_CONNECT_TIMEOUT_S seconds while the tunnel comes up
}

case "${1:-serve}" in
  list-devices)
    setup_mesh list
    rc=0; ./llama-server --list-devices || rc=$?; stop_all; exit $rc
    ;;
  worker)
    : "${MESHGPU_TUNNEL_TOKEN:?MESHGPU_TUNNEL_TOKEN requis}"
    unset GGML_BACKEND_PATH MESHLLM_MODE MESHLLM_ENDPOINT
    D="${HOME}/.meshgpu-worker"; mkdir -p "$D/node" && chmod 700 "$D"
    ln -sf /opt/llama/* "$D/node/" 2>/dev/null || true
    printf '%s' "$MESHGPU_TUNNEL_TOKEN" > "$D/token"; chmod 600 "$D/token"
    bg meshgpu node-plugin --dir "$D/node" --listen "${TUNNEL_LISTEN:-0.0.0.0:7443}"
    rc=0; wait -n || rc=$?; stop_all; exit $rc
    ;;
  serve)
    : "${MODEL:?MODEL (chemin du GGUF dans /models) requis}"
    setup_mesh
    if [[ -n "${MESH_JOIN:-}" ]]; then
      printf '%s' "$MESH_JOIN" > "${HOME}/mesh.invite"; chmod 600 "${HOME}/mesh.invite"
      # mesh-llm ships its own ggml libraries: never hand it ours (LD_LIBRARY_PATH) nor MeshLLM0
      env -u LD_LIBRARY_PATH -u GGML_BACKEND_PATH mesh-llm analytics disable >/dev/null 2>&1 || true
      bg env -u LD_LIBRARY_PATH -u GGML_BACKEND_PATH -u MESHLLM_ENDPOINT -u MESHLLM_MODE \
        mesh-llm client --join-file "${HOME}/mesh.invite" --port "${MESH_API_PORT:-9337}" --console "${MESH_CONSOLE_INTERNAL:-3132}"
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
    # the first child to stop ends the container with its exit code (llama-server failing = non-zero)
    rc=0; wait -n || rc=$?
    if [[ $rc -ne 0 ]]; then echo "[meshgpu] arrêt : un processus s'est terminé avec le code $rc"; fi
    stop_all; exit $rc
    ;;
  *)
    exec "$@"
    ;;
esac
