#!/usr/bin/env bash
# MeshGPU - collecte côté nœud, LECTURE SEULE (§8, tests 1, 2, 3, 5, 6).
# Lancer sur le nœud AVANT run-pc.ps1, laisser tourner, Ctrl+C à la fin : produit resultats-noeud.zip
#   bash run-node.sh [intervalle_s=2]
set -u
INT="${1:-2}"
OUT="resultats-noeud-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$OUT"
D="$(ls -d "$HOME"/.meshgpu/node-* 2>/dev/null | tail -1)"
log() { echo "$*" | tee -a "$OUT/resultats-noeud.txt"; }
finish() {
  log "== fin $(date -Is)"
  [ -n "$D" ] && for f in executor.log plugin.log; do cp "$D/$f" "$OUT/" 2>/dev/null; done
  [ -n "$D" ] && du -sh "$D/cache" >> "$OUT/resultats-noeud.txt" 2>&1
  (command -v zip >/dev/null && zip -qr resultats-noeud.zip "$OUT") || tar czf resultats-noeud.tgz "$OUT"
  log "archive : $(ls resultats-noeud.* | head -1)"; exit 0
}
trap finish INT TERM
log "== MeshGPU run-node.sh $(date -Is) sur $(hostname)"
log "$(uname -a)"; nvidia-smi -L 2>&1 | tee -a "$OUT/resultats-noeud.txt"
log "== mesh-llm"; (mesh-llm --version; curl -s --max-time 3 http://127.0.0.1:3131/api/status) >> "$OUT/mesh-status.json" 2>&1
curl -s --max-time 3 http://127.0.0.1:3131/api/plugins >> "$OUT/mesh-plugins.json" 2>&1
log "== exécuteur MeshGPU : ${D:-ABSENT (plugin non déployé ?)}"
# only program names and flags are listed: the plugin carries no secret on its command line
ps -eo pid,etimes,args | grep -E "ggml-rpc-server|meshgpu (node-plugin|tunnel)" | grep -v grep | cut -c1-200 | tee -a "$OUT/resultats-noeud.txt"
[ -n "$D" ] && grep -E "empreinte=|connecté à mesh-llm|initialize|santé|graph_compute" "$D/plugin.log" "$D/executor.log" 2>/dev/null | tail -20 | tee -a "$OUT/resultats-noeud.txt"
log "== VRAM libre (T1 : à comparer à la VRAM annoncée de MeshLLM0)"
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv | tee -a "$OUT/resultats-noeud.txt"
log "== échantillonnage GPU toutes les ${INT}s -> gpu.csv (T2 VRAM, T3 activité)"
echo "time,util_gpu,mem_used_mib,mem_free_mib" > "$OUT/gpu.csv"
while :; do
  echo "$(date +%T),$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')" >> "$OUT/gpu.csv"
  sleep "$INT"
done
