# MeshGPU — PRD
## Problème
Application Windows (Go, UI web locale FR) faisant apparaître un nœud mesh-llm comme un e-GPU « MeshLLM0 »
pour llama.cpp b12600 (29b52d398) / LM Studio : buffers, poids (cache par empreinte), KV et calcul sur le nœud ;
aucun repli local hors `MESHLLM_MODE=local` (diagnostic, rouge). Livraison en une fois ; l'utilisateur exécute les tests.
## Architecture (/app/meshgpu)
- backend/ggml-meshllm (C, API 3) : table `Transport` (rpc-tunnel = défaut voie 5.1 b ; skippy = échec explicite)
- patches/0001-ggml-rpc-meshgpu.patch : cache ≥256 KiB + journal nœud graph_compute
- app/ (Go) : UI, tunnel TLS 1.3 épinglé, Ollama shim, `deploy-node` (owner-control apply-config, plugin /bin/sh d'amorçage sha256)
- docker/ (CUDA image, entrypoint setup_mesh), docker-compose.yml, installer/meshgpu.iss
- /app/.github/workflows : build-backend, build-image, build-windows-app, release ; versions.env
- tests/run-pc.ps1 (BOM, T1–T10 → resultats-tests.zip), tests/run-node.sh (lecture seule)
- docs : choix-techniques.md (sources citées), PREMIER-LANCEMENT.md, GUIDE-INSTALLATION.md, RAPPORT-TESTS.md
## Fait (2026-12)
- Mode distant par défaut, échec franc, diag local rouge ; Transport ; deploy-node ; workflows ; scripts §8 ; docs ; UI bandeau limites + LM Studio 1 clic + plafond t/s.
## Backlog
- P0 : exécuter workflows GitHub, tests §8 de l'utilisateur, valider deploy-node réel (approbation plugin, protocole plugin)
- P1 : canal QUIC mesh-llm au lieu du tunnel IP ; fidélité KV (context shift) ; shim LM Studio
- P2 : contribution amont skippy « buffers ggml » / paquets privés
