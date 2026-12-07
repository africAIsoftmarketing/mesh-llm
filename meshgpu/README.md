# MeshGPU — un GPU virtuel adossé à mesh-llm

MeshGPU expose un nœud mesh-llm comme un périphérique ggml **MeshLLM0** pour llama.cpp b12600
(runtime LM Studio « CUDA 12 llama.cpp (Windows) v2.80.1 »), utilisable seul ou avec votre carte NVIDIA
(`-dev CUDA0,MeshLLM0`).

| Dossier | Contenu |
|---|---|
| `backend/ggml-meshllm/` | backend ggml externe en C (dépend uniquement de ggml-base) : périphérique MeshLLM0, modes local et distant |
| `app/` | application Go (`MeshGPU.exe`) : interface web locale en français, prérequis, Docker, maillage, LM Studio ; tunnel chiffré, shim Ollama, relais ; `deploy-node` (owner-control) et `node-plugin` (plugin mesh-llm côté nœud) |
| `docker/` | image CUDA (llama.cpp b12600 + MeshLLM0 + meshgpu + client mesh-llm v0.80.0) et script d'entrée (`serve`, `worker`, `list-devices`) |
| `patches/` | correctif ggml-rpc : cache des poids dès 256 Kio (poids non renvoyés) |
| `scripts/` | `build.sh` (construction reproductible Linux), `prove-linux.sh` (preuves phases A/B) |
| `tests/` | `kv_fidelity.py`, sorties brutes des preuves (`tests/proofs/`) |
| `docs/` | rapport de tests, étude de faisabilité phase B, guide d'installation |
| `versions.env` | versions épinglées (llama.cpp, mesh-llm, CUDA, Go) lues par tous les workflows |
| `../.github/workflows/` | `build-backend.yml`, `build-image.yml`, `build-windows-app.yml`, `release.yml` |

## Démarrage rapide
```bash
scripts/build.sh            # llama.cpp + backend + app (Linux), MeshGPU.exe (croisé) ; versions lues dans versions.env
scripts/prove-linux.sh      # listing, réponses identiques, bloc contigu, étage distant via tunnel
```
Windows : voir `docs/GUIDE-INSTALLATION.md`.

## Variables du backend
| Variable | Rôle |
|---|---|
| `GGML_BACKEND_PATH` | chemin de `libggml-meshllm.so` / `ggml-meshllm.dll` (chargé par `ggml_backend_load_all`) |
| `MESHLLM_DEVICE_NAME` | nom du périphérique (défaut `MeshLLM0`) |
| `MESHLLM_MODE` | `remote` par défaut ; `local` = **diagnostic** (calcul sur le PC, affiché en rouge) |
| `MESHLLM_TRANSPORT` | `rpc-tunnel` (défaut, voie 5.1 b) ; `skippy` échoue explicitement |
| `MESHLLM_VRAM_GB` | forçage de la VRAM annoncée ; absent = VRAM libre réelle du nœud |
| `MESHLLM_ENDPOINT` | `hôte:port` local du tunnel vers l'exécuteur du nœud ; injoignable = échec franc, aucun repli |
| `MESHLLM_CONNECT_TIMEOUT_S` | durée pendant laquelle le nœud est réessayé au démarrage (défaut 20 s) |
| `MESHLLM_ON_UNREACHABLE` | `report` : annoncer 0 Mio sans message FATAL (utilisé pour le listage) |
| `MESHLLM_LOG` | 0 = muet, 1 = journal, 2 = chaque calcul, 3 = détail des entrées |

## Documents
- `docs/PREMIER-LANCEMENT.md` : de la Release à LM Studio
- `docs/choix-techniques.md` : choix §5 avec sources citées
- `tests/run-pc.ps1`, `tests/run-node.sh` : tests d'acceptation e-GPU
- CI : `build-backend.yml`, `build-image.yml`, `build-windows-app.yml`, `release.yml` (versions : `versions.env`)

## État
Voir `docs/CORRECTIONS.md` (corrections du 2026-12-07 et leur niveau de vérification) et
`docs/RAPPORT-TESTS.md`. Éprouvé sous Linux sans GPU : MeshLLM0 distant via le tunnel, cache de poids, arrêt
franc sans nœud, amorce réelle du nœud. **Non prouvé** : Windows, CUDA, LM Studio, vrai démon mesh-llm
lançant le plugin — c'est l'objet de `tests/run-pc.ps1` et `tests/run-node.sh`.
