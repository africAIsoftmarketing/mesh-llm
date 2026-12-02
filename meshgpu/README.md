# MeshGPU — un GPU virtuel adossé à mesh-llm

MeshGPU expose un nœud mesh-llm comme un périphérique ggml **MeshLLM0** pour llama.cpp b12600
(runtime LM Studio « CUDA 12 llama.cpp (Windows) v2.80.1 »), utilisable seul ou avec votre carte NVIDIA
(`-dev CUDA0,MeshLLM0`).

| Dossier | Contenu |
|---|---|
| `backend/ggml-meshllm/` | backend ggml externe en C (dépend uniquement de ggml-base) : périphérique MeshLLM0, modes local et distant |
| `app/` | application Go (`MeshGPU.exe`) : interface web locale en français, prérequis, Docker, maillage, LM Studio ; tunnel chiffré, shim Ollama, relais |
| `docker/` | image CUDA (llama.cpp b12600 + MeshLLM0 + meshgpu + client mesh-llm v0.80.0) et script d'entrée (`serve`, `worker`, `list-devices`) |
| `patches/` | correctif ggml-rpc : cache des poids dès 256 Kio (poids non renvoyés) |
| `scripts/` | `build.sh` (construction reproductible Linux), `prove-linux.sh` (preuves phases A/B) |
| `tests/` | `kv_fidelity.py`, sorties brutes des preuves (`tests/proofs/`) |
| `docs/` | rapport de tests, étude de faisabilité phase B, guide d'installation |
| `dist/` | binaires construits ici : `MeshGPU.exe` (sans DLL embarquée), binaires Linux, DLL MinGW de diagnostic |
| `../.github/workflows/meshgpu-*.yml` | CI : image Docker → GHCR ; MSVC + tests Windows + `MeshGPU.exe` final |

## Démarrage rapide
```bash
scripts/build.sh            # llama.cpp b12600 + backend + app (Linux), MeshGPU.exe (croisé)
scripts/prove-linux.sh      # listing, réponses identiques, bloc contigu, étage distant via tunnel
```
Windows : voir `docs/GUIDE-INSTALLATION.md`.

## Variables du backend
| Variable | Rôle |
|---|---|
| `GGML_BACKEND_PATH` | chemin de `libggml-meshllm.so` / `ggml-meshllm.dll` (chargé par `ggml_backend_load_all`) |
| `MESHLLM_DEVICE_NAME` | nom du périphérique (défaut `MeshLLM0`) |
| `MESHLLM_VRAM_GB` | VRAM annoncée (défaut 8 en local ; en distant, mémoire du nœud si absent) |
| `MESHLLM_ENDPOINT` | `hôte:port` du worker d'étage (via le tunnel) : active le mode distant |
| `MESHLLM_LOG` | 0 = muet, 1 = journal, 2 = chaque calcul, 3 = détail des entrées |

## État
Voir `docs/RAPPORT-TESTS.md` : phase A et transport de la phase B prouvés sous Linux ; Windows, CUDA,
LM Studio et étage mesh-llm natif **non prouvés** dans cette session.
