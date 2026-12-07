# Choix techniques MeshGPU (§5)

Sources lues :
- **llama.cpp b12600, commit `29b52d398`** (`/root/work/repro/llama.cpp` en CI : clone du tag) ;
- **mesh-llm** : archive `mesh-llm-main.zip` fournie (workspace `Cargo.toml` : `version = "0.72.1"`)
  et v0.80.0 (`3cde80dd6db2`) étudiée précédemment (`docs/FAISABILITE-PHASE-B.md`). Les numéros de
  ligne ci-dessous renvoient à l'archive `mesh-llm-main.zip`.

Toutes les versions sont dans `versions.env`.

## 5.1 Exécution côté nœud : voie (b) retenue

### (a) Étage Skippy ouvert par un client externe : écartée
| Constat | Fichier:ligne |
|---|---|
| L'ALPN d'étage est `skippy-stage/2` | `crates/skippy-protocol/src/lib.rs:11` |
| Une connexion entrante d'étage est acceptée puis chaque flux est filtré : un pair non admis est mis en quarantaine | `crates/mesh-llm-host-runtime/src/mesh/mod.rs:6423-6433`, `:6707-6724` (`stage_stream_admitted`) |
| Un transfert d'artefact d'étage est refusé si `package_ref` ne commence pas par `hf://` | `crates/skippy-protocol/src/lib.rs:113-124` |
| Le transfert d'artefacts entre pairs n'accepte que `hf://namespace/repo@revision` immuable | `crates/mesh-llm-host-runtime/src/models/artifact_transfer.rs:368-372` |
| Les références de modèle `hf://` sont résolues à part | `crates/mesh-llm-host-runtime/src/models/resolve/mod.rs:229` |

Conclusion : un client admis peut ouvrir le flux, mais les **poids doivent venir d'un paquet `hf://`**.
Un GGUF privé ne peut donc pas y être poussé tenseur par tenseur (§5.2), et le protocole Skippy
travaille en **tranches de couches** (activations + KV gardés par l'étage), pas en **buffers ggml**
(`alloc_buffer` / `set_tensor` / `graph_compute`) comme l'exige le §3. Le backend contient une entrée
`skippy` dans sa table `Transport` qui **échoue explicitement** (`MESHLLM_TRANSPORT=skippy`).

### (b) Exécuteur ggml poussé par `owner-control` / `apply-config` : retenue
| Constat | Fichier:ligne |
|---|---|
| Requête `apply-config` = `{endpoint, expected_revision, config}` envoyée à `/api/runtime/control/apply-config` | `crates/mesh-llm/src/commands/runtime.rs:189-200`, `:443-453` |
| Lecture préalable : `/api/runtime/control/get-config` | `crates/mesh-llm/src/commands/runtime.rs:161-168` |
| Une entrée de plugin = `name`, `enabled`, `command`, `args`, `url`, `settings`, `startup` | `crates/mesh-llm-config/src/model.rs:1237-1251` |
| Le nœud lance les plugins externes avec `command` + `args` (+ env) | `crates/mesh-llm-host-runtime/src/plugin/config.rs:268-277` |

Implémentation (`app/deploy.go`, commande `MeshGPU.exe deploy-node`) :
1. lit la configuration du nœud propriétaire (`get-config`) puis ajoute/remplace le plugin
   `meshgpu-executor` et applique avec la révision attendue (`apply-config`) ;
2. le plugin est un `/bin/sh -c` d'amorçage : il télécharge **une fois** le paquet
   `meshgpu-node-executor-linux-cuda12.tar.gz` (produit par `build-backend.yml`, **binaires seulement,
   aucun poids**), vérifie son **SHA-256**, puis lance `ggml-rpc-server` (même commit, CUDA)
   **lié à 127.0.0.1 uniquement** et le tunnel `meshgpu tunnel serve` (TLS 1.3, certificat épinglé,
   jeton) qui est le seul point d'entrée.
3. Côté PC, `ggml-meshllm` ouvre le transport `rpc-tunnel` vers le port local du tunnel.

Limites écrites noir sur blanc :
- mesh-llm peut exiger une **approbation** sur le nœud quand la commande d'un plugin change ;
- mesh-llm attend d'un plugin le protocole de plugin ; un processus qui ne le parle pas peut être marqué
  en erreur ou relancé (à observer avec `tests/run-node.sh`, fichier `mesh-plugins.json`) ;
- le chiffrement est celui du **tunnel MeshGPU** (TLS 1.3 + épinglage + jeton), transporté en IP
  (réseau privé/VPN/maillage). Il n'emprunte pas encore les canaux QUIC du maillage mesh-llm ;
- la découverte et le classement des nœuds (VRAM, RTT) lisent `http://127.0.0.1:3131/api/status`.

### (c) Ce qu'il faudrait contribuer en amont pour une voie native
Un type de requête d'étage « buffer ggml » (allocation, `set_tensor` par empreinte, `graph_compute`)
dans `skippy-protocol`, ou la levée de la contrainte `hf://` (`lib.rs:121`) pour des paquets privés
transmis entre pairs propriétaires, plus un canal de plugin QUIC exposé à un client externe.

## 5.2 Poids privés
Le GGUF reste sur le PC. llama.cpp alloue les couches MeshLLM0 dans un buffer distant
(`remote buffer … MiB allocated on stage worker`) et envoie chaque tenseur par `set_tensor`, à travers le
tunnel chiffré. Le cache par empreinte de ggml-rpc (`set_tensor_hash`) évite le renvoi ; le seuil a été
abaissé à 256 KiB pour couvrir tous les tenseurs de poids
(`ggml/src/ggml-rpc/ggml-rpc.cpp:118`, patch `patches/0001-ggml-rpc-meshgpu.patch`). Cache stocké
dans `$HOME/.meshgpu/node-<sha>/cache` sur le nœud. Aucun service public.

## 5.3 Injection native dans LM Studio
- `ggml-meshllm.dll` est compilée avec **MSVC `/MT`** sur `windows-latest`, `dumpbin /exports` et
  `/dependents` sont vérifiés (`ggml-base.dll` + DLL système).
- `GGML_BACKEND_PATH` n'est lu que par `ggml_backend_load_all()` (`ggml/src/ggml-backend-reg.cpp:594-595`).
- Inspection du runtime 2.80.1 : `ggml-base.dll` n'exporte pas `ggml_backend_load` ; le registre est
  renommé `ggml_llamacpp.dll` (CPU/CUDA liés dedans) ; `llama-common.dll` importe
  `ggml_backend_load_all` depuis `ggml_llamacpp.dll`, `llama-server.exe` ne l'importe pas directement ;
  la chaîne `GGML_BACKEND_PATH` n'a pas été trouvée.
- **Pourquoi la DLL MinGW a échoué — hypothèses vérifiables :**
  - H1 : le runtime LM Studio n'emprunte pas `GGML_BACKEND_PATH`. *Test qui tranche* : test T10 de
    `run-pc.ps1` avec la DLL **MSVC** ; si `MeshLLM0` n'apparaît pas non plus, H1 est confirmée.
  - H2 : mélange de CRT (MinGW → `msvcrt.dll`, LM Studio → UCRT/MSVC). *Test* : la même DLL MSVC est
    chargée par un `llama-server` b12600 MSVC standard en CI (`build-backend.yml`) ; si elle y marche et
    échoue dans LM Studio, le problème n'est pas la CRT.
  - H3 : symboles de `ggml-base.dll` absents ou ABI différente. *Test* : les 23 imports de la DLL sont
    présents dans le `ggml-base.dll` de LM Studio (preuve `tests/proofs/LMSTUDIO-ggml-base-imports.txt`).
- Piste expérimentale : `backend/lmstudio-shim` produit un `ggml_llamacpp.dll` de remplacement qui
  réexporte les 16 symboles du registre d'origine (vérifié identique) et ajoute MeshLLM. Non validé
  dans LM Studio.
- **Voie par défaut affichée dans l'interface** : conteneur + plugin « OpenAI-compatible endpoint »
  de LM Studio sur `http://127.0.0.1:8080/v1`.

## 5.4 Plafond théorique de décodage
Conception retenue : couches MeshLLM0 **contiguës** ⇒ une frontière PC→nœud→PC par token. Par token :
`set_tensor` (activations d'entrée, ~`n_embd × 4` octets), `graph_compute`, `get_tensor` (sortie).
ggml-rpc n'attend une réponse que sur l'opération synchrone finale ⇒ **≈ 1 aller-retour par token
et par bloc MeshLLM0** (2 si llama.cpp synchronise aussi après l'envoi).

`plafond_tps = 1000 / (k × RTT_ms + t_calcul_ms)`, k = 1 à 2.

| RTT | plafond (k=1, calcul négligé) | k=2 |
|---|---|---|
| 1 ms (LAN) | ~1000 t/s (le calcul domine) | ~500 |
| 10 ms | 100 t/s | 50 |
| 30 ms | 33 t/s | 16 |
| 80 ms | 12 t/s | 6 |

Le prompt (traitement par lots) amortit le RTT. L'interface affiche `1000/RTT` à côté de la mesure.
Fidélité (T4) : texte identique attendu à température 0 ; tout écart est signalé `ECART` et analysé
(les noyaux CUDA et CPU ne sont pas bit-à-bit identiques). Écart connu : `tests/kv_fidelity.py` a montré
local MeshLLM0 = distant mais ≠ référence après décalage de contexte — l'écart vient de la répartition,
pas du transport.
