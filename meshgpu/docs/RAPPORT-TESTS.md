# Rapport de tests MeshGPU — session du 02/12/2026

Règle suivie : **tout ce qui est marqué « PROUVÉ » a été exécuté** dans cet environnement ; les sorties
brutes sont dans `tests/proofs/`. Ce qui n'a pas pu être exécuté est marqué **NON PROUVÉ** avec la raison.

## 0. Environnement (phase 0)

| Outil | Résultat |
|---|---|
| Machine | Linux **aarch64** (Debian 12), 16 cœurs, 62 Gio RAM, **pas de GPU** |
| gcc/g++ 12, cmake 3.25, ninja, Go 1.23.4, MinGW-w64 (gcc 12) | installés et fonctionnels |
| Docker | **indisponible** : pas de démon, conteneur Kubernetes sans `CAP_SYS_ADMIN` (`CapEff=a80405fb`) |
| Wine | **inutilisable** : l'hôte est ARM64 ; Wine Debian arm64 n'exécute pas de PE x86-64 et ni box64 ni hangover ne sont disponibles |
| Réseau | GitHub, Hugging Face, registre Docker Hub (401 attendu) joignables |
| mesh-llm | binaire officiel **v0.80.0** aarch64 exécuté via la glibc 2.39 d'Ubuntu 24.04 (le binaire exige glibc ≥ 2.38) |

**Conséquence** : aucun test Windows réel n'a pu être exécuté ici. Les tests Windows (MSVC, LM Studio)
sont écrits dans `.github/workflows/build-backend.yml` et doivent être lancés sur `windows-latest`.
L'image CUDA est construite par `.github/workflows/build-image.yml` (non exécutée ici).

llama.cpp : tag `b12600`, commit vérifié `29b52d398b294509746ec0a3f28948a3107c0213`,
`GGML_BACKEND_API_VERSION 3`. Construction : `GGML_BACKEND_DL=ON BUILD_SHARED_LIBS=ON GGML_RPC=ON`, CPU.
Modèle de test : SmolLM2-135M-Instruct Q8_0 (30 couches). Génération gloutonne (`--temp 0 --seed 1`, 48 tokens).

## 1. Phase A — GPU virtuel local : PROUVÉ (Linux)

```
$ GGML_BACKEND_PATH=…/libggml-meshllm.so MESHLLM_VRAM_GB=4 llama-server --list-devices
[meshllm] registry MeshLLM loaded: device MeshLLM0, mode local, api v3
Available devices:
  MeshLLM0: mesh-llm virtual GPU (local delegation) (4096 MiB, 4096 MiB free)
```
- **Réponses identiques** : `llama-completion -ngl 0 -dev none` vs `-ngl 4 -dev MeshLLM0` → `cmp` : **IDENTIQUE**
  (`A2-cpu.out`, `A2-meshllm.out`).
- **Bloc contigu** : `[meshllm] graph_compute #1: 99 nodes, layers 26..29, input MeshLLM0#ffn_inp-26#0 [576 x 5] …`
  — avec `-ngl 4` sur un modèle à 30 couches, llama.cpp confie les 4 dernières couches (26 à 29) et la tête de sortie ;
  l'entrée est l'activation résiduelle de la couche précédente (576 flottants/token = 2,25 Kio). Avec un modèle
  de 8 couches on retrouve « couches 4 à 7 ». Le KV de ces couches est alloué dans MeshLLM0 (18 Mio).
- Dépendances : `readelf -d` → `libggml-base.so.1`, `libc.so.6` uniquement ; édition de liens `-Wl,--no-undefined`.

**Découverte importante** : dans b12600, `ggml_backend_dev_by_type`, `ggml_backend_reg_by_name`,
`ggml_backend_load*` sont dans **libggml** (registre), pas dans ggml-base. Sous Linux un plugin qui les
appelle fonctionne par chance (symboles globaux du processus) ; sous Windows il importerait `ggml.dll`,
**absente du runtime LM Studio** → `LoadLibrary` échoue. Le backend n'utilise désormais que ggml-base
(le CPU et le RPC sont chargés par `ggml_backend_init` de leur DLL). C'est l'hypothèse n°1 de l'échec MinGW (§6).

## 2. Combinaison avec un autre périphérique : PROUVÉ (substitut de CUDA0)

Faute de GPU, un second périphérique d'accélération (`RPC0`, serveur local) tient le rôle de CUDA0 :
```
Available devices:
  MeshLLM0: mesh-llm virtual GPU (127.0.0.1:50053) (64185 MiB, 64185 MiB free)
  RPC0: 127.0.0.1:50062 (64185 MiB, 64185 MiB free)
$ llama-completion … -ngl 99 -dev RPC0,MeshLLM0 -ts 3,1
[meshllm] graph_compute #1: 191 nodes, layers 24..29, input MeshLLM0#l_out-23#0 [576 x 5] 11.2 KiB …
```
Réponse **identique** à `-dev RPC0` seul (mêmes noyaux). Elle diffère de la référence CPU après ~20 tokens car
les couches 0–23 n'utilisent plus les noyaux CPU « repack » : écart numérique normal entre périphériques.
**NON PROUVÉ** : `CUDA0,MeshLLM0` avec une vraie carte NVIDIA (à exécuter sur votre PC).

## 3. Phase B — exécution distante du bloc : PROUVÉ (worker ggml) / NON PROUVÉ (étage mesh-llm natif)

Chaîne testée : llama-completion → MeshLLM0 (mode distant) → `meshgpu tunnel connect` (TLS 1.3, certificat épinglé,
preuve HMAC du secret liée à la session) → `meshgpu tunnel serve` → `ggml-rpc-server -c` (même commit b12600).

| Exécution | Réponse vs CPU | Envoyé (PC→nœud) | Reçu |
|---|---|---|---|
| 1er lancement (cache vide) | IDENTIQUE | 39,96 Mio (poids du bloc + tête de sortie) | 9,00 Mio (logits) |
| 2e lancement, seuil d'origine (10 Mio) | IDENTIQUE | 11,27 Mio | 9,00 Mio |
| 2e lancement, `patches/0001` (256 Kio) | IDENTIQUE | **1,18 Mio** (activations + graphes) | 9,00 Mio |

Journaux des deux côtés : `B-tunnel-warm.err.txt` (`remote mode: connected to stage worker`,
`remote buffer … allocated on stage worker`, `graph_compute … (remote stage)`), `B-tunnel-node.log.txt`
(`session authentifiée`), `B-worker.log.txt` (`Accepted client connection`, cache `~/.cache/llama.cpp/rpc`).
Sécurité : empreinte erronée → `empreinte du certificat du nœud inattendue` (`B-tunnel-badpin.log.txt`) ;
secret erroné → connexion refusée (test Go `TestTunnelPinningAndToken`).

**NON PROUVÉ** : l'exécution sur un nœud **mesh-llm standard** via `skippy-stage/2` (voir
`FAISABILITE-PHASE-B.md` : protocole interne génération 17, pas de chemin « activation rendue à l'appelant »).
Le worker ggml n'est pas un composant mesh-llm : il doit être présent sur le nœud (option O3/O4).

## 4. Fidélité du KV : PROUVÉ entre MeshLLM0 local et distant

`tests/kv_fidelity.py` + comparaisons, `llama-server -c 512 -np 2 --context-shift` :

| Cas | CPU vs MeshLLM0 distant | MeshLLM0 local vs distant |
|---|---|---|
| 2 requêtes parallèles (2 séquences) | IDENTIQUE | — |
| Préfixe réutilisé (`cache_prompt`, `seq_rm` partiel) | IDENTIQUE | — |
| 400 tokens avec 3 décalages de contexte (`n_discard = 127`) | écart au car. 557 | **IDENTIQUE (1730 car.)** |

L'écart du dernier cas apparaît avant le premier décalage et existe aussi entre CPU et CPU `--no-repack`
(car. 41) : il vient des noyaux, pas du KV distant. **NON PROUVÉ** : décodage spéculatif.

## 5. mesh-llm (binaire officiel v0.80.0) : PROUVÉ

- Nœud standard : `mesh-llm serve --gguf smollm2.gguf` → `Model loaded`, maillage non publié, jeton d'invitation.
- Client : `mesh-llm client --join-file invite` → `/api/status` : `is_client: true`, `publication_state: private`,
  1 pair `role: Host`, `rtt_ms: 1`, `serving_models` (`MESH-client-status.json`, jeton masqué).
- Requête OpenAI via le proxy du client → « The capital of France is Paris… » (`MESH-client-chat.json`).
- Chaînes du maillage chiffrées par QUIC (doc mesh-llm) ; console liée à 127.0.0.1 → relais `meshgpu forward` dans le conteneur.

## 6. Piste B (LM Studio natif) et diagnostic MinGW

- **NON PROUVÉ** : DLL MSVC, test contre le vrai `llama-server.exe`/`ggml-base.dll` du runtime v2.80.1, test dans LM Studio
  (pas de Windows, runtime LM Studio non téléchargeable publiquement). Le workflow Windows le fait si vous fournissez
  un zip du dossier runtime (`lmstudio_runtime_url`).
- DLL MinGW reconstruite (diagnostic) : imports `ggml-base.dll`, `KERNEL32.dll`, `msvcrt.dll` ; exports
  `ggml_backend_init`, `ggml_backend_score` (`meshgpu` `TestInspectBackendDLL`).
- Causes probables de l'échec MinGW, par ordre de probabilité :
  1. **import de `ggml.dll`** (registre) si la DLL appelait `ggml_backend_dev_by_type`/`reg_by_name`/`load` — absente du runtime ;
  2. `llm_engine.dll` qui n'appelle pas `ggml_backend_load_all` (donc ignore `GGML_BACKEND_PATH`) — vérifiable avec
     `MeshGPU.exe diag-lmstudio` (imports PE, chaîne `GGML_BACKEND_PATH` dans ggml-base/llm_engine) ;
  3. dépendances MinGW non résolues (`libgcc_s_seh-1.dll`, `libwinpthread-1.dll`) : corrigé par `-static-libgcc` ;
  4. mélange de CRT (`msvcrt` vs UCRT) : sans effet tant qu'aucun objet CRT ne traverse la frontière (cas du backend).

## 7. Application et conteneur

| Test | Résultat |
|---|---|
| `go test ./...` (tunnel, épinglage, shim Ollama, `docker run`, analyse des journaux, classement des nœuds, garde HTTP, PE) | **7/7 PASS** (`GO-tests.txt`) |
| `MeshGPU.exe` compilé (Windows amd64, 7,1 Mo) | compilé ; **non exécuté** (pas de Windows) |
| `entrypoint.sh serve` exécuté hors Docker (même script, mode nœud + client mesh-llm) | API OpenAI ✓, API Ollama (streaming NDJSON, `/api/tags`) ✓, console mesh-llm relayée ✓, MeshLLM0 distant ✓ |
| Arrêt propre (`SIGTERM` au script) | 0 processus restant, aucun plantage (ordre : llama-server avant le tunnel) |
| Interface web (servie par le binaire Linux, capturée dans un navigateur) | onglets Prérequis / Répartition / Maillage fonctionnels |
| Image Docker CUDA | **NON PROUVÉ** (pas de Docker) |

## 8. Mesures (CPU ARM, modèle 135M, 48 tokens)

| Configuration | Prompt (t/s) | Génération (t/s) |
|---|---|---|
| CPU seul | 1042 | 135 |
| 4 couches sur MeshLLM0 local | 949 | 105 |
| 4 couches sur MeshLLM0 distant (tunnel TLS, boucle locale) | 726 | 76 |
| RPC0 seul (substitut GPU) | 641 | 66 |
| RPC0 + MeshLLM0 distant (`-ts 3,1`) | 539 | 45 |

Le surcoût par token vient des allers-retours (≈ 2,2 Kio d'activation par token et par frontière ici ;
≈ 8 Kio pour un modèle 4096). Sur un vrai réseau, compter **≥ 1 RTT par token décodé et par frontière**.

## 9. Ce qui reste à faire
1. Lancer les deux workflows GitHub Actions (MSVC + tests Windows ; image CUDA dans GHCR).
2. Sur votre PC : `MeshGPU.exe`, prérequis, `CUDA0,MeshLLM0` avec un modèle plus gros que la carte.
3. Valider la piste B avec le runtime LM Studio v2.80.1 (zip du dossier runtime pour le workflow, ou `diag-lmstudio` local).
4. Phase B native mesh-llm : options O1/O2/O3 de l'étude.

## Itération « e-GPU » (décembre 2026)
Vérifié dans cet environnement (Linux arm64, sans GPU, sans Docker, sans Windows) :
- `MESHLLM_MODE` absent ⇒ mode distant ; nœud injoignable ⇒ `FATAL … no local fallback`, code de sortie 1.
- `MESHLLM_MODE=local` ⇒ bandeau rouge « MODE DIAGNOSTIC LOCAL » dans le journal.
- Transport `rpc-tunnel` : génération via un exécuteur ggml-rpc (CPU ici) ; journal nœud `[meshgpu-node] graph_compute #N on CPU`.
- `MESHLLM_TRANSPORT=skippy` échoue explicitement.
- Tests Go (dont fusion `apply-config` et amorçage du nœud) : OK. UI : 25/25 contrôles (iteration_2).
Non vérifié : workflows GitHub Actions (jamais exécutés), DLL MSVC, image Docker CUDA, `deploy-node` sur un vrai nœud, tests §8.
