# Choix techniques MeshGPU (§5)

Sources lues pour cette version (toutes les versions sont dans `meshgpu/versions.env`) :
- **llama.cpp b12600, commit `29b52d398`** (clone du tag, commit vérifié) ;
- **mesh-llm v0.80.0** (tag `v0.80.0`, commit `2b9e64a`), version embarquée dans l'image. Les chemins
  ci-dessous sont relatifs à `mesh/crates/` sauf mention contraire. Les citations de la version précédente
  de ce document renvoyaient à une archive v0.72.1 dont l'arborescence n'existe plus ; elles ont été
  revérifiées et remplacées.

## 5.1 Exécution côté nœud : voie (b) retenue

### (a) Étage Skippy ouvert par un client externe : écartée
| Constat | Fichier:ligne (v0.80.0) |
|---|---|
| L'ALPN d'étage est `skippy-stage/2` | `skippy/crates/skippy-protocol/src/validation.rs:5` (racine du dépôt) |
| Un flux d'étage n'est servi qu'à un pair admis | `mesh-llm-host-runtime/src/mesh/stage_transport.rs:1265` (`stage_stream_admitted`), `:1325` |
| Le transfert d'artefacts entre pairs n'accepte que `hf://namespace/repo@revision` immuable | `mesh-llm-host-runtime/src/models/artifact_transfer.rs:460-466` (`parse_hf_package_ref`) |
| Le chargement d'une répartition en étages suit un paquet `hf://` | `mesh-llm-host-runtime/src/runtime/local_split/loading.rs:339` |

Conclusion inchangée : les poids d'un étage viennent d'un paquet `hf://` publié, et le protocole travaille en
**tranches de couches**, pas en **buffers ggml** (`alloc_buffer` / `set_tensor` / `graph_compute`) comme
l'exige le §3. Un GGUF privé ne peut pas y être poussé tenseur par tenseur. Le backend garde une entrée
`skippy` dans sa table `Transport` qui **échoue explicitement** (`MESHLLM_TRANSPORT=skippy`).

### (b) Exécuteur ggml poussé par `owner-control` / `apply-config` : retenue
Contrat vérifié dans le code de mesh-llm v0.80.0 :

| Constat | Fichier:ligne |
|---|---|
| Routes `POST /api/runtime/control/get-config` et `/apply-config` de la console locale | `mesh-llm/src/commands/runtime.rs:239`, `:357` |
| Corps d'`apply-config` : `endpoint`, `expected_revision`, `config` (+ `plugin_command_approvals`) | `mesh-llm/src/commands/runtime.rs:730-740` ; `mesh-llm-host-runtime/src/api/routes/runtime.rs:269-275` |
| **Jeton exigé** : `Authorization: Bearer`, lu dans `~/.mesh-llm/owner-control-token-v2` (ou `$MESH_LLM_OWNER_CONTROL_TOKEN_FILE`) ; sinon HTTP 401 | `mesh-llm-commands/src/owner_control.rs:15-21` ; `mesh-llm-host-runtime/src/api/routes/runtime.rs:1073-1098` |
| Réponse de `get-config` : `{"snapshot":{"revision","config",…}}` | `mesh-llm-host-runtime/src/api/routes/runtime.rs:482`, `:1124-1140` |
| Un refus d'`apply-config` répond **HTTP 200** avec `"success": false` | `mesh-llm-host-runtime/src/api/routes/runtime.rs:595` |
| Toute commande de plugin nouvelle ou modifiée doit figurer dans `plugin_command_approvals`, sinon refus | `mesh-llm-host-runtime/src/mesh/owner_control/plugin_command_approval.rs:65-77` |
| Entrée de plugin : `name`, `enabled`, `command`, `args`, `startup{connect_timeout_secs, init_timeout_secs}` | `mesh-llm-config/src/model.rs:1838-1877`, `:1923-1932` |
| Le nœud lance le plugin (`command` + `args`, variables `MESH_LLM_PLUGIN_ENDPOINT/TRANSPORT/NAME`), `kill_on_drop` | `mesh-llm-host-runtime/src/plugin/runtime.rs:269-288` |
| Il attend que le plugin se connecte (10 s par défaut), puis exige une réponse `Initialize` valide | `runtime.rs:303-315`, `:432-466` ; `plugin/startup.rs:6` |
| `server_info_json` doit se lire comme `rmcp::model::ServerConfig` | `runtime.rs:655` |
| Supervision par `HealthRequest` ; état non OK = redémarrage | `runtime.rs:493-538` |
| Trames : longueur u32 petit-boutiste + `Envelope` protobuf ; protocole 3 | `mesh-llm-plugin/src/io.rs:225` ; `mesh-llm-plugin/src/lib.rs:104` ; `mesh-llm-plugin/proto/plugin.proto:5` |
| Des `settings` libres pour un plugin non installé sont refusées en validation stricte | `mesh-llm-config/src/plugin_validation.rs:174` |

Implémentation :
1. `MeshGPU.exe deploy-node` (ou le bouton « Déployer l'exécuteur », onglet 4) lit le jeton owner-control,
   appelle `get-config`, ajoute ou remplace le plugin `meshgpu-executor` sans toucher aux autres, et appelle
   `apply-config` avec la révision lue **et** l'approbation exacte de la commande. Une réponse
   `success:false` est traitée comme une erreur.
2. `deploy-node` génère sur le PC le certificat du nœud (P-256) et un secret neuf : l'empreinte est donc connue
   avant le démarrage du nœud et enregistrée automatiquement dans la configuration MeshGPU. Il n'y a plus
   besoin d'aller lire un journal sur le nœud.
3. La commande du plugin est un `/bin/sh -c` d'amorçage : il télécharge **une fois** le paquet
   `meshgpu-node-executor-linux-cuda12.tar.gz` (binaires seulement, **aucun poids**, bibliothèques CUDA
   incluses), vérifie son **SHA-256**, écrit secret et certificat en 0600, puis fait `exec` de
   `meshgpu node-plugin`. `connect_timeout_secs` est porté à 900 s pour ce premier téléchargement.
4. `meshgpu node-plugin` (`app/nodeplugin.go`) parle le protocole de plugin v3 (initialisation, santé, arrêt,
   refus poli des autres requêtes), lance `ggml-rpc-server` **lié à 127.0.0.1** avec le cache de poids, et sert
   le tunnel TLS 1.3 (certificat épinglé + jeton lié à la session), seul point d'entrée. Si le plugin
   disparaît, le noyau arrête l'exécuteur (`Pdeathsig`) : pas d'orphelin.

Vérifié dans cette session (Linux, sans GPU, CPU à la place du GPU du nœud) : amorce réelle (téléchargement,
SHA-256, `exec`, fichiers 0600, plus aucun secret dans la liste des processus), génération identique à la
référence à travers ce nœud, arrêt propre. Les réponses du plugin ont été décodées par une implémentation
protobuf générée depuis le `plugin.proto` officiel v0.80.0. **Non vérifié** : un vrai démon mesh-llm lançant
le plugin (l'exécution du binaire officiel n'a pas été possible dans cette session) et `apply-config` sur un
vrai nœud propriétaire. C'est l'objet de `tests/run-node.sh`.

Limites écrites noir sur blanc :
- `deploy-node` doit tourner **sur la machine où tourne votre mesh-llm propriétaire** (console locale + jeton
  `owner-control-token-v2`). Le client mesh-llm du conteneur n'est pas propriétaire de vos nœuds ;
- le secret du tunnel et la clé privée du nœud sont dans la configuration mesh-llm du nœud (accès réservé au
  propriétaire, transit chiffré par owner-control). Ils ne figurent sur la ligne de commande que pendant
  l'amorçage, avant l'`exec` ;
- le chiffrement est celui du **tunnel MeshGPU** (TLS 1.3 + épinglage + jeton), transporté en IP (réseau
  privé ou VPN). Il n'emprunte pas encore les canaux QUIC du maillage ;
- le paquet nœud doit être téléchargeable par le nœud : une Release **publique** fonctionne directement ; pour
  un dépôt privé, hébergez le paquet sur un serveur interne et passez `--bundle-url` ;
- nœuds Linux x86_64 avec pilote NVIDIA uniquement (transport de plugin `unix`).

### (c) Ce qu'il faudrait contribuer en amont pour une voie native
Un type de requête d'étage « buffer ggml » (allocation, `set_tensor` par empreinte, `graph_compute`) dans
`skippy-protocol`, ou l'acceptation de paquets privés transmis entre pairs du même propriétaire
(`artifact_transfer.rs:460`), plus un canal de flux de plugin sur QUIC exposé à un client externe.

## 5.2 Poids privés
Le GGUF reste sur le PC. llama.cpp alloue les couches MeshLLM0 dans un buffer distant
(`remote buffer … MiB allocated on stage worker`) et envoie chaque tenseur par `set_tensor`, à travers le tunnel
chiffré. Le cache par empreinte de ggml-rpc évite le renvoi ; il n'est utilisé que pour les buffers de poids
(`ggml/src/ggml-rpc/ggml-rpc.cpp:864-866`, `usage == WEIGHTS`) et seulement au-delà d'un seuil, abaissé de
10 Mio à 256 Kio par `patches/0001-ggml-rpc-meshgpu.patch` (`ggml-rpc.cpp:118`). Cache sur le nœud :
`~/.meshgpu/node-<sha>/cache`. Aucun service public.

Mesuré dans cette session (petit modèle de test) : 25,0 Mio envoyés au premier chargement, 9,4 Mio au second ;
le reste correspond aux tenseurs sous le seuil (128 à 256 Kio dans ce modèle minuscule). Sur un vrai modèle,
presque tous les tenseurs dépassent 256 Kio.

Compteurs du backend (`[meshllm] counters`) : octets de poids **proposés** au nœud, octets d'activations
envoyés et reçus, nombre d'appels. Les octets **réellement** envoyés (après cache) sont ceux du tunnel
(`[tunnel] total connect : … MiB envoyés`, imprimé à l'arrêt).

## 5.3 Injection native dans LM Studio
- `ggml-meshllm.dll` est compilée avec **MSVC `/MT`** sur `windows-latest` ; `dumpbin /exports` et
  `/dependents` sont vérifiés (`ggml-base.dll` + DLL système uniquement).
- `GGML_BACKEND_PATH` n'est lu que par `ggml_backend_load_all()` (`ggml/src/ggml-backend-reg.cpp:594-595`).
- Inspection du runtime 2.80.1 (version précédente de ce travail) : le registre est renommé
  `ggml_llamacpp.dll` (CPU/CUDA liés dedans) ; `llama-server.exe` n'importe pas `ggml_backend_load_all` ;
  la chaîne `GGML_BACKEND_PATH` n'a pas été trouvée dans le moteur.
- **Pourquoi la DLL MinGW a échoué — hypothèses vérifiables :**
  - H1 : le moteur LM Studio n'appelle pas `ggml_backend_load_all`, donc ignore `GGML_BACKEND_PATH`.
    *Test qui tranche* : T10 de `run-pc.ps1` avec la DLL **MSVC** ; si `MeshLLM0` n'apparaît pas, H1 est confirmée.
  - H2 : mélange de CRT (MinGW → `msvcrt.dll`, LM Studio → UCRT). *Test* : la même DLL MSVC est chargée par un
    `llama-server` b12600 MSVC standard en CI (`build-backend.yml`, étape « local diagnostic ») ; si elle y
    fonctionne et échoue dans LM Studio, la CRT n'est pas en cause.
  - H3 : symboles de `ggml-base.dll` absents ou ABI différente. *Test* : les imports de la DLL sont comparés
    aux exports du `ggml-base.dll` de LM Studio par `MeshGPU.exe diag-lmstudio`.
- Piste expérimentale : `backend/lmstudio-shim` fournit un `ggml_llamacpp.dll` de remplacement qui charge
  `GGML_BACKEND_PATH` lors de la première interrogation du registre. Non validé dans LM Studio.
- Correction : l'injection native définissait seulement `GGML_BACKEND_PATH`, sans nœud. Elle définit
  désormais aussi `MESHLLM_MODE=remote` et `MESHLLM_ENDPOINT=127.0.0.1:50060`, et MeshGPU.exe maintient un
  **tunnel hôte** chiffré vers le nœud tant qu'il est ouvert.
- **Voie par défaut affichée dans l'interface** : conteneur + plugin « OpenAI-compatible endpoint » sur
  `http://127.0.0.1:8080/v1`.

## 5.4 Plafond théorique de décodage
Conception retenue : couches MeshLLM0 **contiguës** ⇒ une frontière PC→nœud→PC par token. Par token :
`set_tensor` (activations d'entrée, ~`n_embd × 4` octets), `graph_compute`, `get_tensor` (sortie).
Le client ggml-rpc de b12600 est **pipeliné** : `set_tensor` et `graph_compute` partent sans attendre
(file `rpc_dispatcher`), seul `get_tensor` attend la réponse ⇒ **≈ 1 aller-retour par token et par bloc
MeshLLM0**. Si la couche de sortie est sur MeshLLM0, les logits redescendent à chaque token
(`n_vocab × 4` octets, ~125 Kio pour 32 000 tokens), ce qui ajoute du temps de transfert sur un lien lent.

`plafond_tps = 1000 / (k × RTT_ms + t_calcul_ms + t_transfert_ms)`, k ≈ 1.

| RTT | plafond (k=1, calcul et transfert négligés) |
|---|---|
| 1 ms (LAN) | ~1000 t/s (le calcul domine) |
| 10 ms | 100 t/s |
| 30 ms | 33 t/s |
| 80 ms | 12 t/s |

Le traitement du prompt (par lots) amortit le RTT. L'interface affiche `1000/RTT`, avec le RTT du maillage
s'il est connu, sinon la durée de la poignée de main ggml-rpc à travers le tunnel (approximation par excès).

## 5.5 Comportement quand le nœud manque
- Au démarrage, le backend réessaie pendant `MESHLLM_CONNECT_TIMEOUT_S` secondes (20 par défaut) : le tunnel
  ou l'exécuteur peuvent démarrer après le moteur.
- Si MeshLLM0 fait partie des périphériques du modèle et que le nœud reste injoignable, le moteur s'arrête
  **avant** de charger les couches de MeshLLM0 (message `FATAL … no local fallback`). Mesure : le code
  d'origine échouait aussi, mais seulement à l'initialisation du contexte, après avoir placé ces couches en RAM.
- Si MeshLLM0 n'est pas demandé (`-dev CUDA0`), rien ne change : la carte NVIDIA reste utilisable seule (§2.4).
  Dans le conteneur, le backend n'est même pas chargé.
- Nœud perdu pendant une génération : ggml-rpc abandonne ; le backend affiche d'abord
  `[meshllm] FATAL: connection to the MeshLLM0 node lost … No local fallback`. Correction : avec
  `llama-completion` ou un moteur qui n'ignore pas `SIGPIPE`, le processus mourait **sans aucun message**
  (code 141) ; le backend ignore désormais `SIGPIPE` en mode distant. `llama-server` l'ignorait déjà
  (`tools/server/server.cpp:807`).
- Aucune politique de redémarrage du conteneur : une panne reste visible.
