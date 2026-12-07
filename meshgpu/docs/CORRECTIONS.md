# Corrections et débogage — 2026-12-07

Revue complète de `mesh-llm-main_v2` contre le cahier des charges, avec les sources réelles de
**llama.cpp b12600 (`29b52d398`)** et de **mesh-llm v0.80.0**. Pour chaque défaut : la cause, la correction,
et ce qui l'a vérifié. Les sorties brutes sont dans `tests/proofs/correction-2026-12-07/`.

Légende : **E** = éprouvé dans cette session (exécution réelle, Linux, sans GPU) ; **T** = test automatique
ajouté (Go ou CI) ; **R** = relu contre le code source amont, non exécuté.

## Bloquants : rien ne se construisait ou ne se déployait

| # | Défaut | Cause | Correction | Vérif. |
|---|---|---|---|---|
| 1 | Les 4 workflows échouent dès la 1re étape | `meshgpu/versions.env` absent : le `.gitignore` racine exclut `*.env` | Fichier créé, exception `!meshgpu/versions.env` | E |
| 2 | `deploy-node` toujours refusé (401) | `get-config`/`apply-config` exigent `Authorization: Bearer` + jeton `owner-control-token-v2` | Jeton lu (`--owner-token-file`, défaut mesh-llm) et envoyé ; message clair si 401/403 | T, R |
| 3 | `deploy-node` aurait **écrasé la configuration du nœud** | La réponse est `{"snapshot":{…}}` : le code lisait `config`/`revision` à la racine → configuration vide, révision 0 | Lecture de `snapshot.config` et `snapshot.revision` ; refus si absents | T, R |
| 4 | `deploy-node` toujours refusé (approbation) | Une commande de plugin nouvelle ou modifiée doit être listée dans `plugin_command_approvals` | Approbation exacte (plugin, commande, arguments) jointe | T, R |
| 5 | Refus du nœud pris pour un succès | `apply-config` répond HTTP 200 avec `"success": false` | `success` contrôlé, erreur et diagnostics affichés | T |
| 6 | L'exécuteur nœud tué et relancé en boucle | mesh-llm attend que le plugin se connecte à `MESH_LLM_PLUGIN_ENDPOINT` (10 s) et réponde à `Initialize`, sinon `kill_on_drop` ; l'amorce `/bin/sh` ne le faisait pas | Nouveau `meshgpu node-plugin` : protocole de plugin v3 (initialisation, santé, arrêt), supervision de `ggml-rpc-server` et du tunnel ; `connect_timeout_secs=900` pour le premier téléchargement | E (amorce réelle), T, croisé avec `plugin.proto` officiel |
| 7 | `MeshGPU.exe` sans DLL : injection native impossible | Le workflow ne copiait pas la DLL dans `app/payload/` avant `go:embed` | Copie des DLL MSVC dans `payload/` + contrôle `MeshGPU.exe payload-check` en CI | T (CI) |
| 8 | Image introuvable | GHCR exige un propriétaire en minuscules ; l'application visait `ghcr.io/meshgpu/…` | Nom calculé en minuscules ; image de la Release injectée dans l'exe (`-X main.defaultImage`) | R |
| 9 | Paquet nœud inutilisable sur la plupart des nœuds | Bibliothèques CUDA (`libcudart`, `libcublas`, `libcublasLt`) absentes ; glibc d'Ubuntu 24.04 | Bibliothèques CUDA embarquées, construction sous Ubuntu 22.04, fichier `.sha256` produit | R |

## e-GPU : comportement réel de MeshLLM0

| # | Défaut | Correction | Vérif. |
|---|---|---|---|
| 10 | Nœud perdu en cours de génération : le moteur mourait **sans aucun message** (`SIGPIPE`, code 141) dès qu'il n'ignorait pas `SIGPIPE` (llama-completion, moteurs tiers) | `SIGPIPE` ignoré en mode distant + rappel d'abandon chaîné : `[meshllm] FATAL: connection to the MeshLLM0 node lost … No local fallback` | E |
| 11 | Nœud absent au démarrage : échec tardif (après placement des couches de MeshLLM0 en RAM du PC) | Arrêt **avant** le chargement de ces couches ; un modèle sur `CUDA0` seul n'est pas touché | E |
| 12 | Course au démarrage : si le tunnel arrivait après le moteur, MeshLLM0 restait définitivement à 0 Mio | Reconnexion pendant `MESHLLM_CONNECT_TIMEOUT_S` (20 s par défaut) | E |
| 13 | Pas de compteur d'octets de poids (§6.1) | Compteurs `poids proposés / activations ↑ ↓ / appels`, totaux réels du tunnel à l'arrêt, affichés dans l'interface | E |
| 14 | Redémarrage automatique du conteneur (`on-failure:3`) masquant une panne du nœud ; code de retour 0 | Plus de politique de redémarrage ; le point d'entrée propage le code de sortie | T (CI) |
| 15 | Backend MeshLLM0 chargé même avec `DEVICES=CUDA0` | Non chargé si MeshLLM0 n'est pas demandé | R |
| 16 | Exécuteur du nœud pouvant charger MeshLLM0 lui-même (variable héritée) | `GGML_BACKEND_PATH` et `MESHLLM_*` retirés de son environnement | E |
| 17 | Injection native LM Studio sans nœud : `GGML_BACKEND_PATH` seul, pas de `MESHLLM_ENDPOINT` ni de tunnel côté Windows | `MESHLLM_MODE`/`MESHLLM_ENDPOINT` définis ; MeshGPU.exe garde un tunnel hôte ouvert | T (compilation), R |

## Sécurité et souveraineté

| # | Défaut | Correction | Vérif. |
|---|---|---|---|
| 18 | Secret du tunnel en clair dans `resultats.txt` (ligne `docker run` journalisée) — fichier que vous renvoyez | Secret passé par un fichier d'environnement temporaire hors du dossier de résultats | R (PowerShell non exécutable ici) |
| 19 | Secret du tunnel sur la ligne de commande `docker run` de l'application | `--env-file` temporaire en 0600, supprimé après lancement | T |
| 20 | Pin à aller lire dans un journal du nœud | Certificat généré par `deploy-node`, empreinte enregistrée automatiquement ; secrets absents de la liste des processus après `exec` | E |
| 21 | Polices Google chargées par l'interface locale | Supprimées (polices système) | R |
| 22 | `mesh-llm` lancé avec `LD_LIBRARY_PATH=/opt/llama` (il embarque sa propre `libggml-base.so`) | Lancé sans les variables de llama.cpp | R |

## Tests et outillage

| # | Défaut | Correction | Vérif. |
|---|---|---|---|
| 23 | T5 lisait les journaux d'un conteneur supprimé par `rm -f` (sans totaux) | Arrêt propre avant collecte ; totaux du tunnel imprimés sur SIGTERM et comptés en continu | E (totaux) |
| 24 | T6 dépendait de `pgrep`, absent de l'image | PID du tunnel écrit dans `/tmp/meshgpu-tunnel.pid` ; `procps` ajouté à l'image | R |
| 25 | « Détecter les GPU » échouait toujours en mode nœud (pas d'adresse ni de secret transmis) | Paramètres du nœud transmis, nœud injoignable signalé (0 Mio) au lieu d'un arrêt | T |
| 26 | Étapes LM Studio de la CI bloquantes (URL de téléchargement non garantie) | `continue-on-error` : diagnostic informatif | — |
| 27 | `apt-get` sans `DEBIAN_FRONTEND=noninteractive` dans un conteneur CI | Ajouté | — |

## Ce que je n'ai pas pu vérifier ici
- Rien sous Windows ni avec un GPU NVIDIA : pas de Windows ni de GPU dans cet environnement.
- Les scripts PowerShell (`run-pc.ps1`) : relus, pas exécutés (pas de PowerShell ici).
- Un vrai démon mesh-llm lançant le plugin : l'exécution du binaire officiel n'a pas été possible dans cette
  session. Le protocole a été vérifié par décodage croisé avec le `plugin.proto` officiel, et le contrat
  `apply-config` contre le code source.
- Les workflows GitHub : YAML validé, commandes éprouvées localement quand c'était possible ; seul un
  `git push` les exécutera vraiment.
