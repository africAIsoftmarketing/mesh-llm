# Guide d'installation et d'utilisation de MeshGPU

MeshGPU fait apparaître un nœud mesh-llm comme un GPU local nommé **MeshLLM0** pour llama.cpp,
LM Studio et tout client de l'API OpenAI. Votre carte NVIDIA (**CUDA0**) reste utilisable, seule ou
combinée : `-dev CUDA0,MeshLLM0`.

## 1. Ce qu'il vous faut
- Windows 10 22H2 ou Windows 11, 64 bits, droits administrateur pour la première installation ;
- une carte NVIDIA avec un pilote récent (facultatif mais recommandé) ;
- environ 15 Go libres (Docker Desktop + image) ;
- pour l'e-GPU : un nœud mesh-llm (Linux, NVIDIA) que vous possédez, joignable en IP depuis le PC (voir §6).

## 2. Installation
1. Téléchargez `MeshGPU-Setup.exe` depuis la Release GitHub et lancez-le (installation dans
   `%LOCALAPPDATA%\MeshGPU`, sans droits administrateur, raccourcis menu Démarrer et Bureau).
   Variante : `MeshGPU.exe` seul (la DLL MSVC y est embarquée), puis bouton **Installer**.
2. L'interface s'ouvre dans votre navigateur (`http://127.0.0.1:7860`, accessible uniquement depuis votre PC,
   protégée par un jeton de session).

## 3. Prérequis (onglet 1)
MeshGPU vérifie dans l'ordre et propose un bouton de correction pour chaque manque :

| Vérification | Correction automatique |
|---|---|
| WSL2 | `wsl --install --no-distribution` (demande d'élévation, puis **redémarrage de Windows**) |
| Docker Desktop installé | `winget install Docker.DockerDesktop` |
| Moteur Docker démarré, conteneurs Linux | lance Docker Desktop et attend qu'il réponde |
| Carte NVIDIA (hôte) | conseil : installer le pilote depuis nvidia.fr |
| GPU dans Docker | test réel `docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi -L` |
| Image MeshGPU | `docker pull` de l'image (champ « Image Docker » dans *Avancé*) |

L'image par défaut est celle de votre Release : `ghcr.io/<votre-compte-en-minuscules>/meshgpu:<version>`
(fixée à la construction de MeshGPU.exe). Si le paquet GHCR est privé, exécutez `docker login ghcr.io`.
Vous pouvez aussi la construire : `docker compose build` dans le dossier `meshgpu`.

## 4. Choisir le modèle et la répartition (onglet 2)
1. **Parcourir…** ouvre le sélecteur de fichiers Windows (fichiers `.gguf`).
2. Cochez **CUDA0** et/ou **MeshLLM0**. L'aperçu montre la commande exacte (`-dev`, `-ngl`, `-ts`).
3. `-ngl 99` place toutes les couches sur les GPU ; `-ts 3,1` en donne 3/4 à CUDA0 et 1/4 à MeshLLM0.
   llama.cpp confie toujours à MeshLLM0 un **bloc contigu** de couches (les dernières, avec `CUDA0,MeshLLM0`).
4. **VRAM annoncée par MeshLLM0** : 0 (recommandé) = VRAM libre réelle du nœud ; une autre valeur la force.
5. **Détecter les GPU** lance un conteneur éphémère et affiche les périphériques vus par le moteur
   (attendu : `CUDA0` et `MeshLLM0`).
6. **Démarrer le moteur** : l'API OpenAI écoute sur `http://127.0.0.1:8080/v1`, l'API compatible Ollama sur
   `http://127.0.0.1:11434`.

## 5. Suivre le moteur (onglets 3, 4 et 6)
- **Moteur** : couches confiées à MeshLLM0, couches déportées, mémoire par périphérique, tokens/s,
  latence, bouton **Tester** (requête réelle), activité du backend MeshLLM0 (entrées/sorties d'activation).
- **Maillage** : lecture de la console mesh-llm (`/api/status`) : pairs, VRAM, RTT, nœud recommandé
  (score = VRAM / (1 + RTT/20 ms)). Renseignez le **jeton d'invitation** de votre maillage privé dans
  l'onglet 2 : le conteneur le rejoint comme **client** (aucune ressource prêtée au maillage).
- **Journal** : journal de l'application et du conteneur.
- **Quitter** arrête le conteneur et tous ses processus. Fermer la console fait de même.

## 6. Exécuter les couches de MeshLLM0 sur un nœud (e-GPU)
**Voie normale (aucune installation sur le nœud)** : onglet 4, « Déployer l'exécuteur », ou
`MeshGPU.exe deploy-node` — voir `docs/PREMIER-LANCEMENT.md` §2. Le plugin `meshgpu-executor` est poussé
par owner-control ; empreinte et secret sont enregistrés automatiquement.

**Voie d'essai (hors mesh-llm, si vous avez déjà Docker sur une machine)** :
```
docker run -d --name meshgpu-worker --gpus all -p 7443:7443 -e MESHGPU_TUNNEL_TOKEN=<secret de 16+ caractères> \
  ghcr.io/<vous>/meshgpu:<version> worker
docker logs meshgpu-worker 2>&1 | grep empreinte     # copiez l'empreinte
```
Puis dans l'onglet 2 : mode **e-GPU**, adresse `machine:7443`, empreinte, secret.

Dans les deux cas, seul le port 7443 (TLS) est exposé ; `ggml-rpc-server` écoute sur 127.0.0.1. Les poids du
bloc ne sont envoyés qu'une fois (cache par empreinte côté nœud) et le cache KV de ces couches reste sur le nœud.

## 7. LM Studio (onglet 5)
**Voie A (recommandée)** : installez le plugin d'endpoint compatible OpenAI de LM Studio, adresse de base
`http://127.0.0.1:8080/v1`, clé quelconque (`meshgpu`), modèle = nom renvoyé par `/v1/models`.

**Voie B (expérimentale)** : **Diagnostiquer le runtime** inspecte
`%USERPROFILE%\.lmstudio\extensions\backends\llama.cpp-win-x86_64-nvidia-cuda12-avx2-2.80.1\`
(imports/exports PE, présence de `ggml_backend_load_all`, chaîne `GGML_BACKEND_PATH`, dépendances manquantes de la DLL).
**Activer l'injection** (nœud configuré requis) extrait `ggml-meshllm.dll` (MSVC), `ggml-rpc.dll` et le shim dans
`%LOCALAPPDATA%\MeshGPU`, définit pour votre compte `GGML_BACKEND_PATH`, `MESHLLM_MODE=remote` et
`MESHLLM_ENDPOINT=127.0.0.1:50060`, installe le shim de registre dans le runtime, et **ouvre un tunnel chiffré
vers le nœud tant que MeshGPU reste ouvert**. Fermez puis rouvrez LM Studio. **Désactiver** restaure tout.
Cette voie n'a pas encore été validée sur un vrai LM Studio.

## 8. Autres clients
Tout client OpenAI : `base_url=http://127.0.0.1:8080/v1`. Clients Ollama : `http://127.0.0.1:11434`.

## 9. Dépannage
| Symptôme | Action |
|---|---|
| « port 7860 occupé » | MeshGPU est déjà ouvert : utilisez l'onglet existant |
| GPU absent dans Docker | mettez à jour le pilote NVIDIA et Docker Desktop ; Settings › General › « Use the WSL 2 based engine » |
| MeshLLM0 absent de la détection | vérifiez l'image (champ *Avancé*) ; journal du conteneur, lignes `[meshllm]` |
| « empreinte inattendue » dans le journal du tunnel | l'empreinte ne correspond pas au certificat du nœud : redéployez (onglet 4) ou recopiez-la |
| `FATAL … unreachable` au démarrage | tunnel ou exécuteur absent : vérifiez le port 7443, puis `tests/run-node.sh` sur le nœud (`plugin.log`) |
| `FATAL: connection to the MeshLLM0 node lost` | nœud coupé pendant le calcul : le moteur s'arrête volontairement (aucun repli local) ; redémarrez-le |
| `deploy-node` : HTTP 401 | lancez-le là où tourne votre mesh-llm propriétaire (jeton `owner-control-token-v2`) |
| `deploy-node` : « apply-config refusé » | lisez l'erreur et les diagnostics renvoyés par le nœud ; la révision a peut-être changé : relancez |
