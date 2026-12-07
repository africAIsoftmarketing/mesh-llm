# Premier lancement : de la Release à une réponse dans LM Studio

## 0. Construire la Release (une fois, sur GitHub)
1. Poussez ce dépôt sur GitHub (le fichier `meshgpu/versions.env` doit être versionné : il l'est désormais,
   le `.gitignore` racine l'excluait).
2. **Aucun secret à créer** : `GITHUB_TOKEN` suffit pour GHCR et la Release. Dans *Settings › Actions ›
   General*, laissez « Read and write permissions » aux workflows.
3. `git tag v0.2.0 && git push origin v0.2.0` → `release.yml` construit le backend Linux CUDA et MSVC, le paquet
   nœud, l'image Docker (GHCR), l'application et l'installateur, puis publie **une** Release.
4. Le paquet GHCR `meshgpu` est **privé** par défaut : rendez-le public (*Packages › meshgpu › Package
   settings*) ou exécutez `docker login ghcr.io` sur le PC avec un jeton `read:packages`.
5. Le paquet nœud est téléchargé par le nœud depuis la Release : avec un dépôt **public**, rien à faire. Avec
   un dépôt privé, déposez `meshgpu-node-executor-linux-cuda12.tar.gz` sur un serveur HTTPS interne et passez
   son URL à `deploy-node` (`--bundle-url`), avec le même SHA-256.

## 1. Sur le PC Windows
1. Téléchargez `MeshGPU-Setup.exe` depuis la Release et installez (sans droits administrateur).
2. Lancez MeshGPU : onglet **1 · Prérequis** → WSL2, Docker Desktop, `nvidia-smi` dans un conteneur, image.
   Chaque manque a un bouton de correction.

## 2. Déployer l'exécuteur sur VOTRE nœud (aucune installation manuelle sur le nœud)
Il faut votre **mesh-llm propriétaire** (celui qui possède le nœud) en marche sur la machine où vous lancez
le déploiement, avec sa console sur `http://127.0.0.1:3131` et son jeton
`%USERPROFILE%\.mesh-llm\owner-control-token-v2`.

Interface : onglet **4 · Maillage › Déployer l'exécuteur**. URL et SHA-256 du paquet sont pré-remplis
(Release correspondant à votre version). Saisissez l'identifiant owner-control du nœud et l'adresse
`hôte:7443` où le PC joindra le tunnel. **Aperçu** montre la requête (secret et clé masqués) ; **Déployer**
l'applique.

Ligne de commande équivalente :
```
MeshGPU.exe deploy-node --endpoint <identifiant du nœud> --node-addr 10.0.0.5:7443
```
Ce qui se passe : mesh-llm ajoute le plugin `meshgpu-executor` (commande approuvée explicitement dans la
requête), le nœud télécharge une fois le paquet (vérifié par SHA-256), puis lance l'exécuteur sur
127.0.0.1 derrière le tunnel TLS. **L'empreinte et un secret neuf sont enregistrés automatiquement** dans
MeshGPU (mode nœud) : rien à recopier.

Le port 7443 du nœud doit être joignable depuis le PC (réseau privé ou VPN ; ne l'ouvrez pas sur Internet
sans pare-feu, même s'il exige certificat épinglé et secret).

## 3. Configurer et démarrer
Onglet **2 · Modèle & répartition** : fichier GGUF, périphériques `CUDA0` + `MeshLLM0`, `-ngl`, `-ts`,
mode **e-GPU**. **Détecter les GPU** doit afficher `MeshLLM0 … (N MiB, N MiB free)` avec N = VRAM libre du
nœud. **Démarrer le moteur**.
Le mode « DIAGNOSTIC LOCAL » (rouge) calcule sur le PC : ce n'est pas l'e-GPU.
Si le nœud est injoignable, le moteur s'arrête avec `[meshllm] FATAL … no local fallback`.

## 4. LM Studio
Onglet **5 · LM Studio** → « Configuration en un clic » (copie URL, clé et modèle), puis dans LM Studio, plugin
*OpenAI-compatible endpoint* : URL `http://127.0.0.1:8080/v1`, clé quelconque. Envoyez « Bonjour ».

## 5. Tests d'acceptation
- Sur le nœud : `bash run-node.sh` (lecture seule), laissez tourner pendant les tests du PC, puis Ctrl+C.
- Sur le PC, avec l'empreinte et le secret (affichés par `deploy-node`, ou dans
  `%APPDATA%\MeshGPU\config.json`) :
  `powershell -ExecutionPolicy Bypass -File tests\run-pc.ps1 -ModelDir D:\Modeles -Model gros.gguf -NodeAddr 10.0.0.5:7443 -Pin <empreinte> -Token <secret> [-NodeSsh user@10.0.0.5]`
- Renvoyez `resultats-tests.zip` et `resultats-noeud.zip` (le secret n'y figure pas).

## Ce qui est prouvé et ce qui ne l'est pas
- **Vérifié dans cette session de correction** (Linux, sans GPU ; le CPU d'un `ggml-rpc-server` joue le rôle
  du GPU du nœud ; modèle de test à poids aléatoires) : MeshLLM0 distant via le tunnel, sortie identique au
  calcul local de référence, sous-graphes exécutés côté nœud, cache de poids (25,0 → 9,4 Mio), reconnexion
  quand le tunnel démarre en retard, arrêt franc nœud absent ou coupé, amorce réelle du nœud
  (téléchargement, SHA-256, `exec` du plugin), protocole de plugin décodé par le `plugin.proto` officiel,
  tests Go, interface.
- **Vérifié par la CI à chaque construction** : compilations Linux CUDA et Windows MSVC, exports et
  dépendances de la DLL, tests Go, `--list-devices`, essai distant à travers le tunnel avec coupure du nœud,
  conteneur en mode nœud injoignable.
- **Non prouvé tant que vous n'avez pas lancé §5** : VRAM et calcul CUDA du nœud, vrai démon mesh-llm lançant
  le plugin, `apply-config` sur un vrai nœud, Windows réel, LM Studio, injection native.
