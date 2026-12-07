# Premier lancement : de la Release à une réponse dans LM Studio

## 0. Construire la Release (une fois, sur GitHub)
1. Poussez ce dépôt sur GitHub. Aucun secret à créer : `GITHUB_TOKEN` suffit (GHCR + Release).
   Rendez le paquet GHCR `meshgpu` public ou connectez Docker avec `docker login ghcr.io`.
2. `git tag v0.1.0 && git push --tags` → `release.yml` construit backend Linux/MSVC, image Docker,
   application, installateur, puis publie la Release.

## 1. Sur le PC Windows
1. Téléchargez `MeshGPU-Setup.exe` (ou `MeshGPU.exe` + `ggml-meshllm.dll`) depuis la Release.
2. Lancez MeshGPU : onglet **Prérequis** → WSL2, Docker Desktop, `nvidia-smi` dans un conteneur.
   Suivez les liens d'installation proposés en cas de manque.

## 2. Déployer l'exécuteur sur VOTRE nœud (aucune installation manuelle)
Le PC doit être propriétaire du nœud dans mesh-llm (owner-control).
```
MeshGPU.exe deploy-node --endpoint <id du nœud> ^
  --bundle-url <URL de meshgpu-node-executor-linux-cuda12.tar.gz> ^
  --sha256 <contenu du .sha256> --token <secret de 16+ caractères>
```
`--dry-run` affiche la configuration sans l'appliquer. Validez l'éventuelle approbation de plugin.
Relevez l'empreinte affichée par le tunnel du nœud (`[tunnel] serve … empreinte=…`, visible dans
`~/.meshgpu/node-*/tunnel.log`) : c'est le **pin**.

## 3. Configurer et démarrer
Onglet **Configuration** : fichier GGUF, appareils `CUDA0,MeshLLM0`, couches / `--tensor-split`,
mode **e-GPU**, adresse `ip:7443` du nœud, pin, jeton. **Démarrer**.
Le mode « DIAGNOSTIC LOCAL » (rouge) calcule sur le PC : ce n'est pas l'e-GPU.
Si le nœud est injoignable, le moteur s'arrête avec `FATAL … no local fallback`.

## 4. LM Studio
Onglet **LM Studio** → « Configurer le plugin OpenAI » ou, dans LM Studio, plugin
*OpenAI-compatible endpoint* : URL `http://127.0.0.1:8080/v1`, clé quelconque. Envoyez « Bonjour ».

## 5. Tests d'acceptation
- Sur le nœud : `bash run-node.sh` (lecture seule), laissez tourner.
- Sur le PC : `powershell -ExecutionPolicy Bypass -File tests\run-pc.ps1 -ModelDir D:\Modeles -Model gros.gguf -NodeAddr ip:7443 -Pin <pin> -Token <jeton> [-NodeSsh user@ip]`
- Renvoyez `resultats-tests.zip` et `resultats-noeud.zip`.

## Ce qui est prouvé et ce qui ne l'est pas
- Vérifié par la CI : compilation Linux CUDA et Windows MSVC, exports/dépendances DLL, tests Go
  (tunnel, cache, sérialisation, déploiement), `--list-devices` en mode diagnostic local.
- Vérifié par l'auteur sous Linux sans GPU : MeshLLM0 via tunnel vers un exécuteur ggml-rpc (CPU),
  cache de poids (≈40 MiB puis ≈1 MiB), échec franc nœud absent.
- **Non prouvé tant que vous n'avez pas lancé §5** : VRAM du nœud, calcul CUDA du nœud, LM Studio,
  injection native, déploiement `apply-config` sur un vrai nœud.
