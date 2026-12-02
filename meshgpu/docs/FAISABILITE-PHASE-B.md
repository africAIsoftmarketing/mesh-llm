# Étude de faisabilité — Phase B : exécuter le bloc de couches de MeshLLM0 sur un nœud mesh-llm

*Analyse menée avant l'écriture du mode distant, à partir du code source de mesh-llm **v0.80.0**
(commit `3cde80dd6db2`, 24/11/2026) et de tests réels avec le binaire officiel v0.80.0.*

## 1. Ce que dit le code de mesh-llm (faits vérifiés)

| Point | Constat | Source |
|---|---|---|
| Protocole d'étage | ALPN `skippy-stage/2`, **génération 17** (`STAGE_PROTOCOL_GENERATION = 17`), fonctionnalité obligatoire `stage-generation-17`. Les générations mélangées **échouent fermé** (`BadGeneration`). | `skippy/crates/skippy-protocol/src/validation.rs` |
| Statut officiel | « Internal, generation-gated stage traffic… *not a backwards-compatible public network API* ». | `skippy/docs/ARCHITECTURE.md` |
| Rythme de rupture | Génération 2 → 7 → 9 → 17 : quatre ruptures documentées ; chaque chargement porte un descripteur d'admission canonique (package, plan, tenseurs résidents, profils, contrat d'exécution, état KV). | `skippy/docs/DATA_FLOW.md`, `proto/stage.proto` |
| Qui peut ouvrir un étage | `LoadStage` est accepté de **tout pair authentifié admis dans le maillage**, à condition que `coordinator_id` = identité QUIC du demandeur (`stage_load_requester_matches`). Un client externe *peut* donc se déclarer coordinateur. | `mesh-llm-host-runtime/src/mesh/stage_proto.rs` l.410-495, `stage_artifacts.rs` l.343-415 |
| Moteur d'étage | llama.cpp **patché** (41 patchs, base `8954f194`) piloté par une ABI C « version 0 expérimentale ». Ce n'est **pas** b12600 et ce n'est pas l'API ggml. | `skippy/llama_cpp/upstream.txt`, `patches/` |
| Flux d'activations | Étage *k* → étage *k+1* (jamais de retour à l'amont) ; seule la prédiction revient directement à l'étage 0. Un étage intermédiaire qui doit **rendre** son activation à l'appelant n'existe pas : il faut que le PC joue aussi le rôle d'étage aval. | `DATA_FLOW.md` (Generation 7+) |
| Source des poids | `package_ref` = paquet de couches Hugging Face (`hf://repo@rev`) ou chemin local *sur le nœud* ; `LoadLocalStage` impose `local_source_required`. Le transfert pair-à-pair (`artifact-transfer`) est **désactivé par défaut** (`MESH_LLM_ARTIFACT_TRANSFER` non défini ⇒ `Disabled`) et ne porte que des paquets distribuables. | `models/artifact_transfer.rs` l.58-74, `skippy-api/src/package/acquisition.rs` |
| Contrôle propriétaire | `mesh-llm-control/1` : get/apply-config, load/unload/ensure/drain-model, kv-cache. `apply-config` peut ajouter un plugin `command` **à condition** de déclarer explicitement l'approbation (`plugin_command_approvals`). Aucune commande n'installe un binaire. | `proto/node.proto` l.832-853, `owner_control/plugin_command_approval.rs` |
| Pas de rpc-server | « Do not reintroduce an external llama-server / rpc-server runtime lane » : un nœud standard n'expose aucun serveur RPC ggml. | `skippy/AGENTS.md` l.77, `mesh/AGENTS.md` l.50 |

Tests réels effectués (binaire officiel aarch64, voir `RAPPORT-TESTS.md` §5) : un nœud standard
servant un GGUF local et un **client** `mesh-llm client --join` dans un maillage **privé**
(`publication_state: private`), lecture de `/api/status` (pairs, RTT, VRAM), requête OpenAI
via le proxy du client.

## 2. Réponses aux questions ouvertes

### 2.1 Un client externe peut-il ouvrir un étage `skippy-stage/2` ?
**Techniquement oui, pratiquement non à ce jour.** L'autorisation le permet (tout pair admis peut
se déclarer coordinateur), mais il faudrait que le PC :
1. soit un pair iroh/QUIC complet du maillage (identité, gossip, admission) ;
2. parle la génération 17 exacte (trames protobuf, descripteurs d'admission, codecs d'activation
   `f32`/`fp8`, fenêtres de vérification, `DiscardStaleWindows`, crédits) ;
3. expose **lui-même** un point d'entrée d'étage aval pour récupérer l'activation de sortie
   (le protocole ne renvoie pas l'activation à l'amont) ;
4. fournisse au nœud un paquet de couches au format package-v2 (`hf://…@rev` ou fichier local *sur le nœud*) ;
5. traduise les tenseurs du graphe ggml b12600 vers le contrat d'exécution du llama.cpp patché de Skippy.

Coût d'entretien : chaque génération (4 ruptures connues) casse le client ; le moteur côté nœud n'est
pas b12600, donc l'équivalence numérique et les noms de tenseurs doivent être revalidés à chaque version.
**Estimation : 6 à 10 semaines pour une première version, puis un suivi à chaque release mesh-llm.**

### 2.2 Options pour exécuter le bloc sur le nœud

| Option | Ce qu'il faut | Intervention nœud | Coût | Statut |
|---|---|---|---|---|
| **O1. Client skippy-stage/2 natif** (embarquer `skippy-protocol`, `mesh-llm-transport` en Rust dans le conteneur) | items 1–5 ci-dessus | aucune | élevé, fragile (gen 17) | étudiée, non codée |
| **O2. Contribution amont** : un « stage externe » officiel dans Skippy (activation entrante → activation sortante rendue à l'appelant, KV résident, poids par hash) | PR mesh-llm | aucune une fois publiée | moyen, dépend de l'amont | à proposer |
| **O3. Worker d'étage ggml poussé par `owner-control`** : plugin dont la `command` lance `ggml-rpc-server` (même commit b12600) derrière le tunnel chiffré MeshGPU | identité propriétaire signée sur vos nœuds ; binaire présent sur le nœud | **pas de manipulation manuelle**, mais un exécutable doit exister sur le nœud (aucune commande d'installation dans `mesh-llm-control/1`) | faible | **transport et calcul prouvés**, poussée owner-control **non prouvée** |
| **O4. Worker d'étage lancé à la main** (`docker run … meshgpu worker`) | un conteneur sur le nœud | oui (contraire au critère 5) | faible | prouvé (localement) |

**Choix pour cette livraison : architecture O3/O4 côté transport** (c'est ce qui est codé et prouvé),
avec l'interface `MESHLLM_ENDPOINT` du backend volontairement indépendante du transport : un futur
client O1/O2 remplacera le worker sans toucher au moteur ni à l'application.

### 2.3 Servir un GGUF privé qui n'existe que sur le PC
- **Voie retenue (prouvée)** : le backend envoie au worker les tenseurs de *son* bloc (pas le modèle entier),
  une seule fois : le worker les garde en cache par empreinte (FNV-1a 64 bits, dossier `~/.cache/llama.cpp/rpc`).
  Mesuré : 1er lancement 39,96 Mio envoyés, 2e lancement **1,18 Mio** (activations + graphe) après le correctif
  `patches/0001` qui abaisse le seuil de mise en cache de 10 Mio à 256 Kio. Rien n'est publié, tout passe par
  le tunnel TLS 1.3.
- **Voie mesh-llm native** : impossible sans intervention — `artifact-transfer` est désactivé par défaut côté nœud
  et ne transporte que des paquets `hf://`. Alternative : publier le paquet dans un dépôt HF **privé**
  (contraire à l'exigence de souveraineté si HF est exclu) ou copier le fichier sur le nœud et utiliser
  `source_policy = "local-required"` (intervention).

### 2.4 Fidélité du KV
Avec la voie prouvée, le KV des couches de MeshLLM0 est **alloué dans la mémoire du worker** (buffers
distants) et toutes les opérations de llama.cpp (positions, séquences parallèles, `seq_rm`, décalage de
contexte via le graphe K-shift) s'exécutent sur ce KV distant exactement comme sur un GPU local. Résultats
(`RAPPORT-TESTS.md` §4) : requêtes parallèles (`-np 2`), réutilisation de préfixe et décalage de contexte
**bit-à-bit identiques** entre MeshLLM0 local et MeshLLM0 distant. Le décodage spéculatif n'a pas été testé.
Avec O1, il faudrait au contraire reconstruire ces opérations dans le vocabulaire Skippy (fenêtres de
vérification, rollback) : c'est le principal risque de fidélité de cette option.

## 3. Prochaines étapes
1. Ouvrir une discussion amont (O2) avec un prototype d'« étage externe » fondé sur ce dépôt.
2. Tester O3 sur vos nœuds : identité propriétaire, `apply-config` avec `plugin_command_approvals`.
3. Si O1 est maintenu : client Rust minimal (`skippy-protocol` + `mesh-llm-transport`) qui ouvre un étage
   « dernier bloc » (cas sans retour d'activation : le nœud rend la prédiction à l'étage 0 = le PC).
