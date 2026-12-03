# Boxing pose — création de dataset et entraînement

Outils pour construire un jeu de données annoté et entraîner le réseau temporel
qui classe, à partir de poses RTMPose, quatre issues exclusives pour un coup
porté entre deux boxeurs :

| Catégorie | Signification |
|---|---|
| `aucun` | Aucun impact : déplacement, feinte, coup manqué |
| `tete` | Le gant atteint directement la tête |
| `corps` | Le gant atteint directement le buste |
| `garde` | Le coup est arrêté par les gants ou les bras |

Le dépôt ne contient **ni vidéos, ni archives de poses, ni annotations, ni
modèles entraînés**. Il n'y a donc pas de poids ni de données d'exemple : le
réseau doit être entraîné sur vos propres séances annotées.

## Chaîne de travail

```text
Vidéo
  → extract   : détection, suivi des identités, poses → archive .npz
  → annotate  : annotation image par image des contacts → annotations.csv
  → train     : fenêtres de 32 images, réseau TCN causal → checkpoint .pt
```

## Contenu

```text
boxing_pose/
  cli.py              point d'entrée : extract, annotate, train
  extract.py          extraction des poses depuis une vidéo ou une webcam
  pose.py             modèle RTMPose/YOLOX via rtmlib, dessin des squelettes
  tracking.py         suivi des identités entre images
  fighters.py         sélection offline de deux boxeurs de référence
  fighter_selection.py interface de clic pour choisir les boxeurs et le ring
  appearance.py       signature visuelle (casque, maillot) pour retrouver les identités
  annotate.py         outil d'annotation image par image
  labels.py           catégories et conversion des étiquettes
  features.py         caractéristiques de pose, partagées par l'entraînement
  dataset.py          lecture des annotations, découpage train/validation
  model.py            réseau TCN causal et chargement des checkpoints
  train.py            boucle d'entraînement et métriques
tests/                tests de suivi, de sélection des boxeurs et d'apprentissage
docs/ANNOTATION.md    guide d'annotation (catégories, touches, format du CSV)
pyproject.toml        dépendances et point d'entrée `boxing-pose`
requirements-tested.txt versions testées (contraintes optionnelles)
```

## Installation

Python **3.10 ou plus récent**, 3.12 recommandé.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
boxing-pose --help
```

Pour reproduire les versions testées, ajouter `-c requirements-tested.txt`.
L'extraction utilise ONNX Runtime sur CPU. L'entraînement utilise PyTorch :
`--device mps` sur un Mac compatible, `--device cuda` avec une installation CUDA.

Au premier lancement d'`extract`, rtmlib télécharge les poids officiels de
détection et de pose dans `models/rtmlib` (modifiable avec `--cache-dir`) ; une
connexion Internet est nécessaire. Les options `--pose-model` et
`--detector-model` acceptent des fichiers ONNX locaux compatibles, avec les
dimensions `--pose-size` et `--detector-size` correspondantes.

Les dossiers `data/`, `outputs/` et `models/` sont créés localement et ignorés
par Git.

## 1. Extraire les poses

```bash
boxing-pose extract --video data/seance01.mp4 --output data/seance01.npz \
  --preview outputs/seance01_poses.mp4 --show
```

`Q` ferme l'aperçu et sauvegarde les poses. Options utiles : `--arms-only`
(affichage des bras seulement), `--max-frames 300` (essai rapide), `--mode
lightweight` (modèle plus léger), `--camera 0` (webcam).

L'archive `.npz` contient `keypoints[T,N,17,2]`, `scores[T,N,17]`,
`timestamps[T]`, `track_ids[N]`, `fps`, `frame_size` et `schema_version=1`.
Un score nul signale une observation absente. Un fichier `.json` conserve la
provenance de l'extraction.

Utiliser des vidéos à cadence constante ; convertir les vidéos à cadence
variable avant l'extraction. `--fps` corrige une cadence erronée dans les
métadonnées sans rééchantillonner la vidéo.

**Vérifier les identifiants dans la vidéo d'aperçu.** Les croisements, occlusions
et sorties de cadre peuvent échanger deux pistes. Pour une séance enregistrée,
`--fighter-reference SECONDES` active un suivi hors ligne de deux boxeurs
sélectionnés ; répéter l'option avec des images claires sous différents angles :

```bash
boxing-pose extract --video data/seance01.mp4 --output data/seance01_ab.npz \
  --preview outputs/seance01_ab.mp4 --fighter-reference 6 --fighter-reference 12
```

Sur chaque image de référence, cliquer d'abord le boxeur A puis le boxeur B,
puis appuyer sur Entrée. L'archive utilise alors l'identifiant 0 pour A et 1
pour B. Avec une caméra fixe, `--select-ring` permet de cliquer les quatre coins
du ring dans l'ordre du contour.

## 2. Annoter les coups et les non-coups

Extraire au moins deux séances distinctes, puis :

```bash
boxing-pose annotate --video data/seance01.mp4 --poses data/seance01.npz \
  --output data/annotations.csv --group seance01 --fighters 0 1
```

Commandes : **A/D** image précédente/suivante, **J/L** ±10 images, **0** aucun,
**1** tête, **2** corps, **3** garde, **X** ignorer, **Q** quitter. Les étiquettes
sont enregistrées immédiatement sous forme de noms dans le CSV. Répéter avec
`--fighters 1 0` pour l'autre direction, puis pour la deuxième séance avec le
même fichier CSV. Les identifiants doivent être ceux observés dans les poses.

Le [guide d'annotation](docs/ANNOTATION.md) détaille les définitions, les
contacts ambigus et le format des colonnes. `poses_path` est relatif au fichier
CSV. `group` identifie la séance d'origine : donner le même groupe à tous ses
extraits et angles de caméra.

## 3. Entraîner le réseau

```bash
boxing-pose train --annotations data/annotations.csv --val-groups seance02 \
  --epochs 30 --output models/contact.pt
```

Les groupes listés dans `--val-groups` servent uniquement à la validation ; les
autres servent à l'entraînement. Les deux ensembles doivent contenir les quatre
catégories. Le programme refuse qu'une même archive, ou une copie identique,
figure dans les deux ensembles. Regrouper correctement les extraits d'une même
séance reste la responsabilité de l'annotateur.

Les pondérations de classes compensent les déséquilibres. Le checkpoint retenu
est celui de plus faible perte de validation ; il contient sa configuration,
l'ordre des classes et les groupes utilisés.

## Vérifier le code

```bash
python -m pytest -q
```

Les tests utilisent des données synthétiques : ils vérifient le fonctionnement
du code (suivi, occlusions, caractéristiques temporelles, absence de fuite entre
séances, entraînement et rechargement du modèle). Ils ne valident pas la
reconnaissance de vrais coups.

## Limites

Une proximité 2D entre poignet et tête ne prouve pas un contact : la profondeur,
les gants, la garde et les occlusions restent des difficultés majeures. Les
résultats d'entraînement ne mesurent que les séances de validation fournies.
Pour évaluer le modèle, réserver d'autres séances et compter les coups manqués,
les faux coups, les doublons et les erreurs d'attribution : le F1 par fenêtre
ne mesure pas tout cela.
