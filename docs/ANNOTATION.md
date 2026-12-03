# Annoter les contacts tête, corps et garde

Le CSV d'annotations est créé par `boxing-pose annotate`, ou rempli à la main
avec l'en-tête ci-dessous.

Chaque ligne décrit le **dernier instant** d'une fenêtre temporelle et une
direction : l'attaquant donne le coup, le défenseur le reçoit.

| Colonne | Valeur attendue |
|---|---|
| `poses_path` | Chemin du fichier `.npz` de poses, relatif au CSV ; par exemple `seance01.npz` si les deux sont dans `data/` |
| `group` | Nom du combat ou de la séance d'origine ; tous ses extraits et angles gardent le même groupe |
| `attacker_id` | Identifiant du boxeur qui donne le coup, vérifié dans la vidéo de poses |
| `defender_id` | Identifiant du boxeur qui reçoit le coup |
| `time_s` | Instant en secondes dans cette vidéo, avec un point décimal, par exemple `12.400` |
| `label` | Une seule catégorie : `aucun`, `tete`, `corps` ou `garde` |

## Définition des catégories

| Catégorie CSV | Touche clavier | Définition |
|---|---|---|
| `aucun` | **0** | Aucun impact : déplacement, feinte, coup manqué, etc. |
| `tete` | **1** | Le gant atteint directement la tête |
| `corps` | **2** | Le gant atteint directement le buste |
| `garde` | **3** | Le coup est arrêté par les gants ou les bras de l'adversaire |

Un coup visant la tête mais bloqué est `garde`. Les catégories décrivent le
résultat observé, pas la zone visée. Pour un impact masqué ou ambigu, utiliser
**X** pour passer l'image sans créer de ligne. Ne pas le noter `aucun`.

Les touches clavier sont des raccourcis : le CSV enregistre les **noms**, jamais
les nombres. Les fichiers de l'ancien format binaire `0/1` doivent être
réannotés : leur ancienne valeur `1` ne permet pas de retrouver la zone.

## Utiliser l'outil d'annotation

Depuis la racine du projet, après extraction des poses :

```bash
boxing-pose annotate --video data/seance01.mp4 --poses data/seance01.npz \
  --output data/annotations.csv --group seance01 --fighters 0 1
```

Remplacer `0 1` par les identifiants réellement observés. **A/D** change d'une
image, **J/L** de dix images, **Q** quitte. Une nouvelle annotation au même
instant pour la même paire remplace la précédente ; les autres sont conservées.
Répéter avec `--fighters 1 0` pour annoter l'autre direction.

Annoter au moment du contact, les images où ce contact reste visible, et des
absences de contact avant/après et dans les situations difficiles. Ne pas
annoter uniquement les coups : le modèle doit aussi apprendre les non-contacts.
La première seconde environ n'a pas encore assez d'historique. Une fenêtre
avec trop peu d'articulations visibles est refusée par l'outil.

## Entraîner le modèle

Garder des combats distincts pour l'entraînement et la validation. Chaque
ensemble doit contenir les quatre catégories. Réserver d'autres combats au
test final. Les images voisines d'un même combat ne doivent pas être réparties
entre les ensembles.

```bash
boxing-pose train --annotations data/annotations.csv --val-groups seance02 \
  --epochs 30 --output models/contact.pt
```

L'entraînement affiche, à chaque époque, la perte, l'exactitude, le macro-F1,
la précision, le rappel, le F1 par catégorie et la matrice de confusion. Le
point de sauvegarde retenu est celui de plus faible perte de validation.

Ces catégories ne définissent pas un score arbitral. Les anciens modèles
binaires doivent être réentraînés ; les archives de poses COCO-17 existantes
restent utilisables.
