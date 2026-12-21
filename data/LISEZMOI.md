# Données du projet

Les images (environ 800 Mo) ne sont pas dans le dépôt Git : elles sont trop lourdes. On les télécharge depuis leurs sources officielles.

## Téléchargement

**Le plus simple :** depuis la racine du projet,

```bash
python data/telecharger_donnees.py
```

Le script télécharge les deux jeux de données, les décompresse et les range au bon endroit. Un jeu de données déjà présent est ignoré.

**À la main**, si on préfère :

| Jeu de données | Page officielle | Lien direct | À placer dans |
|---|---|---|---|
| **RealWaste** (centre de tri, 9 classes, 4 752 images, environ 650 Mo) | https://archive.ics.uci.edu/dataset/908/realwaste | https://archive.ics.uci.edu/static/public/908/realwaste.zip | `data/RealWaste/` |
| **TrashNet** (laboratoire, 6 classes, 2 527 images, environ 45 Mo) | https://github.com/garythung/trashnet | https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip | `data/TrashNet/dataset-resized/` |

Si une archive contient elle-même un autre ZIP, le décompresser aussi, puis placer les dossiers de classes exactement comme ci-dessous.

## Organisation attendue

```
data/
├── RealWaste/
│   ├── Cardboard/
│   ├── Food Organics/
│   ├── Glass/
│   ├── Metal/
│   ├── Miscellaneous Trash/
│   ├── Paper/
│   ├── Plastic/
│   ├── Textile Trash/
│   └── Vegetation/
├── TrashNet/
│   └── dataset-resized/
│       ├── cardboard/
│       ├── glass/
│       ├── metal/
│       ├── paper/
│       ├── plastic/
│       └── trash/
├── dataset_propre.csv      (dans le dépôt)
├── decoupage.csv           (dans le dépôt)
├── boites_objets.csv       (dans le dépôt)
└── pretraite/              (recréé par le notebook)
```

## Fichiers déjà fournis dans le dépôt

| Fichier | Contenu | Produit par |
|---|---|---|
| `dataset_propre.csv` | Les 7 273 images retenues après nettoyage (doublons écartés) | Étape 2 |
| `decoupage.csv` | Découpage figé entraînement / validation / test (graine 42) | Étape 5 |
| `boites_objets.csv` | Boîtes englobantes de la segmentation | Étape 4 |

Ces fichiers sont versionnés pour que **le découpage soit exactement le même sur tous les PC** : les scores restent comparables à ceux des rapports.

Le dossier `pretraite/nlmeans_224/` (images débruitées par NL-means, environ 120 Mo) n'est pas fourni : l'étape 3 du notebook le recrée.
