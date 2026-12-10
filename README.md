# ClassDech : classification de déchets pour le tri automatisé

**Sujet 9 :** comparaison d'architectures légères et évaluation des contraintes temps réel.

Projet réalisé pour deux matières : **Vision par ordinateur** et **Développement d'application intelligente**.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `Classification_dechets.ipynb` | Notebook principal (code, résultats, explications) |
| `docs/Etude_des_besoins.docx` | Étude des besoins : acteurs, besoins fonctionnels et non fonctionnels, scénario temps réel |

## Datasets

Les images ne sont pas versionnées (trop lourdes). Pour exécuter le notebook, il faut les placer ainsi :

```
data/
├── RealWaste/                 # 9 classes, 4 752 images (conditions réelles)
│   ├── Cardboard/
│   ├── Food Organics/
│   └── ...
└── TrashNet/
    └── dataset-resized/       # 6 classes, 2 524 images (laboratoire)
        ├── cardboard/
        └── ...
```

- **RealWaste** : UCI Machine Learning Repository (dataset « RealWaste »)
- **TrashNet** : `dataset-resized.zip` du dépôt GitHub `garythung/trashnet`

Nettoyage appliqué à TrashNet : suppression de 3 images en double rangées dans deux classes différentes (`metal/metal91.jpg`, `glass/glass176.jpg`, `plastic/plastic332.jpg`).

## Environnement

Python 3.11, PyTorch (CPU), torchvision, pandas, matplotlib, seaborn, Pillow.
