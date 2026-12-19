# ClassDech : classification de déchets pour le tri automatisé

**Sujet 9 :** comparaison d'architectures légères et évaluation des contraintes temps réel.

Projet réalisé pour deux matières : **Vision par ordinateur** et **Développement d'application intelligente**.

## Contenu du dépôt

| Fichier | Contenu | Où l'exécuter |
|---|---|---|
| `Classification_dechets.ipynb` | Notebook principal, étapes 0 à 12 : exploration, nettoyage, prétraitement, segmentation, protocole, méthode classique, architectures légères, notre CNN, écart labo / réel, synthèse du déploiement, analyse critique | Google Colab (GPU T4 pour les étapes 7 à 9) |
| `Deploiement_PC.ipynb` | Étape 10 : latence sur le CPU du PC, export ONNX, quantification INT8, vérification, choix du modèle | PC de déploiement (CPU) |
| `app/` | Étape 11 : application de démonstration Streamlit (`classifieur.py` = couche service, `app.py` = interface) | PC de déploiement |
| `modeles/modele_deploiement.onnx` + `.json` | Modèle choisi à l'étape 10 et son manifeste (version, empreinte SHA-256, scores, temps mesurés) | utilisé par l'application |
| `docs/Etude_des_besoins.docx` | Étude des besoins : acteurs, besoins fonctionnels et non fonctionnels, scénario temps réel | |
| `docs/Rapport_Vision_par_ordinateur.docx` / `.pdf` | Rapport de Vision par ordinateur : exploration, prétraitement, segmentation, descripteurs, CNN, écart labo / réel | |
| `docs/Rapport_Developpement_application_intelligente.docx` / `.pdf` | Rapport de Développement d'application intelligente : besoins, protocole, entraînement, déploiement ONNX, application | |
| `docs/Presentation_Vision_par_ordinateur.pptx` / `.pdf` | Présentation de soutenance de Vision par ordinateur (15 diapositives, notes de l'orateur incluses) | |
| `docs/Presentation_Developpement_application_intelligente.pptx` / `.pdf` | Présentation de soutenance de Développement d'application intelligente (18 diapositives, notes de l'orateur incluses) | |
| `Etapes_du_projet.txt` | Plan et avancement du projet | |

## Lancer l'application de démonstration

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

L'application s'ouvre dans le navigateur. On choisit une photo (fichier, webcam, ou une image du test RealWaste si le dossier `data/` est présent) ; elle affiche la classe prédite, la consigne de tri, la confiance, les 3 classes les plus probables et le temps de calcul. En dessous du seuil de confiance réglable, l'objet est orienté vers le tri manuel.

## Datasets

Les images ne sont pas versionnées (trop lourdes). Sur Colab, la première cellule du notebook principal les télécharge automatiquement. Sur un PC, il faut les placer ainsi :

```
data/
├── RealWaste/                 # 9 classes, 4 752 images (conditions réelles)
│   ├── Cardboard/
│   ├── Food Organics/
│   └── ...
└── TrashNet/
    └── dataset-resized/       # 6 classes, 2 527 images (laboratoire)
        ├── cardboard/
        └── ...
```

- **RealWaste** : UCI Machine Learning Repository (dataset « RealWaste »)
- **TrashNet** : `dataset-resized.zip` du dépôt GitHub `garythung/trashnet`

Après nettoyage (étape 2) : 7 273 images (RealWaste 4 750, TrashNet 2 523).

## Modèles entraînés

Les modèles entraînés à l'étape 7 à 9 (fichiers `.pt`) sont enregistrés dans Google Drive (`MyDrive/ClassDech/modeles/`) et ne sont pas versionnés. Pour exécuter `Deploiement_PC.ipynb`, copier dans `modeles/` : `7_EfficientNet-B0.pt`, `7_MobileNetV3-Large.pt`, `7_MobileNetV3-Small.pt` et `8_Notre CNN.pt`.

## Environnement

- Colab : Python 3.13, PyTorch 2.14 (GPU T4), torchvision, OpenCV, scikit-learn, pandas, seaborn.
- PC : Python 3.11, PyTorch (CPU), ONNX, ONNX Runtime, Streamlit.
