# ClassDech : classification de déchets pour le tri automatisé

**Sujet 9 :** comparaison d'architectures légères et évaluation des contraintes temps réel.

Projet réalisé pour deux matières : **Vision par ordinateur** et **Développement d'application intelligente**.

## Contenu du dépôt

| Fichier | Contenu | Où l'exécuter |
|---|---|---|
| `Classification_dechets.ipynb` | Notebook principal, étapes 0 à 12 : exploration, nettoyage, prétraitement, segmentation, protocole, méthode classique, architectures légères, notre CNN, écart labo / réel, synthèse du déploiement, analyse critique | Google Colab (GPU T4 pour les étapes 7 à 9) |
| `Deploiement_PC.ipynb` | Étape 10 : latence sur le CPU du PC, export ONNX, quantification INT8, vérification, choix du modèle | PC de déploiement (CPU) |
| `app/` | Étape 11 : application de démonstration Streamlit (`classifieur.py` = couche service, `app.py` = interface) | PC de déploiement |
| `modeles/` | Tous les modèles entraînés (PyTorch et ONNX) ; `modele_deploiement.onnx` + `.json` = modèle choisi à l'étape 10 et son manifeste | utilisé par l'application |
| `data/` | Instructions et script de téléchargement des images, liste propre et découpage figé (CSV) | |
| `requirements.txt` | Bibliothèques Python de tout le projet | |
| `docs/Etude_des_besoins.docx` | Étude des besoins : acteurs, besoins fonctionnels et non fonctionnels, scénario temps réel | |
| `docs/Rapport_Vision_par_ordinateur.pdf` | Rapport de Vision par ordinateur : exploration, prétraitement, segmentation, descripteurs, CNN, écart labo / réel | |
| `docs/Rapport_Developpement_application_intelligente.pdf` | Rapport de Développement d'application intelligente : besoins, protocole, entraînement, déploiement ONNX, application | |
| `docs/Presentation_Vision_par_ordinateur.pptx` | Présentation de soutenance de Vision par ordinateur (15 diapositives, notes de l'orateur incluses) | |
| `docs/Presentation_Developpement_application_intelligente.pptx` | Présentation de soutenance de Développement d'application intelligente (18 diapositives, notes de l'orateur incluses) | |

## Lancer l'application de démonstration

```bash
pip install -r app/requirements.txt
streamlit run app/app.py
```

L'application s'ouvre dans le navigateur. On choisit une photo (fichier, webcam, ou une image du test RealWaste si le dossier `data/` est présent) ; elle affiche la classe prédite, la consigne de tri, la confiance, les 3 classes les plus probables et le temps de calcul. En dessous du seuil de confiance réglable, l'objet est orienté vers le tri manuel.

## Reprendre le projet sur un autre PC

```bash
git clone https://github.com/matrix049/ClassDech.git
cd ClassDech
pip install -r requirements.txt
python data/telecharger_donnees.py
```

Le dépôt contient tout le reste : notebooks exécutés, modèles entraînés, découpage figé des données, application et documents. Avec une carte graphique NVIDIA, installer d'abord la version CUDA de PyTorch (https://pytorch.org) pour entraîner les réseaux sur le PC plutôt que sur Colab.

## Jeux de données

Les images (environ 800 Mo) ne sont pas versionnées : elles sont trop lourdes pour Git. Le script `data/telecharger_donnees.py` les télécharge depuis leurs sources officielles ; les liens et l'organisation des dossiers sont décrits dans [`data/LISEZMOI.md`](data/LISEZMOI.md). Sur Colab, la première cellule du notebook principal fait la même chose.

- **RealWaste** : https://archive.ics.uci.edu/dataset/908/realwaste (9 classes, 4 752 images, centre de tri)
- **TrashNet** : https://github.com/garythung/trashnet (6 classes, 2 527 images, laboratoire)

Les fichiers `data/dataset_propre.csv` (7 273 images retenues après nettoyage), `data/decoupage.csv` (découpage figé, graine 42) et `data/boites_objets.csv` (segmentation) sont versionnés : le découpage est le même sur tous les PC.

## Modèles entraînés

Tous les modèles sont dans `modeles/` :

| Fichier | Contenu |
|---|---|
| `7_EfficientNet-B0.pt`, `7_MobileNetV3-Large.pt`, `7_MobileNetV3-Small.pt` | Réseaux pré-entraînés affinés à l'étape 7 (poids PyTorch) |
| `8_Notre CNN.pt` | Notre CNN de l'étape 8 |
| `onnx/` | Versions ONNX FP32 et INT8 produites à l'étape 10 |
| `modele_deploiement.onnx` + `.json` | Modèle choisi et son manifeste, utilisés par l'application |

Une copie des poids `.pt` est aussi dans Google Drive (`MyDrive/ClassDech/modeles/`), où Colab les recharge sans ré-entraîner.

## Environnement

- Colab : Python 3.13, PyTorch 2.14 (GPU T4), torchvision, OpenCV, scikit-learn, pandas, seaborn.
- PC : Python 3.11, PyTorch (CPU), ONNX, ONNX Runtime, Streamlit.
