"""Chargement du modèle de déploiement (ONNX) et prédiction sur une image.

Le modèle et ses informations sont produits par le notebook Deploiement_PC.ipynb (étape 10) :
modeles/modele_deploiement.onnx et modeles/modele_deploiement.json.
"""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

TAILLE_MIN = 64   # en dessous, l'objet n'est pas reconnaissable
DOSSIER_MODELES = Path(os.environ.get("CLASSDECHET_MODELES", Path(__file__).resolve().parent.parent / "modeles"))

# Nom en français et consigne de tri pour chaque classe de RealWaste
CONSIGNES = {
    "Cardboard": ("Carton", "Bac de recyclage papier / carton"),
    "Food Organics": ("Déchets alimentaires", "Biodéchets / compost"),
    "Glass": ("Verre", "Conteneur à verre"),
    "Metal": ("Métal", "Bac de recyclage des emballages"),
    "Miscellaneous Trash": ("Déchets divers", "Ordures ménagères résiduelles"),
    "Paper": ("Papier", "Bac de recyclage papier / carton"),
    "Plastic": ("Plastique", "Bac de recyclage des emballages"),
    "Textile Trash": ("Textile", "Point de collecte des textiles"),
    "Vegetation": ("Végétaux", "Déchets verts / compost"),
}


def lire_image(octets):
    """Octets d'un fichier image (JPEG, PNG...) -> tableau RGB."""
    img = cv2.imdecode(np.frombuffer(octets, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Image illisible")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class Classifieur:
    def __init__(self, dossier=DOSSIER_MODELES):
        dossier = Path(dossier)
        self.infos = json.loads((dossier / "modele_deploiement.json").read_text(encoding="utf-8"))
        self.classes = self.infos["classes"]
        self.taille = self.infos["taille"]
        self.moyenne = np.array(self.infos["moyenne"], np.float32)
        self.ecart = np.array(self.infos["ecart_type"], np.float32)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(dossier / "modele_deploiement.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.predire(np.zeros((self.taille, self.taille, 3), np.uint8))   # échauffement

    def pretraiter(self, img_rgb):
        """Même prétraitement que pendant l'entraînement : étirement 224 x 224 (INTER_AREA) + normalisation ImageNet."""
        img = cv2.resize(img_rgb, (self.taille, self.taille), interpolation=cv2.INTER_AREA)
        x = (img.astype(np.float32) / 255 - self.moyenne) / self.ecart
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None])

    def verifier(self, img_rgb):
        """Un modèle répond toujours, même à une entrée absurde : on vérifie l'image avant de prédire."""
        if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
            raise ValueError("L'image doit être en couleur (3 canaux).")
        if min(img_rgb.shape[:2]) < TAILLE_MIN:
            raise ValueError(f"Image trop petite ({img_rgb.shape[1]} x {img_rgb.shape[0]} pixels, minimum {TAILLE_MIN}).")

    def predire(self, img_rgb):
        """Classes triées par probabilité décroissante, avec les temps de calcul."""
        self.verifier(img_rgb)
        t0 = time.perf_counter()
        x = self.pretraiter(img_rgb)
        t1 = time.perf_counter()
        scores = self.session.run(None, {"image": x})[0][0]
        t2 = time.perf_counter()
        probas = np.exp(scores - scores.max())
        probas /= probas.sum()
        ordre = np.argsort(probas)[::-1]
        return {"classes": [self.classes[i] for i in ordre], "probas": probas[ordre],
                "pretraitement_ms": (t1 - t0) * 1000, "inference_ms": (t2 - t1) * 1000}
