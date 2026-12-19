"""Étape 11 : application de démonstration.

Lancement (depuis la racine du projet) :
    streamlit run app/app.py
"""
import csv
import hashlib
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from classifieur import CONSIGNES, DOSSIER_MODELES, Classifieur, lire_image

CIBLE_TOTAL_MS = 200   # étude des besoins : >= 5 images/s de bout en bout
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
JOURNAL = Path(__file__).resolve().parent.parent / "journal" / "predictions.csv"

st.set_page_config(page_title="Tri des déchets", page_icon="♻️", layout="wide")


@st.cache_resource
def charger_classifieur():
    return Classifieur()


@st.cache_data
def images_de_test():
    """Images du test RealWaste (jamais vues pendant l'entraînement), si le dataset est présent."""
    fichier = DATA_DIR / "decoupage.csv"
    if not fichier.exists():
        return None
    d = pd.read_csv(fichier)
    d = d[(d.source == "RealWaste") & (d.split == "test")]
    return d.groupby("classe").head(5).sort_values(["classe", "chemin"])


def journaliser(ligne):
    """Besoin BF7 : une ligne par prédiction (date, modèle, classe, confiance, décision, temps)."""
    JOURNAL.parent.mkdir(exist_ok=True)
    nouveau = not JOURNAL.exists()
    with JOURNAL.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ligne))
        if nouveau:
            w.writeheader()
        w.writerow(ligne)


if not (DOSSIER_MODELES / "modele_deploiement.onnx").exists():
    st.error(f"Modèle introuvable dans {DOSSIER_MODELES}. Exécuter d'abord le notebook Deploiement_PC.ipynb (étape 10).")
    st.stop()

clf = charger_classifieur()
infos = clf.infos

st.title("♻️ Classification de déchets pour le tri automatisé")
st.caption(f"Modèle local **{infos['modele']} {infos.get('version', '')}** ({infos['moteur']}, "
           f"empreinte {infos.get('sha256', '?')[:12]}…), F1-macro sur le test RealWaste : "
           f"**{infos['F1-macro']:.3f}**, exactitude : **{infos['exactitude']:.1%}**")

with st.sidebar:
    st.header("Réglages")
    seuil = st.slider("Seuil de confiance", 0.0, 1.0, 0.60, 0.05,
                      help="En dessous de ce seuil, l'objet est envoyé au tri manuel au lieu d'être trié automatiquement.")
    exemples = images_de_test()
    sources = ["Fichier", "Webcam"] + (["Image du test RealWaste"] if exemples is not None else [])
    source = st.radio("Source de l'image", sources)
    st.divider()
    st.markdown(f"**Cibles de l'étude des besoins**\n\n"
                f"- inférence p95 ≤ 100 ms\n- chaîne complète ≤ {CIBLE_TOTAL_MS} ms (≥ 5 images/s)\n"
                f"- F1-macro ≥ 0,80\n\n"
                f"Mesures de l'étape 10 sur ce PC : inférence p95 = {infos['p95 inférence (ms)']:.1f} ms, "
                f"chaîne complète p95 = {infos['p95 chaîne complète (ms)']:.1f} ms")

octets, legende = None, None
if source == "Fichier":
    fichier = st.file_uploader("Photo d'un déchet (un seul objet, vu du dessus)", type=["jpg", "jpeg", "png"])
    if fichier is not None:
        octets, legende = fichier.getvalue(), fichier.name
elif source == "Webcam":
    photo = st.camera_input("Prendre une photo du déchet")
    if photo is not None:
        octets, legende = photo.getvalue(), "photo webcam"
else:
    chemin = st.selectbox("Image", exemples.chemin, format_func=lambda c: c.split("/", 1)[1])
    octets, legende = (DATA_DIR / chemin).read_bytes(), f"vraie classe : {exemples.set_index('chemin').classe[chemin]}"

if octets is None:
    st.info("Choisir une image dans le menu de gauche.")
    st.stop()

try:
    t0 = time.perf_counter()
    img = lire_image(octets)
    lecture_ms = (time.perf_counter() - t0) * 1000
    res = clf.predire(img)
except ValueError as erreur:
    st.error(f"Image refusée : {erreur}")
    st.stop()
total_ms = lecture_ms + res["pretraitement_ms"] + res["inference_ms"]
classe, proba = res["classes"][0], float(res["probas"][0])
automatique = proba >= seuil

# Streamlit relance le script à chaque action (ex. déplacer le curseur) : on ne journalise qu'une fois par image
empreinte = hashlib.sha256(octets).hexdigest()[:16]
if st.session_state.get("derniere_image") != empreinte:
    st.session_state["derniere_image"] = empreinte
    journaliser({"date": datetime.now().isoformat(timespec="seconds"), "source": source, "image": empreinte,
                 "modele": f"{infos['modele']} {infos.get('version', '')}", "classe": classe,
                 "confiance": round(proba, 4), "seuil": seuil,
                 "decision": "tri automatique" if automatique else "tri manuel",
                 "total_ms": round(total_ms, 1)})

gauche, droite = st.columns(2)
gauche.image(img, caption=legende, width="stretch")

with droite:
    nom, consigne = CONSIGNES.get(classe, (classe, "?"))
    if automatique:
        st.success(f"### {nom}\nConfiance : **{proba:.0%}**\n\n➡️ **{consigne}**")
    else:
        st.warning(f"### Incertain : {nom} ?\nConfiance : **{proba:.0%}** (seuil : {seuil:.0%})\n\n"
                   f"➡️ **Orienter vers le tri manuel**")

    st.markdown("**Les 3 classes les plus probables**")
    top3 = pd.DataFrame({"classe": [CONSIGNES.get(c, (c,))[0] for c in res["classes"][:3]],
                         "probabilité": [float(p) for p in res["probas"][:3]]})
    st.dataframe(top3, hide_index=True, width="stretch",
                 column_config={"probabilité": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})

    st.markdown("**Temps de calcul (CPU)**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lecture", f"{lecture_ms:.1f} ms")
    c2.metric("Prétraitement", f"{res['pretraitement_ms']:.1f} ms")
    c3.metric("Inférence", f"{res['inference_ms']:.1f} ms")
    c4.metric("Total", f"{total_ms:.1f} ms")
    if total_ms <= CIBLE_TOTAL_MS:
        st.caption(f"✅ Dans la cible de {CIBLE_TOTAL_MS} ms par objet ({1000 / total_ms:.0f} images/s possibles).")
    else:
        st.caption(f"⚠️ Au-delà de la cible de {CIBLE_TOTAL_MS} ms par objet.")

if JOURNAL.exists():
    with st.expander("Journal des prédictions (10 dernières)"):
        st.dataframe(pd.read_csv(JOURNAL).tail(10).iloc[::-1], hide_index=True, width="stretch")
        st.caption(f"Fichier complet : {JOURNAL.relative_to(JOURNAL.parent.parent)}")
