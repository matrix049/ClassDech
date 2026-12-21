"""Télécharge les deux jeux de données et les range dans data/ (environ 800 Mo à télécharger).

Usage, depuis la racine du projet :
    python data/telecharger_donnees.py

Un jeu de données déjà présent n'est pas téléchargé une deuxième fois.
"""
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent

SOURCES = {
    "RealWaste": ("https://archive.ics.uci.edu/static/public/908/realwaste.zip",
                  DATA / "RealWaste", {"Cardboard", "Vegetation"}),
    "TrashNet": ("https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip",
                 DATA / "TrashNet" / "dataset-resized", {"cardboard", "trash"}),
}


def progression(blocs, taille_bloc, taille_totale):
    if taille_totale > 0:
        fait = min(blocs * taille_bloc, taille_totale)
        sys.stdout.write(f"\r  {fait / 1e6:6.0f} / {taille_totale / 1e6:.0f} Mo")
        sys.stdout.flush()


def trouver_dossier(racine, classes_attendues):
    """Cherche le dossier qui contient les sous-dossiers de classes."""
    for d in [racine, *racine.rglob("*")]:
        if d.is_dir() and "__MACOSX" not in d.parts:
            if classes_attendues <= {p.name for p in d.iterdir() if p.is_dir()}:
                return d
    return None


def main():
    for nom, (url, destination, classes) in SOURCES.items():
        if destination.is_dir():
            print(f"{nom} : déjà présent ({destination})")
            continue
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            archive = tmp / f"{nom}.zip"
            print(f"{nom} : téléchargement depuis {url}")
            urllib.request.urlretrieve(url, archive, progression)
            print()
            extrait = tmp / nom
            zipfile.ZipFile(archive).extractall(extrait)
            # certains ZIP contiennent un autre ZIP : on les décompresse aussi
            for z in list(extrait.rglob("*.zip")):
                zipfile.ZipFile(z).extractall(z.parent)
            dossier = trouver_dossier(extrait, classes)
            if dossier is None:
                sys.exit(f"{nom} : dossier des classes introuvable dans l'archive")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dossier), str(destination))
        n = sum(1 for _ in destination.rglob("*.jpg"))
        print(f"{nom} : OK, {n} images dans {destination}")


if __name__ == "__main__":
    main()
