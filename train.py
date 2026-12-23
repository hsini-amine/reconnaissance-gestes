"""Entraînement des quatre modèles (étapes 13 et 14).

    python train.py

Participants 01 et 02 : entraînement. Participant 03 : test, jamais utilisé ici.
Aucun paramètre n'est optimisé : M4 est le modèle final, fixé à l'avance.
"""

import json
from dataclasses import asdict

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from collect_data import FICHIER_PARAMETRES
from features import PARAMETRES_HOG, construire_matrices
from preprocessing import DOSSIER_MODELES, GESTES, PARAMETRES

PARTICIPANTS_ENTRAINEMENT = (1, 2)
PARTICIPANT_TEST = 3
MODELE_FINAL = "M4"
FICHIER_FINAL = DOSSIER_MODELES / "modele_final.joblib"

# nom : (type de caractéristiques, nom du classificateur)
CONFIGURATIONS = {
    "M1": ("pixels", "k-NN"),
    "M2": ("pixels", "SVM"),
    "M3": ("hog", "k-NN"),
    "M4": ("hog", "SVM"),
}


def creer_classificateur(nom):
    if nom == "k-NN":
        return KNeighborsClassifier(n_neighbors=5)
    return SVC(kernel="rbf", C=10, gamma="scale")


def separer(donnees):
    """Masques booléens (entraînement, test), séparés par participant."""
    entrainement = np.isin(donnees.participants, PARTICIPANTS_ENTRAINEMENT)
    test = donnees.participants == PARTICIPANT_TEST
    return entrainement, test


def parametres_du_dataset():
    if FICHIER_PARAMETRES.exists():
        return json.loads(FICHIER_PARAMETRES.read_text(encoding="utf-8"))
    return asdict(PARAMETRES)


def entrainer():
    donnees = construire_matrices()
    entrainement, _ = separer(donnees)
    y = donnees.y[entrainement]
    manquants = [g for g in GESTES if g not in y]
    if manquants:
        raise SystemExit(f"Gestes absents de l'entraînement : {', '.join(manquants)}")
    print(f"Entraînement : {len(y)} images (participants 01 et 02)")
    if len(y) < 500:
        print("Attention : l'énoncé demande au moins 500 images d'entraînement.")

    DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
    matrices = {"pixels": donnees.X_pixels, "hog": donnees.X_hog}
    for nom, (type_caracteristiques, classificateur) in CONFIGURATIONS.items():
        X = matrices[type_caracteristiques][entrainement]
        modele = creer_classificateur(classificateur).fit(X, y)
        paquet = {
            "nom": nom,
            "modele": modele,
            "type_caracteristiques": type_caracteristiques,
            "parametres_hog": PARAMETRES_HOG,
            "parametres_traitement": parametres_du_dataset(),
            "gestes": GESTES,
            "participants_entrainement": PARTICIPANTS_ENTRAINEMENT,
        }
        joblib.dump(paquet, DOSSIER_MODELES / f"{nom}.joblib")
        if nom == MODELE_FINAL:
            joblib.dump(paquet, FICHIER_FINAL)
        print(f"  {nom} : {type_caracteristiques} + {classificateur}, X = {X.shape}")
    print(f"Modèle final ({MODELE_FINAL}) : {FICHIER_FINAL}")


if __name__ == "__main__":
    entrainer()
