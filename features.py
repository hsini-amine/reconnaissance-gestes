"""Extraction des caractéristiques : pixels bruts et HOG (étapes 10 à 12).

    python features.py      # construit les matrices et visualise HOG
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage.feature import hog

from preprocessing import (
    DOSSIER_DATASET, DOSSIER_RESULTATS, GESTES, TAILLE_SILHOUETTE, lire_image,
)

PARAMETRES_HOG = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
}
DIMENSIONS = {"pixels": 4096, "hog": 1764}


@dataclass
class Donnees:
    """Matrices alignées : la ligne i décrit toujours la même image."""

    images: np.ndarray          # (n, 64, 64)
    y: np.ndarray               # (n,) nom du geste
    participants: np.ndarray    # (n,) numéro du participant
    fichiers: np.ndarray        # (n,) chemin relatif au dataset
    X_pixels: np.ndarray | None = None
    X_hog: np.ndarray | None = None


def extraire_pixels(image):
    """4 096 valeurs entre 0 et 1."""
    return image.flatten() / 255.0


def extraire_hog(image, parametres=PARAMETRES_HOG):
    """7 x 7 blocs x 4 cellules x 9 orientations = 1 764 valeurs."""
    return hog(image, **parametres)


def extraire(image, type_caracteristiques, parametres_hog=PARAMETRES_HOG):
    """Point d'entrée commun à l'entraînement, à l'évaluation et à app.py."""
    if type_caracteristiques == "pixels":
        vecteur = extraire_pixels(image)
    elif type_caracteristiques == "hog":
        vecteur = extraire_hog(image, parametres_hog)
    else:
        raise ValueError(f"Type de caractéristiques inconnu : {type_caracteristiques}")
    if vecteur.shape != (DIMENSIONS[type_caracteristiques],):
        raise ValueError(f"Dimension inattendue : {vecteur.shape}")
    return vecteur


def charger_images(dossier=DOSSIER_DATASET):
    images, gestes, participants, fichiers = [], [], [], []
    for dossier_participant in sorted(Path(dossier).glob("participant_*")):
        numero = int(dossier_participant.name.split("_")[1])
        for geste in GESTES:
            for fichier in sorted((dossier_participant / geste).glob("*.png")):
                image = lire_image(fichier, cv2.IMREAD_GRAYSCALE)
                if image is None or image.shape != (TAILLE_SILHOUETTE,) * 2:
                    raise SystemExit(f"Image invalide : {fichier}. "
                                     "Lancez python collect_data.py --verifier.")
                images.append(image)
                gestes.append(geste)
                participants.append(numero)
                fichiers.append(fichier.relative_to(dossier).as_posix())
    if not images:
        raise SystemExit("Dataset vide : lancez d'abord collect_data.py.")
    return Donnees(np.array(images), np.array(gestes), np.array(participants), np.array(fichiers))


def construire_matrices(dossier=DOSSIER_DATASET):
    donnees = charger_images(dossier)
    donnees.X_pixels = np.array([extraire(i, "pixels") for i in donnees.images])
    donnees.X_hog = np.array([extraire(i, "hog") for i in donnees.images])
    return donnees


def visualiser_hog(donnees, chemin):
    """Une silhouette et sa représentation HOG pour chacun des gestes."""
    figure, axes = plt.subplots(2, len(GESTES), figsize=(2.4 * len(GESTES), 5.2))
    for colonne, geste in enumerate(GESTES):
        axes[0, colonne].set_title(geste)
        for axe in axes[:, colonne]:
            axe.axis("off")
        indices = np.flatnonzero(donnees.y == geste)
        if indices.size == 0:
            continue
        image = donnees.images[indices[0]]
        _, image_hog = hog(image, visualize=True, **PARAMETRES_HOG)
        axes[0, colonne].imshow(image, cmap="gray")
        axes[1, colonne].imshow(image_hog, cmap="gray")
    figure.suptitle("Silhouettes normalisées (haut) et descripteurs HOG (bas)")
    figure.tight_layout()
    chemin.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(chemin, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    donnees = construire_matrices()
    print("X_pixels     :", donnees.X_pixels.shape)
    print("X_hog        :", donnees.X_hog.shape)
    print("y            :", donnees.y.shape)
    print("participants :", donnees.participants.shape)
    sortie = DOSSIER_RESULTATS / "hog_gestes.png"
    visualiser_hog(donnees, sortie)
    print("Visualisation HOG :", sortie)
