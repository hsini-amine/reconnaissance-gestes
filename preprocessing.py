"""Acquisition, segmentation et normalisation de la main (étapes 1 à 7).

Toutes les fonctions de traitement sont ici : la collecte, l'entraînement et
l'application temps réel utilisent donc exactement la même chaîne.

Lancé directement, ce module affiche toutes les étapes en direct :
    python preprocessing.py
"""

import argparse
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

RACINE = Path(__file__).resolve().parent
DOSSIER_DATASET = RACINE / "dataset"
DOSSIER_MODELES = RACINE / "models"
DOSSIER_RESULTATS = RACINE / "resultats"

GESTES = ["fist", "one_finger", "two_fingers", "open_hand", "thumbs_up"]

LARGEUR_FRAME, HAUTEUR_FRAME = 640, 480
TAILLE_ROI = 300
X1, Y1 = 320, 60
X2, Y2 = X1 + TAILLE_ROI, Y1 + TAILLE_ROI
TAILLE_SILHOUETTE = 64


@dataclass(frozen=True)
class Parametres:
    """Réglages de la segmentation, à ajuster ici après expérimentation."""

    noyau_gaussien: int = 5     # 3 ou 5
    seuil: int = 15             # 15, 30 ou 50
    noyau_ouverture: int = 3    # 3 ou 5
    noyau_fermeture: int = 3    # 3 ou 5
    aire_min: int = 4000        # en pixels, sous ce seuil : aucune main


PARAMETRES = Parametres()


@dataclass
class ResultatSegmentation:
    """Images intermédiaires de la chaîne. contour vaut None sans main."""

    difference: np.ndarray
    masque_brut: np.ndarray
    masque: np.ndarray
    contour: np.ndarray | None = None
    aire: float = 0.0
    rectangle: tuple | None = None
    silhouette: np.ndarray | None = None

    @property
    def main_presente(self):
        return self.silhouette is not None


# --- Lecture et écriture d'images (compatibles avec les chemins accentués) ---

def enregistrer_image(chemin, image):
    chemin = Path(chemin)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    ok, tampon = cv2.imencode(chemin.suffix, image)
    if not ok:
        raise OSError(f"Impossible d'encoder l'image {chemin}")
    tampon.tofile(str(chemin))


def lire_image(chemin, mode=cv2.IMREAD_COLOR):
    """Retourne l'image, ou None si le fichier est illisible."""
    donnees = np.fromfile(str(chemin), dtype=np.uint8)
    return cv2.imdecode(donnees, mode) if donnees.size else None


# --- Étape 1 : flux vidéo ---

def ouvrir_camera(source=0):
    # Sous Windows, DirectShow ouvre la caméra bien plus vite
    api = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    camera = cv2.VideoCapture(source, api)
    if not camera.isOpened():
        camera = cv2.VideoCapture(source)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, LARGEUR_FRAME)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HAUTEUR_FRAME)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Caméra {source} inaccessible. Fermez les autres applications qui "
            "l'utilisent ou essayez --camera 1."
        )
    return camera


def lire_frame(camera):
    """Lit une image, en effet miroir. Retourne None si l'acquisition échoue."""
    ok, frame = camera.read()
    if not ok or frame is None:
        return None
    if frame.shape[:2] != (HAUTEUR_FRAME, LARGEUR_FRAME):
        frame = cv2.resize(frame, (LARGEUR_FRAME, HAUTEUR_FRAME))
    return cv2.flip(frame, 1)


# --- Étape 2 : région d'intérêt ---

def extraire_roi(frame):
    """Copie de la ROI, à extraire avant de dessiner sur la frame."""
    return frame[Y1:Y2, X1:X2].copy()


# --- Étapes 3 et 4 : prétraitement et segmentation ---

def pretraiter(roi, parametres=PARAMETRES):
    """Niveaux de gris + filtre gaussien, identique pour le fond et la main."""
    gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    k = parametres.noyau_gaussien
    return cv2.GaussianBlur(gris, (k, k), 0)


def segmenter(gris, fond, parametres=PARAMETRES):
    """Différence absolue avec le fond, puis seuillage binaire (0 ou 255)."""
    difference = cv2.absdiff(gris, fond)
    _, masque = cv2.threshold(difference, parametres.seuil, 255, cv2.THRESH_BINARY)
    return difference, masque


# --- Étape 5 : morphologie ---

def nettoyer_masque(masque, parametres=PARAMETRES):
    """Ouverture (régions parasites) puis fermeture (petits trous)."""
    ouverture = np.ones((parametres.noyau_ouverture,) * 2, np.uint8)
    fermeture = np.ones((parametres.noyau_fermeture,) * 2, np.uint8)
    masque = cv2.morphologyEx(masque, cv2.MORPH_OPEN, ouverture)
    return cv2.morphologyEx(masque, cv2.MORPH_CLOSE, fermeture)


# --- Étape 6 : extraction de la silhouette ---

def extraire_contour(masque, parametres=PARAMETRES):
    """Retourne (contour, aire) du plus grand contour externe.

    Le contour vaut None si l'aire est inférieure à aire_min.
    """
    contours, _ = cv2.findContours(masque, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0
    contour = max(contours, key=cv2.contourArea)
    aire = cv2.contourArea(contour)
    return (contour if aire >= parametres.aire_min else None), aire


def extraire_silhouette(contour, forme):
    """Dessine le seul contour retenu, puis découpe son rectangle englobant."""
    propre = np.zeros(forme, np.uint8)
    cv2.drawContours(propre, [contour], -1, 255, thickness=cv2.FILLED)
    x, y, w, h = cv2.boundingRect(contour)
    return propre[y:y + h, x:x + w], (x, y, w, h)


# --- Étape 7 : normalisation ---

def normaliser(silhouette, taille=TAILLE_SILHOUETTE):
    """Redimensionne sans déformer, puis centre sur un carré noir."""
    h, w = silhouette.shape
    echelle = taille / max(h, w)
    nouveau_w = min(taille, max(1, round(w * echelle)))
    nouveau_h = min(taille, max(1, round(h * echelle)))
    image = cv2.resize(silhouette, (nouveau_w, nouveau_h), interpolation=cv2.INTER_NEAREST)
    haut = (taille - nouveau_h) // 2
    gauche = (taille - nouveau_w) // 2
    return cv2.copyMakeBorder(
        image,
        haut, taille - nouveau_h - haut,
        gauche, taille - nouveau_w - gauche,
        cv2.BORDER_CONSTANT, value=0,
    )


def traiter_roi(roi, fond, parametres=PARAMETRES):
    """Chaîne complète : ROI couleur + fond prétraité -> silhouette 64 x 64."""
    gris = pretraiter(roi, parametres)
    difference, masque_brut = segmenter(gris, fond, parametres)
    masque = nettoyer_masque(masque_brut, parametres)
    contour, aire = extraire_contour(masque, parametres)
    resultat = ResultatSegmentation(difference, masque_brut, masque, contour, aire)
    if contour is not None:
        silhouette, resultat.rectangle = extraire_silhouette(contour, masque.shape)
        resultat.silhouette = normaliser(silhouette)
    return resultat


# --- Clavier et affichage ---

# Touches des chiffres d'un clavier AZERTY pressées sans Maj
CHIFFRES_AZERTY = {"&": "1", "é": "2", '"': "3", "'": "4", "(": "5", "à": "0"}


def lire_touche():
    """Code de la touche pressée, quel que soit l'état de Verr. Maj."""
    caractere = chr(cv2.waitKey(1) & 0xFF)
    if caractere == chr(255):       # aucune touche
        return 255
    return ord(CHIFFRES_AZERTY.get(caractere, caractere.lower()))


def ecrire(image, texte, position, couleur=(255, 255, 255), taille=0.55):
    """Texte avec contour noir. Les polices OpenCV ne gèrent pas les accents."""
    x, y = position
    traits = [((x + dx, y + dy), (0, 0, 0)) for dx in (-1, 1) for dy in (-1, 1)]
    for origine, teinte in traits + [((x, y), couleur)]:
        cv2.putText(image, texte, origine, cv2.FONT_HERSHEY_SIMPLEX, taille,
                    teinte, 1, cv2.LINE_AA)


def annoter_frame(frame, resultat=None):
    """Dessine le rectangle de la ROI et, si une main est présente, son contour."""
    image = frame.copy()
    cv2.rectangle(image, (X1, Y1), (X2, Y2), (0, 200, 255), 2)
    if resultat is not None and resultat.main_presente:
        cv2.drawContours(image, [resultat.contour], -1, (0, 255, 0), 2, offset=(X1, Y1))
        x, y, w, h = resultat.rectangle
        cv2.rectangle(image, (X1 + x, Y1 + y), (X1 + x + w, Y1 + y + h), (255, 120, 0), 1)
    return image


def vignette(image, titre, taille=240):
    """Image carrée agrandie ou réduite, avec un titre au-dessus."""
    if image is None:
        image = np.zeros((taille, taille), np.uint8)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    image = cv2.resize(image, (taille, taille), interpolation=cv2.INTER_NEAREST)
    bandeau = np.full((26, taille, 3), 40, np.uint8)
    ecrire(bandeau, titre, (6, 18), taille=0.45)
    return cv2.copyMakeBorder(np.vstack([bandeau, image]), 2, 2, 2, 2,
                              cv2.BORDER_CONSTANT, value=(90, 90, 90))


def planche_etapes(roi, resultat):
    """Les six images attendues à la fin de l'étape 7."""
    avec_contour = roi.copy()
    if resultat.main_presente:
        cv2.drawContours(avec_contour, [resultat.contour], -1, (0, 255, 0), 2)
    haut = [vignette(roi, "1. ROI originale"),
            vignette(resultat.difference, "2. Differences"),
            vignette(resultat.masque_brut, "3. Masque avant morphologie")]
    bas = [vignette(resultat.masque, "4. Masque apres morphologie"),
           vignette(avec_contour, "5. Contour retenu"),
           vignette(resultat.silhouette, "6. Silhouette 64 x 64")]
    return np.vstack([np.hstack(haut), np.hstack(bas)])


def planche_comparaison(roi, roi_fond):
    """Masque final pour T = 15, 30, 50 et des noyaux 3 x 3 et 5 x 5."""
    lignes = []
    for gaussien in (3, 5):
        for morpho in (3, 5):
            ligne = []
            for seuil in (15, 30, 50):
                p = Parametres(gaussien, seuil, morpho, morpho, PARAMETRES.aire_min)
                resultat = traiter_roi(roi, pretraiter(roi_fond, p), p)
                ligne.append(vignette(resultat.masque, f"T={seuil} gauss={gaussien} morpho={morpho}"))
            lignes.append(np.hstack(ligne))
    return np.vstack(lignes)


def demonstration(source):
    camera = ouvrir_camera(source)
    dossier = DOSSIER_RESULTATS / "etapes"
    roi_fond = fond = None
    print("b : memoriser le fond (ROI vide) | s : enregistrer les etapes | "
          "c : comparer les seuils et noyaux | q : quitter")
    try:
        while True:
            frame = lire_frame(camera)
            if frame is None:
                print("Image non acquise : arrêt.")
                break
            roi = extraire_roi(frame)
            resultat = None if fond is None else traiter_roi(roi, fond)

            affichage = annoter_frame(frame, resultat)
            if resultat is None:
                ecrire(affichage, "Retirez la main puis appuyez sur b", (10, 30), (0, 200, 255))
            else:
                etat = "Main detectee" if resultat.main_presente else "Aucune main"
                ecrire(affichage, f"{etat} - aire max {resultat.aire:.0f} px", (10, 30))
                cv2.imshow("Etapes du traitement", planche_etapes(roi, resultat))
            cv2.imshow("Webcam", affichage)

            touche = lire_touche()
            if touche == ord("q"):
                break
            if touche == ord("b"):
                roi_fond = roi
                fond = pretraiter(roi)
                print("Arrière-plan mémorisé.")
            elif touche in (ord("s"), ord("c")) and resultat is not None:
                horodatage = time.strftime("%Y%m%d_%H%M%S")
                if touche == ord("s"):
                    chemin = dossier / f"etapes_{horodatage}.png"
                    enregistrer_image(chemin, planche_etapes(roi, resultat))
                else:
                    chemin = dossier / f"comparaison_{horodatage}.png"
                    enregistrer_image(chemin, planche_comparaison(roi, roi_fond))
                print(f"Capture enregistrée : {chemin}")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description="Affiche les étapes de la segmentation.")
    analyseur.add_argument("--camera", type=int, default=0, help="numéro de la webcam")
    arguments = analyseur.parse_args()
    print("Paramètres :", asdict(PARAMETRES))
    try:
        demonstration(arguments.camera)
    except RuntimeError as erreur:
        raise SystemExit(str(erreur))
