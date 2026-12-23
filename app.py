"""Diaporama commandé par les gestes de la main (étapes 16 à 18, section 8).

    python app.py --participant 3

Les images du dossier images/ sont affichées ; sans image, des diapositives
de démonstration sont créées.
"""

import argparse
import csv
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np

from features import extraire
from preprocessing import (
    DOSSIER_RESULTATS, GESTES, RACINE, Parametres, annoter_frame, ecrire,
    enregistrer_image, extraire_roi, lire_frame, lire_image, lire_touche, ouvrir_camera,
    pretraiter, traiter_roi, vignette,
)

FICHIER_MODELE = RACINE / "models" / "modele_final.joblib"
FICHIER_ESSAIS = DOSSIER_RESULTATS / "tests_temps_reel.csv"
AUCUNE_MAIN = "aucune_main"
NON_CONFIRME = "non_confirme"

COMMANDES = {
    "fist": "pause",
    "one_finger": "selectionner",
    "two_fingers": "suivant",
    "open_hand": "lecture",
    "thumbs_up": "valider",
}
CONDITIONS = ["normal", "rotation", "distance", "eclairage", "nouveau_fond"]


class Stabilisateur:
    """Vote majoritaire : 3 voix au moins parmi les 5 dernières prédictions."""

    def __init__(self, taille=5, majorite=3):
        self.historique = deque(maxlen=taille)
        self.majorite = majorite

    def ajouter(self, prediction):
        """Retourne le geste confirmé, ou None tant qu'aucun ne l'est."""
        self.historique.append(prediction)
        if len(self.historique) < self.historique.maxlen:
            return None
        geste, voix = Counter(self.historique).most_common(1)[0]
        return geste if voix >= self.majorite else None

    def reinitialiser(self):
        self.historique.clear()


class Declencheur:
    """Une seule commande par geste confirmé, réarmée au retrait de la main."""

    def __init__(self):
        self.dernier = None

    def confirmer(self, geste):
        if geste is None or geste == self.dernier:
            return None
        self.dernier = geste
        return COMMANDES[geste]

    def rearmer(self):
        self.dernier = None


class Reconnaissance:
    """Traite une frame à la fois, sans dépendre de l'affichage."""

    def __init__(self, paquet):
        self.modele = paquet["modele"]
        self.type = paquet["type_caracteristiques"]
        self.parametres_hog = paquet["parametres_hog"]
        self.parametres = Parametres(**paquet["parametres_traitement"])
        self.fond = None
        self.stabilisateur = Stabilisateur()
        self.declencheur = Declencheur()

    def calibrer(self, roi):
        self.fond = pretraiter(roi, self.parametres)
        self.stabilisateur.reinitialiser()
        self.declencheur.rearmer()

    def traiter(self, roi):
        """Retourne (segmentation, geste confirmé, commande à exécuter)."""
        if self.fond is None:
            return None, None, None
        resultat = traiter_roi(roi, self.fond, self.parametres)
        if not resultat.main_presente:
            self.stabilisateur.reinitialiser()
            self.declencheur.rearmer()
            return resultat, None, None
        features = extraire(resultat.silhouette, self.type, self.parametres_hog)
        prediction = self.modele.predict(features.reshape(1, -1))[0]
        geste = self.stabilisateur.ajouter(str(prediction))
        return resultat, geste, self.declencheur.confirmer(geste)


class Diaporama:
    TAILLE = (640, 480)
    DUREE = 2.5     # secondes par image en lecture

    def __init__(self, dossier=RACINE / "images"):
        fichiers = sorted(f for f in dossier.glob("*")
                          if f.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
        images = [lire_image(f) for f in fichiers]
        self.images = [self.adapter(i) for i in images if i is not None] or self.demonstration()
        self.index = 0
        self.lecture = False
        self.selection = None
        self.validees = set()
        self.dernier_changement = time.perf_counter()

    @classmethod
    def adapter(cls, image):
        largeur, hauteur = cls.TAILLE
        h, w = image.shape[:2]
        echelle = min(largeur / w, hauteur / h)
        image = cv2.resize(image, (max(1, round(w * echelle)), max(1, round(h * echelle))))
        fond = np.zeros((hauteur, largeur, 3), np.uint8)
        y, x = (hauteur - image.shape[0]) // 2, (largeur - image.shape[1]) // 2
        fond[y:y + image.shape[0], x:x + image.shape[1]] = image
        return fond

    @classmethod
    def demonstration(cls):
        largeur, hauteur = cls.TAILLE
        diapositives = []
        for numero, couleur in enumerate([(120, 70, 30), (60, 110, 40), (40, 60, 140), (110, 40, 100)], 1):
            image = np.full((hauteur, largeur, 3), couleur, np.uint8)
            ecrire(image, f"Image {numero}", (210, 250), taille=1.8)
            diapositives.append(image)
        return diapositives

    def executer(self, commande):
        if commande == "pause":
            self.lecture = False
        elif commande == "lecture":
            self.lecture = True
            self.dernier_changement = time.perf_counter()
        elif commande == "suivant":
            self.suivante()
        elif commande == "selectionner":
            self.selection = self.index
        elif commande == "valider" and self.selection is not None:
            self.validees.add(self.selection)
            self.selection = None

    def suivante(self):
        self.index = (self.index + 1) % len(self.images)
        self.dernier_changement = time.perf_counter()

    def image(self):
        if self.lecture and time.perf_counter() - self.dernier_changement >= self.DUREE:
            self.suivante()
        image = self.images[self.index].copy()
        etat = "LECTURE" if self.lecture else "PAUSE"
        ecrire(image, f"{etat}  {self.index + 1}/{len(self.images)}", (15, 30))
        if self.index == self.selection:
            cv2.rectangle(image, (4, 4), (635, 475), (0, 200, 255), 6)
            ecrire(image, "Selectionnee : pouce leve pour valider", (15, 460), (0, 200, 255))
        elif self.index in self.validees:
            cv2.rectangle(image, (4, 4), (635, 475), (0, 200, 0), 6)
            ecrire(image, "Validee", (15, 460), (0, 255, 0))
        return image


class Essai:
    """Un essai de la section 8 : préparation, puis observation du système."""

    PREPARATION = 2.0
    OBSERVATION = 2.0

    def __init__(self, attendu):
        self.attendu = attendu
        self.debut = time.perf_counter() + self.PREPARATION
        self.confirmes = Counter()
        self.frames = 0
        self.frames_avec_main = 0

    def observer(self, resultat, geste):
        """Retourne True quand l'essai est terminé."""
        maintenant = time.perf_counter()
        if maintenant < self.debut:
            return False
        self.frames += 1
        self.frames_avec_main += resultat.main_presente
        if geste:
            self.confirmes[geste] += 1
        return maintenant - self.debut >= self.OBSERVATION

    def bilan(self):
        fps = self.frames / (time.perf_counter() - self.debut)
        if self.frames_avec_main < self.frames / 2:
            reconnu = AUCUNE_MAIN
        elif self.confirmes:
            reconnu = self.confirmes.most_common(1)[0][0]
        else:
            reconnu = NON_CONFIRME
        # Main attendue mais non détectée, ou main détectée alors qu'il n'y en a pas
        echec = (reconnu == AUCUNE_MAIN) != (self.attendu == AUCUNE_MAIN)
        return {"attendu": self.attendu, "reconnu": reconnu,
                "correct": int(reconnu == self.attendu),
                "echec_segmentation": int(echec), "fps": round(fps, 1)}

    def consigne(self):
        restant = self.debut - time.perf_counter()
        if restant > 0:
            return f"Essai {self.attendu} dans {restant:.1f} s"
        return f"Essai {self.attendu} : maintenez"


def enregistrer_essai(participant, condition, bilan):
    ligne = {"date": time.strftime("%Y-%m-%d %H:%M:%S"),
             "participant": f"participant_{participant:02d}", "condition": condition, **bilan}
    FICHIER_ESSAIS.parent.mkdir(parents=True, exist_ok=True)
    nouveau = not FICHIER_ESSAIS.exists()
    with open(FICHIER_ESSAIS, "a", newline="", encoding="utf-8") as fichier:
        sortie = csv.DictWriter(fichier, fieldnames=list(ligne))
        if nouveau:
            sortie.writeheader()
        sortie.writerow(ligne)


def composer(frame, roi, resultat, textes):
    """Webcam annotée à gauche ; ROI et masque à droite."""
    gauche = annoter_frame(frame, resultat)
    for i, (texte, couleur) in enumerate(textes):
        ecrire(gauche, texte, (10, 28 + 26 * i), couleur, 0.6)
    ecrire(gauche, "b fond | 0-5 essai | c condition | s capture | q quitter", (10, 465), taille=0.45)
    masque = None if resultat is None else resultat.masque
    droite = np.vstack([vignette(roi, "ROI", 210), vignette(masque, "Masque", 210)])
    droite = cv2.resize(droite, (214, gauche.shape[0]))
    return np.hstack([gauche, droite])


def executer(participant, source):
    if not FICHIER_MODELE.exists():
        raise SystemExit("Modèle absent : lancez d'abord python train.py.")
    reconnaissance = Reconnaissance(joblib.load(FICHIER_MODELE))
    diaporama = Diaporama()
    camera = ouvrir_camera(source)
    condition, essai, dernier_bilan = CONDITIONS[0], None, ""
    derniere_commande = "-"
    durees = deque(maxlen=30)
    precedent = time.perf_counter()
    print("b : fond | 1-5 : essai d'un geste | 0 : essai sans main | "
          "c : condition | s : capture | q : quitter")
    try:
        while True:
            frame = lire_frame(camera)
            if frame is None:
                print("Image non acquise : arrêt.")
                break
            roi = extraire_roi(frame)
            resultat, geste, commande = reconnaissance.traiter(roi)
            if commande:
                diaporama.executer(commande)
                derniere_commande = f"{commande} ({geste})"

            if essai and essai.observer(resultat, geste):
                bilan = essai.bilan()
                enregistrer_essai(participant, condition, bilan)
                dernier_bilan = (f"{'OK' if bilan['correct'] else 'ERREUR'} : "
                                 f"attendu {bilan['attendu']}, reconnu {bilan['reconnu']}")
                print(dernier_bilan)
                essai = None

            maintenant = time.perf_counter()
            durees.append(maintenant - precedent)
            precedent = maintenant
            fps = len(durees) / sum(durees)

            if resultat is None:
                etat, couleur = "Retirez la main puis appuyez sur b", (0, 200, 255)
            elif not resultat.main_presente:
                etat, couleur = "Aucune main", (0, 0, 255)
            elif geste is None:
                etat, couleur = "Analyse...", (0, 200, 255)
            else:
                etat, couleur = f"Geste : {geste}", (0, 255, 0)
            blanc = (255, 255, 255)
            textes = [(etat, couleur), (f"Commande : {derniere_commande}", blanc), (f"FPS : {fps:.1f}", blanc),
                      (f"P{participant:02d}  condition : {condition}", blanc)]
            if essai:
                textes.append((essai.consigne(), (0, 200, 255)))
            elif dernier_bilan:
                textes.append((dernier_bilan, blanc))
            fenetre = composer(frame, roi, resultat, textes)
            cv2.imshow("Reconnaissance de gestes", fenetre)
            cv2.imshow("Diaporama", diaporama.image())

            touche = lire_touche()
            if touche == ord("q"):
                break
            if touche == ord("b"):
                reconnaissance.calibrer(roi)
                essai = None
            elif touche == ord("c"):
                condition = CONDITIONS[(CONDITIONS.index(condition) + 1) % len(CONDITIONS)]
                essai = None
            elif touche == ord("s"):
                nom = geste or (AUCUNE_MAIN if resultat and not resultat.main_presente else NON_CONFIRME)
                chemin = DOSSIER_RESULTATS / "captures" / f"{nom}_{time.strftime('%Y%m%d_%H%M%S')}.png"
                enregistrer_image(chemin, fenetre)
                print(f"Capture enregistrée : {chemin}")
            elif ord("0") <= touche <= ord("5") and resultat is not None:
                numero = touche - ord("0")
                essai = Essai(GESTES[numero - 1] if numero else AUCUNE_MAIN)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description="Diaporama commandé par gestes.")
    analyseur.add_argument("--participant", type=int, default=1,
                           help="numéro de la personne testée, noté dans les essais")
    analyseur.add_argument("--camera", type=int, default=0)
    arguments = analyseur.parse_args()
    try:
        executer(arguments.participant, arguments.camera)
    except RuntimeError as erreur:
        raise SystemExit(str(erreur))
