"""Collecte et vérification du dataset de silhouettes (étapes 8 et 9).

    python collect_data.py --participant 1 --session 1
    python collect_data.py --verifier
"""

import argparse
import json
import re
import time
from dataclasses import asdict

import cv2
import numpy as np

from preprocessing import (
    DOSSIER_DATASET, DOSSIER_RESULTATS, GESTES, PARAMETRES, TAILLE_ROI,
    TAILLE_SILHOUETTE, annoter_frame, ecrire, enregistrer_image, extraire_roi,
    lire_frame, lire_image, lire_touche, ouvrir_camera, pretraiter, traiter_roi, vignette,
)

IMAGES_PAR_GESTE = 50           # minimum par participant et par geste
SESSIONS_MIN = 2
INTERVALLE = 0.6                # secondes entre deux captures en rafale
DIFFERENCE_MIN = 0.02           # part de pixels devant changer entre deux images
FICHIER_PARAMETRES = DOSSIER_DATASET / "parametres.json"
FORMAT_NOM = re.compile(r"p(\d+)_s(\d+)_([a-z_]+)_(\d+)\.png")


def dossier_geste(participant, geste):
    return DOSSIER_DATASET / f"participant_{participant:02d}" / geste


def fichiers_geste(participant, geste):
    return sorted(dossier_geste(participant, geste).glob("*.png"))


def verifier_parametres():
    """Toutes les images doivent être collectées avec les mêmes réglages."""
    actuels = asdict(PARAMETRES)
    if FICHIER_PARAMETRES.exists():
        if json.loads(FICHIER_PARAMETRES.read_text(encoding="utf-8")) != actuels:
            raise SystemExit(
                "Les paramètres de preprocessing.py ont changé depuis le début de la "
                "collecte. Rétablissez-les, ou recommencez avec un dossier dataset vide."
            )
    else:
        DOSSIER_DATASET.mkdir(parents=True, exist_ok=True)
        FICHIER_PARAMETRES.write_text(json.dumps(actuels, indent=2), encoding="utf-8")


def motif_de_refus(resultat, precedente):
    """Retourne None si la silhouette peut être enregistrée, sinon la raison."""
    if not resultat.main_presente:
        return "aucune main"
    x, y, w, h = resultat.rectangle
    bords = sum((x <= 1, y <= 1, x + w >= TAILLE_ROI - 1, y + h >= TAILLE_ROI - 1))
    if bords > 2 or resultat.aire > 0.7 * TAILLE_ROI ** 2:
        return "segmentation incorrecte, recalibrez (b)"
    if precedente is not None and np.mean(resultat.silhouette != precedente) < DIFFERENCE_MIN:
        return "trop proche de la precedente, bougez"
    return None


def prochain_chemin(participant, session, geste):
    prefixe = f"p{participant:02d}_s{session:02d}_{geste}_"
    numeros = [int(f.stem[len(prefixe):]) for f in fichiers_geste(participant, geste)
               if f.name.startswith(prefixe)]
    return dossier_geste(participant, geste) / f"{prefixe}{max(numeros, default=0) + 1:04d}.png"


def compter(participant, session, geste):
    fichiers = fichiers_geste(participant, geste)
    return sum(f"_s{session:02d}_" in f.name for f in fichiers), len(fichiers)


def geste_suivant(geste, compteurs, objectif):
    """Premier geste incomplet après celui-ci, ou le même si tout est fini."""
    debut = GESTES.index(geste) + 1
    for candidat in GESTES[debut:] + GESTES[:debut]:
        if compteurs[candidat][0] < objectif:
            return candidat
    return geste


def collecter(participant, session, geste, objectif, source):
    verifier_parametres()
    camera = ouvrir_camera(source)
    fond = precedente = None
    rafale = False
    dernier_instant = 0.0
    message = "Retirez la main puis appuyez sur b"
    compteurs = {g: compter(participant, session, g) for g in GESTES}
    print("b : fond | 1-5 : geste | espace : une image | r : rafale | "
          "u : annuler la derniere | q : quitter")
    enregistrees = []
    try:
        while True:
            frame = lire_frame(camera)
            if frame is None:
                print("Image non acquise : arrêt.")
                break
            roi = extraire_roi(frame)
            resultat = None if fond is None else traiter_roi(roi, fond)

            affichage = annoter_frame(frame, resultat)
            dans_session, total = compteurs[geste]
            ecrire(affichage, f"Participant {participant:02d}  Session {session:02d}", (10, 25))
            ecrire(affichage, f"Geste : {geste}", (10, 50), (0, 255, 0), 0.65)
            ecrire(affichage, f"Session {dans_session}/{objectif}  Total {total}/{IMAGES_PAR_GESTE}", (10, 75))
            if rafale:
                ecrire(affichage, "RAFALE", (10, 100), (0, 0, 255))
            for i, g in enumerate(GESTES):
                ecrire(affichage, f"{i + 1} {g} : {compteurs[g][0]}", (10, 330 + 22 * i), taille=0.45)
            ecrire(affichage, message, (10, 465), (0, 200, 255))
            cv2.imshow("Collecte", affichage)
            if resultat is not None:
                cv2.imshow("Silhouette", np.hstack([
                    vignette(resultat.masque, "Masque"),
                    vignette(resultat.silhouette, "Image enregistree")]))

            touche = lire_touche()
            if touche == ord("q"):
                break
            if touche == ord("b"):
                fond, precedente, rafale = pretraiter(roi), None, False
                message = "Fond memorise"
            elif ord("1") <= touche < ord("1") + len(GESTES):
                geste = GESTES[touche - ord("1")]
                precedente, rafale = None, False
                message = f"Geste choisi : {geste}"
            elif touche == ord("r") and fond is not None:
                if compteurs[geste][0] >= objectif:
                    message = f"{geste} est deja fini : choisissez un autre geste (1-5)"
                else:
                    rafale = not rafale
            elif touche == ord("u") and enregistrees:
                chemin, g = enregistrees.pop()
                chemin.unlink(missing_ok=True)
                compteurs[g] = compter(participant, session, g)
                message = f"Supprimee : {chemin.name}"

            instant = time.perf_counter()
            a_enregistrer = touche == ord(" ") or (rafale and instant - dernier_instant >= INTERVALLE)
            if a_enregistrer and resultat is not None:
                refus = motif_de_refus(resultat, precedente)
                if refus:
                    message = f"Refusee : {refus}"
                else:
                    chemin = prochain_chemin(participant, session, geste)
                    enregistrer_image(chemin, resultat.silhouette)
                    enregistrees.append((chemin, geste))
                    precedente = resultat.silhouette
                    dernier_instant = instant
                    compteurs[geste] = compter(participant, session, geste)
                    message = f"Enregistree : {chemin.name}"
                    if rafale and compteurs[geste][0] >= objectif:
                        rafale, termine = False, geste
                        geste = geste_suivant(geste, compteurs, objectif)
                        precedente = None
                        message = (f"{termine} fini ! Montrez {geste}, puis appuyez sur r"
                                   if geste != termine else "Tous les gestes sont finis : appuyez sur q")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def verifier_dataset():
    """Contrôle les effectifs, les sessions, les noms et la qualité des images.

    Produit aussi une planche par participant pour contrôler les labels à l'œil.
    """
    dossiers = sorted(DOSSIER_DATASET.glob("participant_*"))
    if not dossiers:
        raise SystemExit("Aucune image : lancez d'abord la collecte.")
    problemes, total = [], 0
    print(f"{'participant':<16}" + "".join(f"{g:>13}" for g in GESTES) + "   sessions")
    for dossier in dossiers:
        participant = int(dossier.name.split("_")[1])
        effectifs, sessions, lignes = [], set(), []
        for geste in GESTES:
            valides = []
            for fichier in fichiers_geste(participant, geste):
                nom = FORMAT_NOM.fullmatch(fichier.name)
                image = lire_image(fichier, cv2.IMREAD_GRAYSCALE)
                if not nom or int(nom[1]) != participant or nom[3] != geste:
                    problemes.append(f"{fichier.name} : nom incohérent avec son dossier")
                elif image is None or image.shape != (TAILLE_SILHOUETTE,) * 2:
                    problemes.append(f"{fichier.name} : image illisible ou pas en 64 x 64")
                elif not np.isin(image, (0, 255)).all() or not image.any():
                    problemes.append(f"{fichier.name} : silhouette vide ou non binaire")
                else:
                    sessions.add(int(nom[2]))
                    valides.append(image)
            effectifs.append(len(valides))
            if len(valides) < IMAGES_PAR_GESTE:
                problemes.append(f"{dossier.name}/{geste} : {len(valides)} images "
                                 f"valides sur {IMAGES_PAR_GESTE} minimum")
            if valides:
                choix = np.linspace(0, len(valides) - 1, 12).astype(int)
                lignes.append(np.hstack([vignette(valides[i], geste, 96) for i in choix]))
        if len(sessions) < SESSIONS_MIN:
            problemes.append(f"{dossier.name} : {len(sessions)} session(s) sur {SESSIONS_MIN} minimum")
        total += sum(effectifs)
        print(f"{dossier.name:<16}" + "".join(f"{n:>13}" for n in effectifs) + f"   {sorted(sessions)}")
        if lignes:
            enregistrer_image(DOSSIER_RESULTATS / "dataset" / f"{dossier.name}.png", np.vstack(lignes))
    if len(dossiers) < 3:
        problemes.append(f"{len(dossiers)} participant(s) sur 3 minimum")
    print(f"\nTotal : {total} images valides")
    print("Planches de contrôle :", DOSSIER_RESULTATS / "dataset")
    print("\nÀ corriger :\n  - " + "\n  - ".join(problemes) if problemes else "\nDataset conforme.")
    return not problemes


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description="Collecte des silhouettes.")
    analyseur.add_argument("--participant", type=int, choices=range(1, 100), metavar="N")
    analyseur.add_argument("--session", type=int, choices=range(1, 100), metavar="N")
    analyseur.add_argument("--geste", choices=GESTES, default=GESTES[0])
    analyseur.add_argument("--objectif", type=int, default=25,
                           help="images par geste pour cette session (25 x 2 sessions = 50)")
    analyseur.add_argument("--camera", type=int, default=0)
    analyseur.add_argument("--consentement", action="store_true",
                           help="le participant a déjà donné son accord")
    analyseur.add_argument("--verifier", action="store_true", help="contrôle le dataset")
    arguments = analyseur.parse_args()

    if arguments.verifier:
        raise SystemExit(0 if verifier_dataset() else 1)
    if arguments.participant is None or arguments.session is None:
        analyseur.error("--participant et --session sont obligatoires pour la collecte")
    if not arguments.consentement:
        reponse = input("Le participant a-t-il donné son consentement ? (o/n) ")
        if reponse.strip().lower() != "o":
            raise SystemExit("Collecte annulée.")
    try:
        collecter(arguments.participant, arguments.session, arguments.geste,
                  arguments.objectif, arguments.camera)
    except RuntimeError as erreur:
        raise SystemExit(str(erreur))
