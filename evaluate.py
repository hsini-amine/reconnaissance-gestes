"""Comparaison des quatre modèles sur le participant 03 (étape 15, section 8).

    python evaluate.py                  # tableau, matrices de confusion, erreurs
    python evaluate.py --participant 4  # test complémentaire, résultats à part
    python evaluate.py --temps-reel     # bilan des essais enregistrés par app.py
"""

import argparse
import csv
import time
from collections import defaultdict

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix, precision_recall_fscore_support,
)

from features import charger_images, extraire
from preprocessing import DOSSIER_MODELES, DOSSIER_RESULTATS, GESTES
from train import CONFIGURATIONS, PARTICIPANT_TEST, PARTICIPANTS_ENTRAINEMENT

FICHIER_ESSAIS = DOSSIER_RESULTATS / "tests_temps_reel.csv"


def predire(paquet, image):
    """Extraction des caractéristiques puis prédiction, comme dans app.py."""
    vecteur = extraire(image, paquet["type_caracteristiques"], paquet["parametres_hog"])
    return paquet["modele"].predict(vecteur.reshape(1, -1))[0]


def evaluer_modele(paquet, images, y):
    """Prédit image par image et mesure le temps moyen (extraction comprise)."""
    for image in images[:10]:       # mise en route, exclue de la mesure
        predire(paquet, image)
    debut = time.perf_counter()
    predictions = np.array([predire(paquet, image) for image in images])
    duree_ms = 1000 * (time.perf_counter() - debut) / len(images)
    precision, rappel, f1, _ = precision_recall_fscore_support(
        y, predictions, labels=GESTES, average="macro", zero_division=0)
    return predictions, {
        "accuracy": accuracy_score(y, predictions),
        "precision_macro": precision,
        "rappel_macro": rappel,
        "f1_macro": f1,
        "temps_ms": duree_ms,
    }


def tracer_confusions(y, predictions, chemin):
    figure, axes = plt.subplots(2, 2, figsize=(11, 10))
    for axe, (nom, prevues) in zip(axes.flat, predictions.items()):
        matrice = confusion_matrix(y, prevues, labels=GESTES)
        ConfusionMatrixDisplay(matrice, display_labels=GESTES).plot(
            ax=axe, cmap="Blues", colorbar=False, xticks_rotation=35)
        axe.set_title(f"{nom} : {' + '.join(CONFIGURATIONS[nom])}")
        axe.set_xlabel("Geste prédit")
        axe.set_ylabel("Geste réel")
    figure.tight_layout()
    figure.savefig(chemin, dpi=150)
    plt.close(figure)


def tracer_erreurs(donnees, y, predictions, chemin, par_modele=6):
    """Quelques silhouettes mal classées par chaque modèle."""
    figure, axes = plt.subplots(len(predictions), par_modele, figsize=(2 * par_modele, 9.5))
    for ligne, (nom, prevues) in zip(axes, predictions.items()):
        erreurs = np.flatnonzero(prevues != y)
        choix = erreurs[np.linspace(0, len(erreurs) - 1, min(par_modele, len(erreurs))).astype(int)]
        for axe in ligne:
            axe.axis("off")
        for axe, i in zip(ligne, choix):
            axe.imshow(donnees[i], cmap="gray")
            axe.set_title(f"{nom} réel : {y[i]}\nprédit : {prevues[i]}", fontsize=8)
        if len(erreurs) == 0:
            ligne[0].text(0, 0.5, f"{nom} : aucune erreur")
    figure.tight_layout()
    figure.savefig(chemin, dpi=150)
    plt.close(figure)


def ecrire_csv(chemin, lignes):
    with open(chemin, "w", newline="", encoding="utf-8") as fichier:
        sortie = csv.DictWriter(fichier, fieldnames=list(lignes[0]))
        sortie.writeheader()
        sortie.writerows(lignes)


def evaluer(participant=PARTICIPANT_TEST):
    """Évalue les modèles sur une personne absente de l'entraînement."""
    if participant in PARTICIPANTS_ENTRAINEMENT:
        raise SystemExit("Ce participant a servi à l'entraînement : test impossible.")
    dossier = DOSSIER_RESULTATS
    if participant != PARTICIPANT_TEST:
        dossier = DOSSIER_RESULTATS / f"participant_{participant:02d}"
    donnees = charger_images()
    test = donnees.participants == participant
    images, y, fichiers = donnees.images[test], donnees.y[test], donnees.fichiers[test]
    if len(y) == 0:
        raise SystemExit(f"Aucune image du participant {participant:02d} : évaluation impossible.")
    print(f"Test : {len(y)} images (participant {participant:02d})")
    if len(y) < 250:
        print("Attention : l'énoncé demande au moins 250 images de test.")

    predictions, lignes, erreurs = {}, [], []
    for nom, (type_caracteristiques, classificateur) in CONFIGURATIONS.items():
        chemin = DOSSIER_MODELES / f"{nom}.joblib"
        if not chemin.exists():
            raise SystemExit("Modèles absents : lancez d'abord python train.py.")
        predictions[nom], mesures = evaluer_modele(joblib.load(chemin), images, y)
        lignes.append({"modele": nom, "caracteristiques": type_caracteristiques,
                       "classificateur": classificateur,
                       **{cle: round(float(v), 4) for cle, v in mesures.items()}})
        erreurs += [{"modele": nom, "fichier": f, "reel": r, "predit": p}
                    for f, r, p in zip(fichiers, y, predictions[nom]) if r != p]

    dossier.mkdir(parents=True, exist_ok=True)
    ecrire_csv(dossier / "comparaison_modeles.csv", lignes)
    ecrire_csv(dossier / "erreurs.csv",
               erreurs or [{"modele": "", "fichier": "", "reel": "", "predit": ""}])
    tracer_confusions(y, predictions, dossier / "matrices_confusion.png")
    tracer_erreurs(images, y, predictions, dossier / "silhouettes_mal_classees.png")

    print(f"\n{'Modèle':<18}{'Accuracy':>10}{'Précision':>11}{'Rappel':>9}{'F1':>9}{'ms/image':>10}")
    for l in lignes:
        titre = f"{l['modele']} {l['caracteristiques']}+{l['classificateur']}"
        print(f"{titre:<18}{l['accuracy']:>10.3f}{l['precision_macro']:>11.3f}"
              f"{l['rappel_macro']:>9.3f}{l['f1_macro']:>9.3f}{l['temps_ms']:>10.2f}")
    f1 = {l["modele"]: l["f1_macro"] for l in lignes}
    print("\nImpact sur le F1 macro :")
    print(f"  HOG au lieu des pixels : k-NN {f1['M3'] - f1['M1']:+.3f}, SVM {f1['M4'] - f1['M2']:+.3f}")
    print(f"  SVM au lieu de k-NN    : pixels {f1['M2'] - f1['M1']:+.3f}, HOG {f1['M4'] - f1['M3']:+.3f}")
    print("Résultats :", dossier)


def bilan_temps_reel():
    """Taux de réussite du système complet : un échec de segmentation est une erreur."""
    if not FICHIER_ESSAIS.exists():
        raise SystemExit("Aucun essai : faites d'abord les tests dans app.py (touches 0 à 5).")
    with open(FICHIER_ESSAIS, newline="", encoding="utf-8") as fichier:
        essais = list(csv.DictReader(fichier))
    for titre, cle in (("Participant", "participant"), ("Condition", "condition"),
                       ("Geste attendu", "attendu")):
        groupes = defaultdict(list)
        for essai in essais:
            groupes[essai[cle]].append(int(essai["correct"]))
        print(f"\n{titre}")
        for nom, valeurs in groupes.items():
            print(f"  {nom:<16}{sum(valeurs):>4}/{len(valeurs):<4}{100 * np.mean(valeurs):>6.1f} %")
    reussis = [int(e["correct"]) for e in essais]
    echecs = sum(int(e["echec_segmentation"]) for e in essais)
    print(f"\nTotal : {sum(reussis)}/{len(reussis)} ({100 * np.mean(reussis):.1f} %)")
    print(f"Échecs de segmentation : {echecs}")
    print(f"FPS moyen : {np.mean([float(e['fps']) for e in essais]):.1f}")


if __name__ == "__main__":
    analyseur = argparse.ArgumentParser(description="Évaluation des modèles.")
    analyseur.add_argument("--temps-reel", action="store_true",
                           help="bilan des essais faits avec app.py")
    analyseur.add_argument("--participant", type=int, default=PARTICIPANT_TEST,
                           help="personne testée (3 par défaut)")
    arguments = analyseur.parse_args()
    if arguments.temps_reel:
        bilan_temps_reel()
    else:
        evaluer(arguments.participant)
