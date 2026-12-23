# Reconnaissance de gestes de la main en temps réel

Mini-projet de vision artificielle. L'application segmente la main filmée par une
webcam, reconnaît un geste et commande un diaporama. Elle n'utilise que des méthodes
classiques (OpenCV, Scikit-image, Scikit-learn), sans réseau de neurones.

**Membres du groupe :** à compléter

| Geste | Commande |
|---|---|
| `fist` : poing fermé | pause |
| `one_finger` : index levé | sélectionner l'image |
| `two_fingers` : index et majeur levés | image suivante |
| `open_hand` : main ouverte | lecture |
| `thumbs_up` : pouce levé | valider l'image sélectionnée |

Chaîne de traitement : Webcam → ROI → Prétraitement → Segmentation → Morphologie →
Extraction de la main → Normalisation → Pixels bruts ou HOG → k-NN ou SVM →
Geste reconnu → Commande.

## Installation

Testé avec Python 3.13 sous Windows. Placez le projet dans un dossier au chemin court
(par exemple `C:\projets\gestes`) : OpenCV ne se charge pas si le chemin est trop long.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

Si PowerShell refuse l'activation, remplacez `python` par
`.\.venv\Scripts\python.exe` dans les commandes suivantes.

## Exécution

Conditions : caméra fixe, fond uni et contrasté, une seule main dans le rectangle,
poignet visible, avant-bras le plus court possible. **Retirez toujours la main du
rectangle avant d'appuyer sur `b`.** Les touches agissent quand une fenêtre OpenCV
est active. Si la webcam n'est pas la première, ajoutez `--camera 1`.

### 1. Régler la segmentation

```powershell
python preprocessing.py
```

`b` mémorise le fond, `s` enregistre les étapes, `c` compare T = 15, 30, 50 et les
noyaux 3 × 3 et 5 × 5, `q` quitte. Reportez les valeurs retenues dans la classe
`Parametres` de `preprocessing.py` **avant** la collecte, puis n'y touchez plus.

### 2. Collecter le dataset

Minimum : 3 participants, 2 sessions chacun, 25 images par geste et par session,
soit 750 images. Le consentement de chaque participant est demandé.

```powershell
python collect_data.py --participant 1 --session 1
```

`b` fond, `1` à `5` geste, `espace` une image, `r` rafale, `u` annuler la dernière,
`q` quitter. Bougez légèrement la main pendant la rafale (position, distance,
orientation) : les images presque identiques sont refusées.

Les participants 2, 3 et 4 peuvent le faire chez eux avec `COLLECTER.bat` : voir le
[guide des participants](COLLECTE_PARTICIPANTS.md).

Contrôle des effectifs, des noms et de la qualité :

```powershell
python collect_data.py --verifier
```

Regardez aussi les planches de `resultats/dataset/` pour vérifier les labels.

### 3. Extraire, entraîner, évaluer

```powershell
python features.py
python train.py
python evaluate.py
```

Les participants 01 et 02 servent à l'entraînement, le participant 03 au test.
M4 (HOG + SVM) est le modèle final, fixé à l'avance.

Le participant 04 est facultatif. Il ne sert jamais à l'entraînement et ne change pas
les résultats principaux : c'est un test complémentaire sur une deuxième personne
inconnue, avec des résultats enregistrés à part dans `resultats/participant_04/`.

```powershell
python evaluate.py --participant 4
```

### 4. Lancer l'application

```powershell
python app.py --participant 3
```

`b` fond, `s` capture d'écran, `q` quitter. Pour utiliser vos propres images,
placez-les dans un dossier `images/`.

### 5. Tester le système complet

Dans `app.py`, `c` change la condition (normal, rotation, distance, éclairage,
nouveau fond). `1` à `5` lance un essai du geste correspondant et `0` un essai sans
main : 2 secondes pour se préparer, puis 2 secondes d'observation. Faites plusieurs
essais avec un participant connu (`--participant 1`) et avec le participant 3.

```powershell
python evaluate.py --temps-reel
```

## Organisation

| Fichier | Rôle |
|---|---|
| `preprocessing.py` | acquisition, segmentation, normalisation (étapes 1 à 7) |
| `collect_data.py` | collecte et vérification du dataset (étapes 8 et 9) |
| `features.py` | pixels bruts, HOG, matrices (étapes 10 à 12) |
| `train.py` | modèles M1 à M4 (étapes 13 et 14) |
| `evaluate.py` | métriques, matrices de confusion, erreurs, bilan des essais (étape 15) |
| `app.py` | application temps réel (étapes 16 à 18) |

Les dossiers `dataset/`, `models/` et `resultats/` sont créés à l'exécution. Ils sont
exclus de Git : les images des participants ne doivent pas être publiées sans leur
autorisation, et les captures d'écran peuvent montrer des visages.
