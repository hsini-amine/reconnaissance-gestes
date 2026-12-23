# Collecte des gestes : guide des participants

Il faut montrer 5 gestes à la webcam, en 2 sessions. Seules de petites silhouettes
noir et blanc de la main sont enregistrées, jamais le visage.

![Les cinq gestes](GESTES.png)

## Répartition

| Personne | Rôle |
|---|---|
| Participant 1 | Sessions 1 et 2, entraînement des modèles, rapport |
| Participant 2 | Sessions 1 et 2 (images d'entraînement) |
| Participant 3 | Sessions 1 et 2 (images de test) |
| Participant 4 | Sessions 1 et 2 (test complémentaire), puis tests en temps réel avec `app.py` |

## Il vous faut

- Windows, une webcam et [Python](https://www.python.org/downloads/)
- un fond uni derrière la main, d'une couleur bien différente de la peau
- la même main (droite ou gauche) que le participant 1 : demandez-lui laquelle

## Étapes

1. Sur la page GitHub : bouton vert **Code**, puis **Download ZIP**.
2. Clic droit sur le ZIP, puis **Extraire tout**, dans un dossier au chemin court
   comme `C:\gestes`.
3. Double-cliquez sur `COLLECTER.bat`. Tapez votre numéro de participant (2, 3 ou 4),
   puis le numéro de la session (1 ou 2).
4. Si vous acceptez de participer, tapez `o`, puis Entrée.
5. Cliquez sur la fenêtre « Collecte ». Main et corps **hors** du rectangle, appuyez sur `b`.
6. Montrez le poing dans le rectangle et appuyez **une fois** sur `r`. Les photos se
   prennent seules jusqu'à 25. Gardez le geste, mais bougez doucement la main : plus
   près, plus loin, un peu penchée.
7. Le programme passe au geste suivant : changez de geste, **puis** appuyez sur `r`.
8. « Tous les gestes sont finis » : appuyez sur `q`.
9. Faites la session 2 plus tard, avec une autre lumière ou à une autre place.
10. Envoyez **en privé** le fichier `A_RENVOYER_participant_0X.zip` au participant 1.
    Ne le mettez pas sur GitHub.

## En cas de problème

- **Silhouette trouée ou taches blanches :** `r` pour arrêter, retirez la main, puis `b`.
- **Mauvais geste :** `r` pour arrêter, puis `u` pour supprimer la dernière image.
- **Les touches ne répondent pas :** cliquez d'abord sur la fenêtre.
- Ne changez pas les réglages de `preprocessing.py`.
