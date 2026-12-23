@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
py -3 --version >nul 2>&1
if errorlevel 1 (
  echo Python n'est pas installé.
  echo Installez-le depuis https://www.python.org/downloads/ puis relancez ce fichier.
  pause
  exit /b 1
)
if not exist ".venv\pret_collecte.txt" (
  echo Première utilisation : installation en cours, patientez quelques minutes...
  py -3 -m venv .venv
  ".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check opencv-python numpy
  if errorlevel 1 (
    echo L'installation a échoué. Vérifiez votre connexion Internet et relancez.
    pause
    exit /b 1
  )
  echo ok> ".venv\pret_collecte.txt"
)
echo.
choice /c 234 /m "Votre numéro de participant"
set PARTICIPANT=2
if errorlevel 2 set PARTICIPANT=3
if errorlevel 3 set PARTICIPANT=4
choice /c 12 /m "Numéro de la session"
set SESSION=1
if errorlevel 2 set SESSION=2
echo.
echo Participant 0%PARTICIPANT%, session %SESSION%
".venv\Scripts\python.exe" collect_data.py --participant %PARTICIPANT% --session %SESSION%
if not exist "dataset\participant_0%PARTICIPANT%" (
  pause
  exit /b 0
)
powershell -NoProfile -Command "Compress-Archive -Path dataset -DestinationPath 'A_RENVOYER_participant_0%PARTICIPANT%.zip' -Force"
echo.
echo Images enregistrées. Après la session 2, renvoyez en privé le fichier
echo A_RENVOYER_participant_0%PARTICIPANT%.zip
pause
