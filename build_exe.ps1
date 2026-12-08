# Construiește aplicația Windows (dosar cu TraducatorSemne.exe) cu PyInstaller.
# Rulare din dosarul sign-translator:
#     powershell -ExecutionPolicy Bypass -File build_exe.ps1
# Rezultat: dist\TraducatorSemne\TraducatorSemne.exe (+ modelele și imaginile avatarului)
# și dist\TraducatorSemne.zip, gata de pus la GitHub Releases.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\venv\Scripts\python.exe"

# semnele avatarului, gata pregătite (data\avatar_cache.pkl), ca .exe-ul să nu aibă
# nevoie de datele brute
& $py -c "import sys; sys.modules['tensorflow']=None; sys.path[:0]=['src/sign_output','src']; import text_to_sign as t; t.SignAvatar()"

& $py -m PyInstaller --noconfirm --clean --windowed --name TraducatorSemne `
    --paths src --paths src\gesture --paths src\speech --paths src\sign_output `
    --collect-data mediapipe --collect-binaries mediapipe `
    --collect-data speech_recognition --collect-data sounddevice `
    --hidden-import win32com.client --hidden-import pythoncom `
    --exclude-module tensorflow --exclude-module keras --exclude-module jax `
    --exclude-module jaxlib --exclude-module torch --exclude-module sklearn `
    --exclude-module pandas --exclude-module IPython `
    src\app.py

$app = "dist\TraducatorSemne"
New-Item -ItemType Directory -Force "$app\models", "$app\data\avatar3d" | Out-Null
Copy-Item models\*.npz, models\*.txt "$app\models" -Force
Copy-Item data\avatar_cache.pkl "$app\data" -Force
Copy-Item data\avatar3d\frames "$app\data\avatar3d\frames" -Recurse -Force
Copy-Item README.md "$app" -Force -ErrorAction SilentlyContinue

Compress-Archive -Path $app -DestinationPath dist\TraducatorSemne.zip -Force
"GATA: $app\TraducatorSemne.exe"
