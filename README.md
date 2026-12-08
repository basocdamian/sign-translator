# Traducător bidirecțional pentru limbajul semnelor

Proiect de an la **Analiza și Proiectarea Algoritmilor**, Universitatea Tehnică a Moldovei.

**Tema:** Sistem de traducere automată bidirecțională pentru persoane cu deficiențe de auz și vorbire

**Autori:** Basoc Damian (TI-252), Railean Laura (TI-252), Goncear Cătălina (TI-254)
**Coordonator:** Andrievschi-Bagrin Veronica, asist. univ.

Aplicația traduce în ambele sensuri, pe un laptop obișnuit, doar cu o cameră web:

- **„Eu fac semne”**: semnele făcute în fața camerei devin text și voce;
- **„Eu vorbesc sau scriu”**: textul scris sau vorbit devine semne, arătate de un avatar 3D.

## Descărcare și pornire (fără Python)

1. Deschide pagina **Releases** a acestui repository și descarcă `TraducatorSemne.zip`.
2. Dezarhivează fișierul (clic dreapta → *Extrage tot*).
3. Pornește `TraducatorSemne.exe` din dosarul dezarhivat.

Recomandări: încărcătorul conectat, lumină din față, aproximativ 1 m de cameră. După fiecare
semn, mâna se coboară o clipă. Recunoașterea vorbirii are nevoie de internet și de microfon.

## Funcții principale

| Funcție | Detalii |
|---|---|
| Recunoașterea cuvintelor | 23 de cuvinte, rețea LSTM, decizie la sfârșitul semnului |
| Recunoașterea literelor | 24 de litere statice (rețea CNN) și J, Z cu mișcare (LSTM) |
| „Ai vrut să spui?” | când semnul e nesigur, propune 2–3 cuvinte, alese cu un clic |
| Doar mâinile | imaginea camerei arată doar mâinile, fața și fundalul sunt ascunse |
| Voce | mesajul e citit cu voce; buton de **mod silențios** în colțul din dreapta-sus |
| Text → semne | dicționar de 453 de intrări, 247 de semne, nume redate literă cu literă |
| Avatar | om 3D realist (MakeHuman, randat în Blender) sau avatar 2D desenat |
| Microfon | vorbirea în limba română devine text, apoi semne (Google, cu internet) |

## Rezultate

| Indicator | Valoare |
|---|---|
| Acuratețe litere (CNN) | 93,3% |
| Acuratețe cuvinte, persoane nevăzute la antrenare (LSTM) | 86,1% |
| Acuratețe cuvinte, date proprii | 91,7% |
| Cuvinte false în flux continuu (decizie la sfârșitul semnului) | 18,9% → 3,1% |
| Timp de prelucrare pe cadru | ≈ 20 ms (cu încărcătorul conectat) |

Detaliile sunt în raport: [`docs/Raport_proiect_de_an_final.pdf`](docs/Raport_proiect_de_an_final.pdf).

## Structura proiectului

```
src/
  app.py                     aplicația (fereastra cu cele două moduri)
  camera.py                  citirea camerei pe un fir separat
  gesture/                   recunoașterea semnelor: MediaPipe, LSTM, CNN, rulare cu NumPy,
                             înregistrarea datelor proprii, antrenare, vocea (SAPI)
  speech/                    recunoașterea vorbirii și testul de microfon
  sign_output/               text -> semne: dicționar, avatar 2D, export și randare 3D în Blender
  external/                  conversia setului public Google ISLR (Kaggle)
  evaluation/                simularea în flux continuu și figurile pentru raport
models/                      modelele antrenate (.npz pentru aplicație, .keras pentru reantrenare)
data/
  sequences/, letters/       setul de date propriu (doar puncte cheie, fără imagini)
  avatar3d/poses/            pozițiile mâinilor pentru avatarul 3D
  avatar3d/human.blend       personajul 3D (MPFB)
raport/generator/            programele care generează raportul .docx
results/                     rezultatele evaluării și figurile
docs/                        raportul, prezentarea și videoclipul de prezentare
build_exe.ps1                construirea aplicației .exe
```

## Rulare din codul sursă

Necesită Windows 10/11, Python 3.12 și o cameră web.

```bash
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe src\app.py
```

Versiunile importante sunt fixate: numpy 1.26.4, opencv-python 4.10.0.84, mediapipe 0.10.14,
protobuf 4.25.3, tensorflow 2.16.2 (doar pentru reantrenare), pandas 2.2.3.

## Ce nu este inclus în repository

- **Setul de date Google ISLR** (Kaggle): regulile concursului nu permit redistribuirea. Se descarcă
  de pe pagina concursului `asl-signs` și se convertește cu `src/external/convert_kaggle.py`.
- **Imaginile randate ale avatarului 3D** (~10 000 de imagini): sunt incluse în aplicația din Releases
  și pot fi refăcute cu Blender:
  ```bash
  blender --background --python src\sign_output\render_avatar_human.py -- data\avatar3d\human.blend data\avatar3d\poses data\avatar3d\frames
  ```
- Mediul Python (`venv`) și fișierele temporare.

## Reantrenarea modelelor

```bash
venv\Scripts\python.exe src\gesture\record_session.py NUME CUVANT ...
venv\Scripts\python.exe src\gesture\train_combined.py
venv\Scripts\python.exe src\gesture\train_letters.py
```

## Construirea aplicației .exe

```bash
powershell -ExecutionPolicy Bypass -File build_exe.ps1
```

Rezultatul: `dist\TraducatorSemne\TraducatorSemne.exe` și `dist\TraducatorSemne.zip`.

## Surse și licențe folosite

- MediaPipe Hands (Google), Apache 2.0.
- Setul Google – Isolated Sign Language Recognition (Kaggle), doar pentru antrenare.
- MPFB / MakeHuman (GPL-3.0) și pachetul `makehuman_system_assets` (CC0) pentru personajul 3D.
- Blender pentru randarea avatarului.
