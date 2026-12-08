# sign-translator

Proiectul nostru de an la APA (UTM, 2026). O aplicație care traduce din limbajul semnelor în text/voce și invers, doar cu camera web a laptopului.

Am făcut-o în echipă: Basoc Damian, Railean Laura (TI-252) și Goncear Cătălina (TI-254). Coordonator: Andrievschi-Bagrin Veronica.

## Ce face

Are două moduri:

**Eu fac semne** – faci semne în fața camerei și ele apar ca text, iar laptopul le și citește cu voce. Merge cu cuvinte (salut, mulțumesc, apă, mâncare, da, nu etc.) și cu litere, ca să poți scrie un nume.

**Eu vorbesc sau scriu** – scrii ceva (sau îl spui la microfon) și un avatar 3D îl arată prin semne. Dacă un cuvânt nu există în dicționar, îl arată literă cu literă.

Câteva lucruri pe care le-am adăugat pe parcurs:
- camera poate arăta doar mâinile, ca să nu apară fața;
- dacă nu e sigur ce semn ai făcut, îți propune 2-3 variante și alegi cu un clic;
- buton de mod silențios, dacă nu vrei să vorbească.

Semnele sunt din ASL (limbajul american), pentru că pentru el am găsit date. Vocabularul e mic (23 de cuvinte + alfabetul), dar pentru o conversație simplă ajunge.

## Cum îl pornești

Cel mai simplu: de la **Releases** descarci `TraducatorSemne.zip`, îl dezarhivezi și pornești `TraducatorSemne.exe`. Nu trebuie Python.

Câteva sfaturi din ce am observat noi:
- merge mult mai bine cu laptopul la încărcător (pe baterie se încetinește);
- stai la vreo 1 m de cameră, cu lumină din față;
- după fiecare semn coboară mâna o secundă, altfel nu știe când s-a terminat semnul;
- microfonul are nevoie de internet (folosește Google).

Din cod:

```
python -m venv venv
venv\Scripts\python.exe -m pip install -r requirements.txt
venv\Scripts\python.exe src\app.py
```

Atenție la versiuni, mediapipe e pretențios: numpy 1.26.4, opencv-python 4.10.0.84, mediapipe 0.10.14, protobuf 4.25.3.

## Cum funcționează (pe scurt)

- MediaPipe găsește 21 de puncte pe fiecare mână;
- literele sunt recunoscute dintr-un singur cadru cu o rețea CNN mică;
- cuvintele (și J, Z, care au mișcare) cu o rețea LSTM pe ultimele 1,6 secunde;
- un cuvânt e acceptat abia când mâna se oprește – așa am scăpat de cuvintele care apăreau singure;
- modelele le-am antrenat cu TensorFlow, dar în aplicație rulează direct cu NumPy, că e mult mai rapid la pornire;
- avatarul e un personaj din MakeHuman, animat după punctele mâinilor și randat în Blender.

Am antrenat pe datele noastre plus setul public Google ISLR de pe Kaggle. Pe persoane pe care modelul nu le-a văzut deloc iese cam 86% la cuvinte și 93% la litere. Mai multe detalii sunt în raport, în `docs/`.

## Ce e în repo

- `src/` – aplicația și toate scripturile (înregistrare date, antrenare, evaluare, avatar);
- `models/` – modelele antrenate;
- `data/` – datele noastre (doar coordonatele mâinilor, fără imagini) și personajul 3D;
- `docs/` – raportul, prezentarea și videoclipul;
- `raport/generator/` – scriptul cu care am generat raportul;
- `results/` – grafice și rezultate.

Setul de pe Kaggle nu e aici (nu avem voie să-l redistribuim), îl găsiți la concursul `asl-signs`. Nici imaginile avatarului nu sunt, că sunt prea multe – sunt în zip-ul de la Releases sau se pot genera din nou cu Blender (`src/sign_output/render_avatar_human.py`).

Ca să faci din nou .exe-ul: `powershell -ExecutionPolicy Bypass -File build_exe.ps1`.
