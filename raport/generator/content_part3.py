"""Capitolele 4 (implementarea) și 5 (interfața grafică)."""
from report_engine import C, L

F = "results/figuri_final/"


def capitolul4(r):
    r.chapter_title("Implementarea algoritmilor")
    r.text(
        "Capitolul descrie implementarea sistemului: tehnologiile folosite, structura "
        "programului, antrenarea modelelor, rularea lor în timp real și generarea avatarului. "
        "Fragmentele de cod principale sunt incluse în anexe."
    )
    r.section("4.1 Tehnologiile și structura sistemului")
    f = r.next_fig()
    r.text(
        "Sistemul a fost scris în limbajul Python 3 {python}. Pentru captarea imaginii și "
        "desenarea avatarului 2D a fost folosită biblioteca OpenCV {opencv}, pentru detectarea "
        "mâinii MediaPipe {mediapipe}, pentru antrenarea rețelelor TensorFlow cu interfața Keras "
        "{tensorflow}, pentru calculul numeric NumPy {numpy}, iar pentru împărțirea datelor și "
        "calculul indicatorilor scikit-learn {sklearn}. Interfața grafică este realizată cu "
        "Tkinter, biblioteca standard a limbajului. Versiunile bibliotecilor au fost fixate, "
        "deoarece MediaPipe și TensorFlow sunt sensibile la versiunile NumPy și Protobuf.",
        f"Arhitectura generală a sistemului este prezentată în figura {f}. Partea de sus "
        f"corespunde direcției semne–text, iar partea de jos direcției text–semne. Cele două "
        f"direcții sunt independente și împart doar reprezentarea datelor și fereastra "
        f"aplicației.",
    )
    r.figure(F + "f_arhitectura.png", "Arhitectura sistemului de traducere bidirecțională",
             width_cm=17.0)
    t = r.next_tab()
    r.text(
        "În direcția semne–text, cadrul primit de la cameră trece prin detectarea mâinii și "
        "normalizare, apoi este clasificat de rețeaua CNN, în modul litere, sau adăugat la "
        "fereastra rețelei LSTM, în modul cuvinte. Algoritmul de decizie transformă predicțiile "
        "în cuvinte, care sunt afișate și rostite. În direcția text–semne, mesajul tastat sau "
        f"rostit este împărțit în semne și redat de avatar. Modulele programului sunt descrise "
        f"în tabelul {t}.",
    )
    r.table("Modulele principale ale programului",
            ["Fișierul", "Rolul"],
            [["app.py", "fereastra aplicației și cele două moduri"],
             ["camera.py", "citirea camerei pe un fir separat"],
             ["word_recognizer.py", "recunoașterea cuvintelor și decizia"],
             ["letter_recognizer.py", "recunoașterea literelor, inclusiv J și Z"],
             ["numpy_models.py", "rularea rețelelor fără TensorFlow"],
             ["text_to_sign.py", "dicționarul și avatarul 2D"],
             ["render_avatar3d.py", "randarea avatarului 3D în Blender"],
             ["speech_output.py, speech_to_text.py", "vocea și microfonul"],
             ["train_combined.py, train_letters.py", "antrenarea rețelelor"],
             ["simulate_stream.py, make_figures_final.py", "evaluarea sistemului"]],
            widths_cm=[7.5, 9.5])
    r.text(
        "Datele sunt organizate în dosare separate: data/sequences pentru secvențele proprii, "
        "data/letters pentru litere, data/external pentru datele convertite din setul Kaggle și "
        "data/avatar3d pentru pozițiile și cadrele avatarului 3D. Modelele antrenate se află în "
        "dosarul models, iar rezultatele evaluării în dosarul results. Această separare permite "
        "reantrenarea modelelor fără modificarea aplicației.",
    )
    r.section("4.2 Antrenarea modelelor")
    r.text(
        "Rețeaua pentru litere a fost antrenată pe 80% din cadrele fiecărei litere, iar restul "
        "de 20% a fost păstrat pentru test. Împărțirea s-a făcut cronologic, nu aleator: "
        "ultimele cadre ale fiecărei înregistrări au fost folosite pentru test. O împărțire "
        "aleatoare ar fi pus în test cadre aproape identice cu cele de antrenare, iar "
        "acuratețea ar fi fost supraestimată. Antrenarea a folosit algoritmul Adam, loturi de "
        "32 de exemple și cel mult 60 de epoci, cu oprire timpurie când eroarea pe datele de "
        "validare nu a mai scăzut timp de 8 epoci.",
        "Rețeaua pentru cuvinte a fost antrenată pe setul combinat. Din setul Kaggle au fost "
        "păstrate pentru test toate exemplele a trei persoane, iar din setul propriu 20% din "
        "secvențe, alese stratificat pe clase. La datele de antrenare au fost adăugate "
        "variantele augmentate ale secvențelor proprii și cele 4 000 de ferestre generate pentru "
        "clasa NIMIC. Deoarece clasele au numere foarte diferite de exemple, fiecărei clase i "
        "s-a atribuit o pondere invers proporțională cu frecvența ei, astfel încât clasele mici "
        "să nu fie ignorate.",
        f"Funcția de cost minimizată este entropia încrucișată ponderată, dată de formula "
        f"{r.next_eq()}.",
    )
    eq = r.formula("L = − (1/N) Σ_{n=1}^{N} α_{y_n} · log P(y_{n} | x_{n})")
    r.text(
        f"În formula {eq}, N este numărul de exemple dintr-un lot, y_n este clasa reală a "
        "exemplului n, P(y_n | x_n) este probabilitatea prezisă pentru această clasă, iar "
        "α este ponderea clasei. Antrenarea a folosit algoritmul Adam {adam}, loturi de 64 de "
        "exemple și cel mult 60 de epoci, cu oprire timpurie după 6 epoci fără îmbunătățire și "
        "revenire la cele mai bune ponderi. Stratul Dropout {dropout} reduce riscul ca rețeaua "
        "să memoreze exemplele în loc să învețe trăsături generale.",
        "Înainte de fiecare reantrenare, modelul anterior este copiat într-un dosar de rezervă, "
        "iar la sfârșit programul scrie un fișier de rezultate cu indicatorii pe fiecare clasă, "
        "matricea de confuzie și un test separat pe ferestre cu mâna nemișcată. Astfel, fiecare "
        "versiune a modelului poate fi comparată cu cea precedentă, iar o versiune mai slabă "
        "poate fi înlocuită cu cea veche.",
        "Antrenarea s-a făcut pe procesorul laptopului, fără placă grafică. Rețeaua pentru "
        "litere se antrenează în câteva minute, iar rețeaua pentru cuvinte, pe setul combinat, "
        "în câteva zeci de minute. Timpul relativ mic a permis mai multe iterații, în care au fost "
        "încercate diferite dimensiuni ale rețelei, ferestre de timp și metode de completare a "
        "ferestrelor.",
    )
    r.section("4.3 Inferența cu NumPy și optimizarea vitezei")
    r.text(
        "Primele versiuni ale aplicației foloseau biblioteca TensorFlow și pentru clasificare. "
        "Acest lucru avea două dezavantaje. Încărcarea bibliotecii la pornire dura mult, iar "
        "apelul de predicție pentru un singur exemplu avea un cost fix mare, comparativ cu "
        "calculul propriu-zis al unei rețele atât de mici. Pentru a elimina aceste costuri, "
        "rețelele antrenate au fost rescrise pentru execuție directă cu NumPy {numpy}.",
        "După antrenare, ponderile fiecărui strat sunt exportate într-un fișier .npz. Modulul "
        "numpy_models.py citește acest fișier și implementează straturile necesare: convoluția "
        "unidimensională cu completare, celula LSTM cu ordinea porților folosită de Keras, "
        "stratul dens și funcțiile de activare. Rezultatele au fost comparate cu cele ale "
        "modelului Keras pe aceleași intrări, iar diferența maximă a fost de ordinul 5 · 10⁻⁷, "
        "adică practic zero. Codul modulului este prezentat în Anexa B.",
        "Biblioteca MediaPipe încearcă la încărcare să importe TensorFlow, chiar dacă nu îl "
        "folosește pentru detectarea mâinii. Pentru ca aplicația să nu încarce această "
        "bibliotecă, la pornire TensorFlow este marcat ca indisponibil, iar MediaPipe continuă "
        "fără el. O altă optimizare a fost limitarea bibliotecii de algebră liniară la un singur "
        "fir de execuție. Pentru matrice mici, sincronizarea mai multor fire costa mai mult "
        "decât calculul, iar după limitare timpul unei predicții LSTM a scăzut de la circa 24 ms "
        "la circa 2,5 ms. În versiunea finală, măsurată în capitolul 6, predicția durează sub "
        "1 ms.",
        "Camera este citită pe un fir de execuție separat. Firul principal, care desenează "
        "interfața, primește doar cadrele noi și nu așteaptă niciodată după cameră. Dacă "
        "camera nu poate fi deschisă, firul încearcă din nou o dată pe secundă, fără să încarce "
        "procesorul. Astfel interfața rămâne fluidă chiar și atunci când camera funcționează "
        "lent sau este folosită de alt program.",
    )
    r.section("4.4 Generarea avatarului 2D și 3D")
    f = r.next_fig()
    r.text(
        "Avatarul 2D este desenat direct în aplicație cu OpenCV. Corpul, capul și brațele sunt "
        "forme geometrice simple, iar mâinile sunt desenate din cele 21 de puncte ale fiecărui "
        "cadru. Pentru a da impresia de adâncime, fiecare segment al degetelor este colorat "
        "mai închis sau mai deschis în funcție de coordonata z, iar segmentele mai apropiate "
        "sunt desenate peste cele mai depărtate. Poziția mâinilor din setul Kaggle este adusă "
        "la corpul avatarului folosind punctele nasului și ale umerilor persoanei înregistrate.",
        "Textul de deasupra avatarului, care arată cuvântul curent, era inițial redesenat la "
        "fiecare cadru și consuma circa 37 ms. Prin desenarea textului o singură dată și "
        "păstrarea lui într-o imagine separată, timpul de desenare a scăzut semnificativ. "
        "Animația este sincronizată cu ceasul sistemului: la fiecare pas se calculează câte "
        "cadre ar fi trebuit afișate până în acel moment și se sar cele rămase în urmă, astfel "
        "încât semnul are mereu viteza reală.",
        "Avatarul 3D a fost realizat în programul Blender {blender}, rulat automat, fără "
        "interfață grafică. Un script Python construiește un manechin din forme simple: "
        "cilindri pentru brațe și degete, sfere pentru articulații și o palmă modelată. Pentru "
        "fiecare cadru al fiecărui semn, scriptul poziționează articulațiile după punctele "
        "cheie, iar motorul de randare EEVEE produce o imagine de 640 × 480 de pixeli. "
        f"Câteva cadre randate sunt prezentate în figura {f}.",
    )
    r.figure(F + "f_avatar3d_cadre.png", "Cadre ale avatarului 3D randate în Blender",
             width_cm=13.5)
    r.text(
        "Randarea tuturor celor 247 de semne și a literelor a durat câteva ore, dar se face o "
        "singură dată. Aplicația nu calculează nimic în timpul afișării, ci doar citește "
        "imaginile salvate, deci avatarul 3D rulează la fel de fluid ca cel 2D. Utilizatorul "
        "poate alege între cele două variante: avatarul 3D arată mai natural, iar cel 2D "
        "funcționează și pentru semne noi, adăugate fără o nouă randare.",
    )
    r.section("4.5 Sinteza și recunoașterea vocii")
    r.text(
        "Pentru rostirea mesajelor a fost folosită interfața de sinteză vocală a sistemului de "
        "operare Windows (SAPI) {sapi}, accesată prin biblioteca pywin32. Sinteza rulează "
        "asincron, deci aplicația nu se blochează cât timp se rostește un cuvânt. Fiecare "
        "cuvânt recunoscut poate fi rostit imediat, iar butonul „Citește mesajul” rostește tot "
        "mesajul construit. Se folosește vocea implicită a sistemului, deci pentru o pronunție "
        "corectă a cuvintelor românești este suficientă instalarea unei voci românești în "
        "setările Windows, fără modificarea programului.",
        "Pentru recunoașterea vorbirii a fost folosită biblioteca SpeechRecognition {speechrec}, "
        "cu serviciul Google pentru limba română. Sunetul este înregistrat de la microfon cu "
        "biblioteca sounddevice, până când urmează 0,8 secunde de liniște, apoi este trimis "
        "serviciului, care returnează textul. Textul obținut este trecut prin același algoritm "
        "ca un mesaj tastat și redat de avatar.",
        "Recunoașterea vorbirii are nevoie de conexiune la internet și de un microfon "
        "funcțional. Ascultarea are loc pe un fir de execuție separat, iar rezultatul este "
        "transmis interfeței printr-o coadă de mesaje. Dacă microfonul lipsește, nu se aude "
        "nimic sau nu există conexiune, aplicația afișează un mesaj clar și propune tastarea "
        "mesajului. Astfel, defectarea unei componente externe nu blochează restul aplicației.",
        "Alegerea unor servicii existente pentru voce, în locul unor modele proprii, a fost "
        "intenționată. Sinteza și recunoașterea vorbirii sunt probleme rezolvate bine de "
        "soluțiile disponibile, iar efortul proiectului a fost concentrat pe partea specifică, "
        "adică recunoașterea și generarea semnelor.",
    )


def capitolul5(r):
    r.chapter_title("Interfața grafică a aplicației")
    r.text(
        "Capitolul prezintă interfața grafică și principiile după care a fost proiectată. "
        "Interfața are două moduri, corespunzătoare celor două direcții de traducere, între "
        "care se trece printr-un singur clic."
    )
    r.section("5.1 Principiile de proiectare accesibilă")
    r.text(
        "Utilizatorii aplicației sunt persoane cu deficiențe de auz sau de vorbire și "
        "interlocutorii lor, care pot avea niveluri diferite de experiență cu calculatorul. De "
        "aceea interfața a fost proiectată după principii de accesibilitate inspirate din "
        "ghidurile WCAG {wcag}. Textul este mare și contrastant, culorile au roluri constante, "
        "iar toate acțiunile pot fi făcute cu mouse-ul, prin butoane mari, fără combinații de "
        "taste.",
        "Fundalul este închis, pentru ca imaginea camerei și avatarul să iasă în evidență, iar "
        "textul principal este alb sau galben. Culoarea verde arată că sistemul vede mâna sau "
        "că un semn este recunoscut sigur, galbenul marchează acțiunea principală, iar roșul "
        "marchează ștergerea. Informația importantă nu este transmisă doar prin culoare, ci "
        "este însoțită de text, de exemplu „Mâna e vizibilă” sau „Nu văd mâna”.",
        "O altă regulă a fost ca interfața să arate mereu ce face sistemul. În modul semne, o "
        "bară arată cât de sigur este modelul pe semnul văzut, iar cuvintele acceptate apar "
        "imediat în mesaj. În modul text, cuvântul care se arată este scris deasupra și "
        "dedesubtul avatarului, iar cuvintele redate literă cu literă sunt semnalate separat. "
        "Utilizatorul poate astfel înțelege de ce sistemul a ales un anumit rezultat.",
        "Erorile pot fi corectate ușor. Butonul „Anulează ultimul” elimină ultimul cuvânt sau "
        "ultima literă, iar „Șterge tot” golește mesajul. Avatarul poate repeta mesajul și "
        "poate fi încetinit la jumătate din viteză, ceea ce este util pentru persoanele care "
        "abia învață semnele. Mesajele rapide permit afișarea celor mai folosite cuvinte "
        "printr-un singur clic, fără tastare.",
    )
    r.section("5.2 Modul „Eu fac semne”")
    f = r.next_fig()
    r.text(
        f"Primul mod este destinat persoanei care folosește limbajul semnelor. Fereastra "
        f"acestui mod este prezentată în figura {f}. În stânga se află imaginea camerei, în "
        f"care sunt desenate punctele detectate ale mâinii, iar în dreapta semnul văzut, bara de "
        f"siguranță, mesajul construit și butoanele. Pentru protecția datelor personale, în "
        f"capturile din raport imaginea camerei a fost înlocuită cu un dreptunghi gri.",
    )
    r.figure(F + "ui_cuvinte.png", "Modul „Eu fac semne”, recunoașterea cuvintelor", width_cm=12.0)
    f = r.next_fig()
    r.text(
        "În captură, mesajul „Bună ziua Mulțumesc Apă” a fost construit din trei semne, iar "
        "ultimul semn este recunoscut cu o siguranță mare, indicată de bara verde. Utilizatorul "
        "execută semnele unul după altul, iar fiecare cuvânt este adăugat la sfârșitul "
        "semnului și, dacă opțiunea este activă, rostit imediat. Opțiunea de corecție a luminii "
        "activează egalizarea CLAHE descrisă în capitolul 3.",
        f"Pentru nume și cuvinte fără semn propriu se folosește submodul „Litere”, prezentat în "
        f"figura {f}. Literele recunoscute se adaugă la cuvântul curent, marcat cu o liniuță "
        f"jos, iar butonul „Gata cuvântul” îl adaugă la mesaj.",
    )
    r.figure(F + "ui_litere.png", "Modul „Eu fac semne”, scrierea literă cu literă", width_cm=12.0)
    r.text(
        "Sub butoane este afișat un sfat cu lista literelor cunoscute. Literele statice se "
        "acceptă după ce sunt ținute o clipă, iar J și Z după terminarea mișcării. O literă se "
        "poate repeta, de exemplu în numele „Anna”, dacă mâna își schimbă forma între cele două "
        "litere sau dacă litera este ținută mai mult de o secundă. Mesajul construit în ambele "
        "submoduri poate fi citit cu voce în orice moment.",
    )
    r.section("5.3 Modul „Eu vorbesc sau scriu”")
    f = r.next_fig()
    r.text(
        f"Al doilea mod este destinat persoanei auzitoare. În stânga se află câmpul pentru "
        f"mesaj, butoanele de control și mesajele rapide, iar în dreapta avatarul. Modul cu "
        f"avatarul 3D, care arată semnul „mulțumesc”, este prezentat în figura {f}.",
    )
    r.figure(F + "ui_avatar3d.png", "Modul „Eu vorbesc sau scriu” cu avatarul 3D", width_cm=12.0)
    f = r.next_fig()
    r.text(
        "Mesajul poate fi tastat și trimis cu tasta Enter sau cu butonul „Arată semnele”, "
        "poate fi rostit după apăsarea butonului verde sau poate fi ales din mesajele rapide. "
        "În timpul animației, cuvântul curent este scris în colțul de sus, iar întregul mesaj "
        f"sub avatar. Aceeași fereastră, cu avatarul 2D, este prezentată în figura {f}.",
    )
    r.figure(F + "ui_avatar2d.png", "Modul „Eu vorbesc sau scriu” cu avatarul 2D", width_cm=12.0)
    r.text(
        "Avatarul 2D este util mai ales pentru semnele pentru care nu există cadre 3D randate. "
        "Trecerea dintre cele două variante se face cu butonul „Avatar”, iar viteza se schimbă "
        "cu butonul „Viteza semnelor”. Când un cuvânt nu există în dicționar, avatarul îl "
        "arată literă cu literă, iar în colțul din dreapta apare litera curentă, scrisă mare, "
        "pentru ca interlocutorul să poată urmări mai ușor. Mesajul de stare de sub butoane "
        "arată ce cuvinte au fost redate literă cu literă.",
        "Ambele moduri folosesc aceeași fereastră, cu dimensiunea de 1220 × 900 de pixeli, care "
        "încape pe ecranele obișnuite ale laptopurilor. Trecerea de la un mod la altul nu "
        "repornește camera și nu pierde mesajul construit, deci conversația poate continua "
        "natural, cu replici alternative ale celor doi interlocutori.",
    )
