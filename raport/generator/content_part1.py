"""Introducere, capitolul 1 (formularea problemei) și capitolul 2 (datele problemei)."""
from report_engine import C, L, R

F = "results/figuri_final/"


def introducere(r):
    r.chapter_title("Introducere", numbered=False)
    r.text(
        "Comunicarea dintre persoanele cu deficiențe de auz și persoanele auzitoare rămâne o "
        "problemă practică, prezentă în fiecare zi la medic, la ghișeu, la școală sau în "
        "transport. Majoritatea auzitorilor nu cunosc limbajul mimico-gestual, iar interpreții "
        "calificați sunt puțini și nu pot fi prezenți la fiecare conversație. În astfel de "
        "situații se recurge la scris pe hârtie sau pe telefon, ceea ce încetinește dialogul și "
        "nu este firesc pentru o persoană a cărei primă limbă este cea a semnelor.",
        "Organizația Mondială a Sănătății estimează că peste 1,5 miliarde de oameni trăiesc cu "
        "un anumit grad de pierdere a auzului, dintre care aproximativ 430 de milioane au nevoie "
        "de reabilitare {who}. Federația Mondială a Surzilor menționează circa 70 de milioane "
        "de persoane surde, care folosesc peste 300 de limbaje ale semnelor {wfd}. Convenția ONU "
        "privind drepturile persoanelor cu dizabilități {crpd} și Legea nr. 60/2012 privind "
        "incluziunea socială a persoanelor cu dizabilități {lege60} recunosc dreptul acestor "
        "persoane la accesul egal la informație și comunicare. Instrumentele tehnice care "
        "reduc bariera de comunicare au, prin urmare, și o justificare socială, nu doar una "
        "tehnologică.",
        "Progresele din ultimii ani în vederea artificială fac posibilă recunoașterea gesturilor "
        "cu o cameră web obișnuită. Biblioteci precum MediaPipe {mediapipe} determină în timp "
        "real poziția încheieturii și a degetelor, iar rețelele neuronale pot învăța să asocieze "
        "aceste poziții cu semne concrete. În sens invers, textul sau vorbirea pot fi transformate "
        "în semne afișate de un personaj animat (avatar). Combinarea celor două direcții într-o "
        "singură aplicație permite un dialog în ambele sensuri.",
        "Scopul proiectului este elaborarea unui sistem de traducere automată bidirecțională "
        "pentru persoane cu deficiențe de auz și vorbire. În prima direcție, sistemul recunoaște "
        "semnele executate în fața camerei și le transformă în text și voce. În a doua direcție, "
        "sistemul primește un mesaj scris sau rostit și îl redă prin semne, cu ajutorul unui "
        "avatar 2D sau 3D. Toate prelucrările se fac local, pe un calculator obișnuit, fără "
        "echipamente speciale.",
        "Pentru atingerea scopului au fost stabilite următoarele obiective: analiza domeniului și "
        "a soluțiilor existente; formularea problemei și definirea datelor; colectarea unui set "
        "de date propriu și integrarea unui set de date public; alegerea și argumentarea "
        "algoritmilor de recunoaștere; implementarea și antrenarea modelelor; realizarea "
        "direcției text–semne cu avatar; dezvoltarea unei interfețe grafice accesibile; "
        "evaluarea sistemului prin indicatori cantitativi și analiza limitărilor.",
        "Vocabularul recunoscut a fost limitat la cuvinte utile într-o conversație de bază, de "
        "exemplu salutul, mulțumirea, cererea de ajutor, apa, mâncarea, toaleta sau durerea. "
        "Pentru nume și cuvinte care nu au semn propriu se folosește alfabetul dactil, adică "
        "scrierea literă cu literă. Semnele provin din limbajul american al semnelor (ASL), "
        "deoarece pentru acesta există seturi de date publice mari, iar metodele dezvoltate pot "
        "fi transferate ulterior la limbajul mimico-gestual folosit în Republica Moldova.",
        "Raportul este structurat în șase capitole. Primul capitol descrie problema și soluțiile "
        "existente. Al doilea capitol definește datele cu care lucrează sistemul. Al treilea "
        "capitol prezintă algoritmii aleși și argumentarea alegerii lor, inclusiv complexitatea "
        "acestora. Capitolele patru și cinci descriu implementarea și interfața grafică, iar "
        "capitolul șase analizează rezultatele obținute. Codul principal este inclus în anexe.",
    )


def capitolul1(r):
    r.chapter_title("Formularea problemei")
    r.text(
        "Acest capitol descrie contextul în care apare problema, analizează câteva soluții "
        "existente și formulează problema într-o formă abstractă, care poate fi rezolvată prin "
        "algoritmi. La final sunt stabilite cerințele pe care sistemul trebuie să le îndeplinească."
    )
    r.section("1.1 Comunicarea persoanelor cu deficiențe de auz și vorbire")
    r.text(
        "Limbajele semnelor sunt limbi naturale, cu vocabular și gramatică proprie, și nu o "
        "simplă traducere gestuală a limbii vorbite. Primul studiu lingvistic sistematic, "
        "realizat de W. Stokoe pentru limbajul american al semnelor, a arătat că fiecare semn "
        "poate fi descris prin câțiva parametri: forma mâinii, locul în care se execută, "
        "mișcarea și orientarea palmei {stokoe}. Ulterior s-a adăugat și expresia feței, care "
        "poate schimba sensul unui semn sau tipul propoziției.",
        "Din punctul de vedere al recunoașterii automate, acești parametri au consecințe "
        "directe. Forma mâinii și orientarea palmei pot fi observate într-un singur cadru video, "
        "în timp ce mișcarea are nevoie de o succesiune de cadre. De aceea literele statice ale "
        "alfabetului dactil pot fi clasificate dintr-o singură imagine, iar cuvintele cu mișcare "
        "cer analiza unei secvențe. Literele J și Z ale alfabetului american se execută prin "
        "desenarea literei în aer, deci se comportă ca un cuvânt cu mișcare, nu ca o literă "
        "statică {lifeprint}.",
        "O altă particularitate este viteza. O persoană care folosește fluent limbajul semnelor "
        "execută semnele unul după altul, fără pauze lungi, iar trecerea de la un semn la altul "
        "este fluidă. Un sistem de recunoaștere trebuie să decidă singur unde se termină un semn "
        "și unde începe următorul, fără ca utilizatorul să apese un buton pentru fiecare cuvânt. "
        "Această problemă a segmentării este una dintre cele mai dificile în domeniu {koller}.",
        "Pentru persoana auzitoare care răspunde, situația este inversă: ea vorbește sau scrie, "
        "iar mesajul trebuie redat prin semne. Afișarea unui text nu este întotdeauna suficientă, "
        "deoarece pentru multe persoane surde din naștere limba scrisă este a doua limbă, "
        "însușită mai greu. Redarea prin semne, chiar și pentru un vocabular limitat, face "
        "răspunsul mai ușor de înțeles și arată respect pentru limba interlocutorului.",
        "Contextul de utilizare impune și cerințe practice. Aplicația trebuie să funcționeze pe "
        "un laptop obișnuit, cu camera integrată, să pornească repede și să răspundă fără "
        "întârzieri vizibile. Interfața trebuie să fie ușor de folosit de persoane fără "
        "pregătire tehnică, cu butoane mari, contrast ridicat și text clar. Aceste cerințe au "
        "influențat alegerea algoritmilor la fel de mult ca acuratețea.",
    )
    r.section("1.2 Analiza soluțiilor existente")
    t = r.next_tab()
    r.text(
        "Soluțiile existente pot fi împărțite în trei grupe: sisteme bazate pe mănuși cu "
        "senzori, sisteme bazate pe camere speciale și sisteme care folosesc o cameră "
        "obișnuită. Mănușile cu senzori de flexiune și accelerometre măsoară exact poziția "
        "degetelor, dar sunt incomode, costisitoare și nu captează poziția mâinii față de corp. "
        "Camerele de adâncime oferă informații tridimensionale, însă nu sunt disponibile pe "
        "majoritatea calculatoarelor personale.",
        "Dintre produsele comerciale pot fi menționate SignAll, care folosește mai multe camere "
        "și un mediu controlat pentru traducerea din limbajul american al semnelor {signall}, "
        "și Hand Talk, o aplicație mobilă care traduce textul și vorbirea în semne prin "
        "intermediul unui avatar 3D {handtalk}. Primul sistem acoperă direcția semne–text, al "
        "doilea direcția text–semne. Niciunul nu este gândit pentru limba română și niciunul "
        "nu combină ambele direcții într-o aplicație desktop ușoară.",
        "În cercetare, recunoașterea semnelor a evoluat de la metode bazate pe trăsături "
        "construite manual și modele Markov ascunse la rețele neuronale convoluționale și "
        "recurente, iar în ultimii ani la modele de tip Transformer {koller}. Concursul Google "
        "Isolated Sign Language Recognition, organizat pe platforma Kaggle, a pus la dispoziție "
        "un set mare de semne izolate, extrase deja sub formă de puncte cheie cu MediaPipe "
        "{kaggle}. Acest set a demonstrat că recunoașterea pe baza punctelor cheie, fără "
        "imaginea propriu-zisă, poate atinge rezultate bune și poate rula pe dispozitive mobile.",
        f"Comparația principalelor caracteristici ale soluțiilor analizate este prezentată în "
        f"tabelul {t}. Criteriile alese sunt cele importante pentru contextul proiectului: "
        f"echipamentul necesar, direcțiile de traducere acoperite și posibilitatea de a rula "
        f"local pe un calculator obișnuit.",
    )
    r.table("Comparația soluțiilor existente",
            ["Soluția", "Echipament", "Direcții", "Local, fără internet"],
            [["Mănuși cu senzori", "mănuși speciale", "semne → text", "da"],
             ["SignAll", "mai multe camere", "semne → text", "da"],
             ["Hand Talk", "telefon", "text → semne", "parțial"],
             ["Sistemul propus", "cameră web", "ambele direcții", "da (fără STT)"]],
            widths_cm=[4.5, 4.0, 4.0, 4.5])
    r.text(
        "Din tabel rezultă că locul liber este un sistem care folosește doar o cameră web, "
        "acoperă ambele direcții și rulează local. Recunoașterea vocii este singura componentă "
        "care folosește un serviciu online, iar aplicația rămâne utilizabilă și fără ea, "
        "deoarece mesajul poate fi tastat. Pe baza acestei analize a fost formulată problema "
        "din subcapitolul următor."
    )
    r.section("1.3 Abstractizarea problemei și cerințele sistemului")
    r.text(
        "Situația reală descrisă mai sus poate fi redusă la două probleme de calcul. Prima este "
        "o problemă de clasificare a secvențelor: la fiecare moment t sistemul primește un "
        "vector de trăsături x_t, care descrie poziția mâinilor într-un cadru video, iar din "
        "șirul acestor vectori trebuie obținut șirul de cuvinte executate. A doua problemă este "
        "una de sinteză: dintr-un șir de cuvinte trebuie generat un șir de poziții ale "
        "mâinilor și brațelor, care, desenat cadru cu cadru, reprezintă semnele corespunzătoare.",
        "Prima problemă se descompune în trei subprobleme. Detectarea mâinii transformă imaginea "
        "într-un set de 21 de puncte pentru fiecare mână. Clasificarea atribuie unei ferestre de "
        "cadre o probabilitate pentru fiecare cuvânt din vocabular. Segmentarea decide în ce "
        "momente fereastra conține un semn complet și când rezultatul clasificării trebuie "
        "adăugat la mesaj. Pentru literele statice clasificarea se face pe un singur cadru, iar "
        "segmentarea se reduce la verificarea faptului că forma mâinii a fost ținută un timp "
        "minim.",
        "A doua problemă se descompune în trei pași: transformarea textului în unități de semn "
        "(cuvinte cunoscute sau litere), alegerea unei secvențe de mișcare pentru fiecare unitate "
        "și legarea secvențelor prin tranziții line. Rezultatul este afișat de un avatar, iar "
        "fiecare semn este însoțit de cuvântul românesc corespunzător, pentru ca și persoana "
        "care nu cunoaște semnele să urmărească ce se arată.",
        "Pe lângă cerințele funcționale, sistemul trebuie să respecte câteva cerințe "
        "nefuncționale. Timpul de prelucrare a unui cadru trebuie să fie mai mic decât intervalul "
        "dintre două cadre ale camerei, adică sub aproximativ 33 ms la 30 de cadre pe secundă. "
        "Numărul de cuvinte false, adăugate fără ca utilizatorul să fi făcut un semn, trebuie să "
        "fie cât mai mic, deoarece acestea sunt mai deranjante decât un cuvânt ratat, care poate "
        "fi repetat. Aplicația trebuie să funcționeze în condiții obișnuite de iluminare și cu "
        "persoane care nu au participat la colectarea datelor.",
        "Cerințele principale ale sistemului sunt:",
    )
    r.dash_list(["cameră web obișnuită", "ambele direcții", "timp real",
                 "puține cuvinte false", "interfață accesibilă", "funcționare locală"])
    r.text(
        "Aceste cerințe au fost folosite ca criterii la alegerea algoritmilor, descrisă în "
        "capitolul 3, și la evaluarea finală din capitolul 6. Înainte de alegerea algoritmilor "
        "este necesară însă descrierea precisă a datelor cu care lucrează sistemul."
    )


def capitolul2(r):
    r.chapter_title("Datele problemei")
    r.text(
        "Capitolul definește datele de intrare și de ieșire ale sistemului, modul în care un "
        "gest este reprezentat numeric și seturile de date folosite la antrenare. Sunt descrise "
        "setul de date propriu, setul public Google ISLR și prelucrările care leagă datele de "
        "soluția problemei."
    )
    r.section("2.1 Reprezentarea gestului prin puncte cheie")
    f = r.next_fig()
    r.text(
        "Datele de intrare ale sistemului sunt cadrele video primite de la camera web, cu "
        "rezoluția de 640 × 480 de pixeli. O imagine conține 921 600 de valori, dintre care cele "
        "mai multe descriu fundalul, hainele sau fața persoanei. Pentru recunoașterea semnelor "
        "contează doar poziția mâinilor, de aceea imaginea este înlocuită cu un set mic de "
        "puncte cheie, determinate de MediaPipe Hands {mediapipe}.",
        f"Pentru fiecare mână detectată, MediaPipe returnează 21 de puncte, prezentate în "
        f"figura {f}. Punctul 0 corespunde încheieturii, iar celelalte puncte corespund "
        f"articulațiilor și vârfurilor celor cinci degete. Fiecare punct are trei coordonate: "
        f"x și y, raportate la lățimea și înălțimea imaginii, și z, o estimare a adâncimii "
        f"față de încheietură.",
    )
    r.figure(F + "f_puncte_mana.png", "Cele 21 de puncte cheie ale mâinii determinate de MediaPipe",
             width_cm=9.5)
    r.text(
        "Coordonatele brute depind de locul în care se află mâna în imagine și de distanța "
        "până la cameră. Același semn, executat mai la stânga sau mai aproape de cameră, ar avea "
        "coordonate complet diferite. Pentru a elimina această dependență, punctele sunt "
        "normalizate: din fiecare punct se scade poziția încheieturii, apoi toate coordonatele "
        "se împart la cea mai mare distanță din planul imaginii dintre încheietură și un alt "
        f"punct al mâinii. Normalizarea este descrisă de formula {r.next_eq()}.",
    )
    eq = r.formula("p'_{i} = (p_{i} − p_{0}) / max_{j} ‖(p_{j} − p_{0})_{xy}‖,  i = 0, …, 20")
    r.text(
        f"În formula {eq}, p_i este vectorul coordonatelor punctului i, p_0 este punctul "
        "încheieturii, iar numitorul este distanța maximă, măsurată doar pe axele x și y, dintre "
        "încheietură și celelalte puncte. După normalizare, forma mâinii este descrisă de 63 de "
        "valori (21 de puncte × 3 coordonate), care nu depind de poziția și de mărimea mâinii "
        "în imagine.",
        "Pentru litere sunt suficiente aceste 63 de valori ale unei singure mâini. Pentru cuvinte "
        "contează și locul în care se execută semnul, de exemplu la gură pentru „a mânca” sau la "
        "bărbie pentru „mulțumesc”. De aceea, pentru fiecare mână se păstrează și poziția "
        "încheieturii în imagine (trei valori), iar vectorul unui cadru conține 2 × (63 + 3) = 132 "
        "de valori. Dacă o mână nu este vizibilă, valorile ei sunt zero. Ordinea este fixă: "
        "mai întâi mâna dreaptă, apoi cea stângă.",
        "Ieșirea sistemului în prima direcție este un șir de cuvinte, afișat ca text și rostit. "
        "Ieșirea în a doua direcție este un șir de cadre ale avatarului, fiecare cadru fiind "
        "calculat dintr-un vector de puncte de același tip. Astfel, aceeași reprezentare prin "
        "puncte cheie este folosită atât la recunoaștere, cât și la sinteza semnelor.",
    )
    r.section("2.2 Setul de date propriu")
    t = r.next_tab()
    r.text(
        "Setul de date propriu a fost înregistrat cu camera integrată a unui laptop, prin două "
        "programe scrise în cadrul proiectului. Programul pentru litere afișează litera care "
        "trebuie arătată, așteaptă câteva secunde, apoi salvează câte 150 de cadre normalizate "
        "pentru fiecare literă. Programul pentru cuvinte înregistrează secvențe de 30 de cadre, "
        "câte o secvență pentru fiecare execuție a semnului, cu o pauză scurtă între ele.",
        "Pentru litere au fost înregistrate cele 24 de litere statice ale alfabetului dactil "
        "american, adică toate literele cu excepția lui J și Z. Setul conține 4 050 de cadre, "
        "provenite din două sesiuni de înregistrare. Pentru cuvinte au fost înregistrate 9 "
        "cuvinte de bază, literele cu mișcare J și Z și clasa specială NIMIC, care conține "
        "secvențe fără semn: mâna coborâtă, mâna nemișcată, mișcări obișnuite ale mâinii. "
        f"Repartizarea pe clase este prezentată în tabelul {t}.",
    )
    r.table("Secvențele proprii pentru cuvinte",
            ["Clasa", "Secvențe", "Clasa", "Secvențe"],
            [["HELLO (bună ziua)", "60", "SORRY (scuze)", "30"],
             ["THANKYOU (mulțumesc)", "60", "WATER (apă)", "30"],
             ["YES (da)", "60", "EAT (a mânca)", "30"],
             ["NO (nu)", "30", "J (literă)", "30"],
             ["PLEASE (te rog)", "30", "Z (literă)", "30"],
             ["HELP (ajutor)", "30", "NIMIC (fără semn)", "58"]],
            widths_cm=[5.0, 2.5, 5.0, 2.5], align_cols=[L, C, L, C])
    r.text(
        "Setul propriu are două avantaje: a fost înregistrat cu aceeași cameră și în aceleași "
        "condiții în care este folosită aplicația, iar formatul datelor este exact cel din "
        "aplicație. Dezavantajul principal este că toate semnele au fost executate de o singură "
        "persoană. Un model antrenat doar pe aceste date învață stilul acestei persoane și poate "
        "greși la alți utilizatori. Din acest motiv setul propriu a fost completat cu un set "
        "public, înregistrat de mai multe persoane.",
        "Clasa NIMIC are un rol special. Fără ea, modelul ar fi obligat să aleagă mereu unul "
        "dintre cuvinte, chiar și atunci când utilizatorul doar ține mâna în fața camerei. În "
        "primele versiuni ale aplicației acest lucru producea cuvinte false, de exemplu cuvântul "
        "„apă” apărea repetat cât timp mâna stătea nemișcată. Adăugarea exemplelor fără semn, "
        "atât înregistrate, cât și generate, a redus semnificativ această problemă.",
    )
    r.section("2.3 Setul de date public Google ISLR")
    f = r.next_fig()
    r.text(
        "Setul Google Isolated Sign Language Recognition (ISLR) a fost publicat pe platforma "
        "Kaggle în cadrul unui concurs dedicat recunoașterii semnelor izolate {kaggle}. El "
        "conține 94 477 de exemple pentru 250 de semne ale limbajului american, executate de 21 "
        "de persoane. Exemplele nu sunt filmări, ci fișiere Parquet cu punctele cheie extrase "
        "cu MediaPipe Holistic pentru fiecare cadru: punctele feței, ale corpului și ale celor "
        "două mâini.",
        "Din cele 250 de semne au fost alese 21 care se potrivesc vocabularului aplicației, de "
        "exemplu hello, thankyou, water, drink, eat, hungry, thirsty, sick, hurt, home, where, "
        "who sau why. Unele denumiri au fost adaptate: semnul food a devenit EAT, owie a devenit "
        "HURT, iar potty a devenit TOILET. Pentru aceste 21 de semne au fost convertite 7 910 "
        "exemple. Celelalte semne au fost folosite doar pentru avatar, câte 60 de exemple pentru "
        "fiecare dintre 222 de semne suplimentare.",
        "Conversia a necesitat câteva corecții. Setul Kaggle folosește imagini neoglindite, în "
        "timp ce aplicația afișează imaginea în oglindă, ca un selfie, de aceea coordonatele x "
        "au fost oglindite. Mâna dominantă a fost adusă mereu pe aceeași poziție în vector, "
        "pentru ca semnele persoanelor stângace să arate la fel ca ale celor dreptace. "
        "Secvențele au fost reeșantionate de la 30 de cadre pe secundă la fereastra de timp "
        "folosită în aplicație.",
        f"Structura finală a datelor pentru cuvinte, pe clase și surse, este prezentată în "
        f"figura {f}. Se observă că pentru majoritatea cuvintelor datele provin din setul Kaggle, "
        f"iar pentru cuvintele de bază există ambele surse.",
    )
    r.figure(F + "f_dataset.png", "Numărul de secvențe pe clase și surse de date", width_cm=16.5)
    r.text(
        "Figura arată și o limitare a setului combinat: cuvintele SORRY, HELP și literele J și "
        "Z provin doar din setul propriu, deci pentru ele modelul a văzut o singură persoană. "
        "Pentru evaluarea corectă a generalizării, trei dintre cele 21 de persoane din setul "
        "Kaggle nu au fost folosite deloc la antrenare. Rezultatele pe aceste persoane, "
        "prezentate în capitolul 6, arată cum se comportă sistemul cu un utilizator nou.",
    )
    r.section("2.4 Relația dintre date și soluția problemei")
    r.text(
        "Datele brute nu pot fi date direct modelului, deoarece semnele au durate diferite, iar "
        "camera nu are un număr fix de cadre pe secundă. Pe laptopul folosit, camera a "
        "funcționat cu aproximativ 18–19 cadre pe secundă, iar la iluminare slabă cu mai puțin. "
        "Dacă fereastra ar fi definită ca un număr fix de cadre, același semn ar ocupa o parte "
        "diferită din fereastră în funcție de viteza camerei.",
        "Problema a fost rezolvată prin definirea ferestrei în timp, nu în cadre. Aplicația "
        "păstrează cadrele din ultimele 1,6 secunde, împreună cu momentul în care a fost primit "
        "fiecare cadru, și le reeșantionează la exact 30 de pași egali în timp. Valoarea pentru "
        "un moment intermediar se obține prin interpolare liniară între cele două cadre "
        f"vecine, conform formulei {r.next_eq()}.",
    )
    eq = r.formula("x(τ) = x_{k} + (τ − t_{k}) · (x_{k+1} − x_{k}) / (t_{k+1} − t_{k}),  t_{k} ≤ τ ≤ t_{k+1}")
    r.text(
        f"În formula {eq}, τ este momentul pentru care se calculează valoarea, t_k și t_(k+1) "
        "sunt momentele celor două cadre vecine, iar x_k și x_(k+1) sunt vectorii lor de "
        "trăsături. Astfel, intrarea modelului are mereu dimensiunea 30 × 132, indiferent de "
        "viteza camerei.",
        "Pentru a reduce dependența de o singură persoană și de condițiile de înregistrare, "
        "datele de antrenare au fost augmentate. Fiecare secvență proprie a fost transformată în "
        "8 variante noi prin deplasarea ușoară a punctelor, adăugarea de zgomot mic, schimbarea "
        "scării și modificarea vitezei de execuție. Pentru litere s-a folosit în plus rotirea "
        "mâinii cu până la 15 grade. Augmentarea simulează diferențele naturale dintre "
        "persoane și dintre execuții.",
        "Clasa NIMIC a fost completată cu 4 000 de ferestre generate, în care mâna stă pe loc "
        "cu un tremur mic sau lipsește. Aceste ferestre învață modelul că o mână nemișcată nu "
        "reprezintă un cuvânt. Din setul Kaggle au fost extrase câte două ferestre din poziții "
        "diferite ale fiecărui exemplu, iar spațiul rămas liber într-o fereastră a fost "
        "completat cu zerouri, ca în aplicație atunci când mâna este coborâtă.",
        "Relația dintre date și soluție poate fi rezumată astfel: imaginea este redusă la puncte "
        "cheie, punctele sunt normalizate, cadrele sunt grupate în ferestre de timp fixe, iar "
        "ferestrele sunt clasificate de o rețea neuronală. Aceeași reprezentare stă la baza "
        "avatarului, care redă semnele din secvențele de puncte ale setului de date. Alegerea "
        "concretă a algoritmilor pentru fiecare pas este prezentată în capitolul următor.",
    )
