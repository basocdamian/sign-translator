"""Capitolul 3 (alegerea și argumentarea algoritmilor)."""
from report_engine import C, L

F = "results/figuri_final/"


def capitolul3(r):
    r.chapter_title("Alegerea și argumentarea algoritmilor")
    r.text(
        "Capitolul prezintă algoritmii folosiți în fiecare etapă a sistemului: detectarea "
        "mâinii, clasificarea literelor, clasificarea cuvintelor, decizia în flux continuu și "
        "generarea semnelor pentru avatar. Pentru fiecare algoritm se descrie principiul de "
        "funcționare și complexitatea, iar la final alegerea este argumentată prin comparație "
        "cu alternativele."
    )
    r.section("3.1 Detectarea mâinii cu MediaPipe Hands")
    r.text(
        "MediaPipe Hands este o soluție dezvoltată de Google pentru urmărirea mâinii în timp "
        "real, pe procesoare obișnuite și pe telefoane {mediapipe}. Ea face parte din cadrul "
        "MediaPipe, care organizează prelucrarea ca un graf de etape conectate {lugaresi}. "
        "Detectarea are loc în două etape. Prima etapă este un detector de palmă, care caută în "
        "imagine dreptunghiul ce conține palma. A doua etapă este un model de puncte cheie, care "
        "primește doar zona decupată și determină cele 21 de puncte ale mâinii.",
        "Detectorul de palmă este rulat doar atunci când mâna nu a fost găsită anterior sau a "
        "fost pierdută. În cadrele următoare, zona mâinii se calculează din punctele determinate "
        "în cadrul precedent, iar detectorul este omis. Această strategie de urmărire reduce "
        "costul mediu pe cadru, deoarece modelul de puncte lucrează pe o imagine mică, de "
        "dimensiune fixă. Complexitatea pe cadru este, practic, constantă față de rezoluția "
        "camerei, cu excepția pasului de redimensionare, care este liniar în numărul de pixeli.",
        "Alegerea unei soluții bazate pe puncte cheie are o consecință importantă pentru restul "
        "sistemului. Modelele care urmează nu mai lucrează cu imagini, ci cu vectori mici, de "
        "63 sau 132 de valori. Astfel, ele pot fi mici, rapide și antrenate pe un set de date "
        "relativ redus. În plus, punctele cheie nu conțin fața sau mediul înconjurător, deci "
        "datele salvate nu permit identificarea persoanei, ceea ce este un avantaj pentru "
        "confidențialitate.",
        "Pentru condiții de iluminare slabă, aplicația oferă opțional o corecție a imaginii "
        "înainte de detectare, prin egalizarea adaptivă a histogramei cu limitarea contrastului "
        "(CLAHE) {clahe}. Corecția se aplică doar canalului de luminozitate, astfel încât culorile "
        "nu se modifică, iar mâna devine mai ușor de detectat. Operația are complexitate liniară "
        "în numărul de pixeli și durează câteva milisecunde pe cadru.",
        "Pentru detectarea mâinii au fost folosiți următorii parametri: cel mult două mâini în "
        "modul cuvinte și o mână în modul litere, încrederea minimă de detectare 0,7 și "
        "încrederea minimă de urmărire 0,5. Valorile au fost alese experimental: praguri mai mici "
        "produceau detectări false pe obiecte din fundal, iar praguri mai mari pierdeau mâna "
        "în mișcările rapide.",
    )
    r.section("3.2 Rețeaua convoluțională pentru litere")
    f = r.next_fig()
    r.text(
        "Literele statice sunt clasificate dintr-un singur cadru cu o rețea neuronală "
        "convoluțională (CNN) unidimensională {lecun,goodfellow}. Intrarea rețelei este matricea "
        "de 21 × 3 a punctelor normalizate, privită ca o secvență de 21 de puncte cu câte trei "
        "canale. Straturile convoluționale aplică același filtru pe puncte vecine din lista "
        "MediaPipe, care corespund, în mare parte, articulațiilor aceluiași deget. Rețeaua poate "
        "învăța astfel trăsături locale, de exemplu dacă un deget este îndoit sau întins.",
        f"Arhitectura rețelei este prezentată în partea stângă a figurii {f}. Primul strat "
        f"convoluțional are 32 de filtre, al doilea are 64 de filtre, ambele cu nucleul de "
        f"dimensiune 3 și funcția de activare ReLU. Urmează aplatizarea, un strat Dropout cu "
        f"rata 0,3 {{dropout}}, un strat dens de 64 de neuroni și stratul de ieșire softmax "
        f"cu 24 de neuroni, câte unul pentru fiecare literă.",
    )
    r.figure(F + "f_retele.png", "Arhitectura rețelelor CNN și LSTM", width_cm=15.5)
    r.text(
        f"Ieșirea unui filtru convoluțional pentru poziția i se calculează conform formulei "
        f"{r.next_eq()}, unde w sunt ponderile filtrului, b este deplasarea, k este dimensiunea "
        f"nucleului, iar ReLU(z) = max(0, z).",
    )
    eq = r.formula("y_{i} = ReLU( b + Σ_{j=0}^{k−1} Σ_{c} w_{j,c} · x_{i+j,c} )")
    r.text(
        f"Stratul de ieșire transformă valorile z_1, …, z_K în probabilități prin funcția "
        f"softmax, conform formulei {r.next_eq()}.",
    )
    eq2 = r.formula("P(y = k | x) = e^{z_k} / Σ_{m=1}^{K} e^{z_m}")
    r.text(
        f"Rețeaua a fost antrenată prin minimizarea entropiei încrucișate dintre probabilitățile "
        f"prezise și clasa reală, cu algoritmul de optimizare Adam {{adam}}. Formula {eq2} "
        f"garantează că valorile de ieșire sunt pozitive și au suma 1, deci pot fi interpretate "
        f"ca grad de siguranță al modelului. Aplicația acceptă o literă doar dacă probabilitatea "
        f"maximă depășește 0,80 și se menține cel puțin 0,25 secunde.",
        "Pentru o intrare de lungime n = 21, cu c canale și f filtre de dimensiune k, un strat "
        "convoluțional efectuează aproximativ n · k · c · f înmulțiri. Pentru cele două straturi "
        "rezultă 21 · 3 · 3 · 32 + 21 · 3 · 32 · 64, adică circa 135 000 de operații, iar stratul "
        "dens adaugă 1 344 · 64, adică circa 86 000 de operații. Costul total, sub un milion de "
        "operații pe cadru, este neglijabil față de costul detectării mâinii.",
    )
    r.section("3.3 Rețeaua LSTM pentru cuvinte")
    r.text(
        "Cuvintele cu mișcare nu pot fi recunoscute dintr-un singur cadru, deoarece același "
        "cadru poate apărea în mai multe semne. Pentru clasificarea secvențelor a fost aleasă o "
        "rețea recurentă de tip LSTM (Long Short-Term Memory) {hochreiter}. O rețea recurentă "
        "parcurge secvența cadru cu cadru și păstrează o stare internă, care rezumă ce s-a "
        "întâmplat până în acel moment. Celula LSTM adaugă la aceasta un mecanism de porți, care "
        "decide ce informație se păstrează, ce se uită și ce se transmite mai departe.",
        f"La fiecare pas t, celula primește vectorul x_t și starea anterioară h_(t−1) și "
        f"calculează trei porți și o valoare candidat, conform formulelor {r.next_eq()}–"
        f"({r.chapter}.{r.eq + 3}).",
    )
    e1 = r.formula("i_{t} = σ(W_{i} x_{t} + U_{i} h_{t−1} + b_{i}),   f_{t} = σ(W_{f} x_{t} + U_{f} h_{t−1} + b_{f})")
    r.formula("o_{t} = σ(W_{o} x_{t} + U_{o} h_{t−1} + b_{o}),   g_{t} = tanh(W_{g} x_{t} + U_{g} h_{t−1} + b_{g})")
    e3 = r.formula("c_{t} = f_{t} ⊙ c_{t−1} + i_{t} ⊙ g_{t},   h_{t} = o_{t} ⊙ tanh(c_{t})")
    r.text(
        f"În formulele {e1}–{e3}, i_t, f_t și o_t sunt poarta de intrare, poarta de uitare și "
        "poarta de ieșire, g_t este valoarea candidat, c_t este memoria celulei, h_t este "
        "ieșirea, σ este funcția sigmoidă, iar ⊙ este înmulțirea element cu element. Matricele "
        "W, U și vectorii b sunt parametrii învățați. Poarta de uitare permite rețelei să "
        "păstreze informația de la începutul semnului până la sfârșit, ceea ce o rețea recurentă "
        "simplă face greu.",
        "Arhitectura folosită, prezentată în partea dreaptă a figurii 3.1, are două straturi "
        "LSTM cu câte 96 de unități. Primul strat returnează întreaga secvență de ieșiri, iar al "
        "doilea returnează doar ultima stare, care rezumă tot semnul. Urmează un strat Dropout "
        "cu rata 0,3, un strat dens de 64 de neuroni și stratul softmax cu 26 de clase: 21 de "
        "cuvinte comune cu setul Kaggle, cuvintele proprii SORRY și HELP, literele J și Z și "
        "clasa NIMIC. Rețeaua are 169 946 de parametri.",
        "Pentru o celulă cu n intrări și m unități, un pas de timp necesită aproximativ "
        "4 · m · (n + m) înmulțiri, câte una pentru fiecare dintre cele patru blocuri de porți. "
        "Pentru o secvență de lungime T, costul este O(T · m · (n + m)). Cu T = 30, n = 132 și "
        "m = 96 pentru primul strat, respectiv n = m = 96 pentru al doilea, rezultă circa 4,8 "
        "milioane de înmulțiri pentru o fereastră. Costul este liniar în lungimea secvenței, "
        "deci fereastra de 30 de pași este un compromis bun între informație și viteză.",
        "Literele J și Z au fost incluse în aceeași rețea, nu într-un model separat. În modul "
        "litere, aplicația rulează în paralel rețeaua CNN pentru literele statice și rețeaua "
        "LSTM pentru literele cu mișcare. Cât timp mâna se mișcă, literele statice nu sunt "
        "acceptate, deoarece forma mâinii în timpul desenării lui Z nu reprezintă o literă "
        "statică. Când mișcarea se termină, rețeaua LSTM decide dacă a fost executat J sau Z.",
    )
    r.section("3.4 Algoritmul de decizie în flux continuu")
    f = r.next_fig()
    r.text(
        "Clasificatorul spune ce semn seamănă cel mai mult cu ultima fereastră, dar nu spune "
        "când trebuie adăugat un cuvânt la mesaj. Dacă rezultatul ar fi acceptat la fiecare "
        "cadru, același cuvânt ar apărea de zeci de ori, iar tranzițiile dintre semne ar produce "
        "cuvinte false. Prima variantă a aplicației accepta un cuvânt când trei predicții la "
        "rând depășeau pragul de 85%. Această regulă decidea în timpul semnului, uneori prea "
        "devreme, înainte ca semnul să fie complet.",
        "Varianta finală decide la sfârșitul semnului. La fiecare cadru se calculează o măsură "
        "a activității mâinii: viteza încheieturii și viteza schimbării formei degetelor, "
        "mediate pe un interval scurt. Un semn începe când activitatea depășește pragul de 0,15 "
        "și se consideră încheiat când activitatea rămâne sub prag cel puțin 0,25 secunde. "
        "Dacă mâna nu se oprește deloc, decizia se ia oricum după 2,5 secunde. Pe durata "
        "semnului se rețin toate predicțiile, iar la sfârșit se alege predicția cu cea mai mare "
        "siguranță.",
        "Cuvântul ales este acceptat doar dacă sunt îndeplinite trei condiții: siguranța "
        "depășește 85%, clasa nu este NIMIC și fereastra conține suficientă mișcare. Ultima "
        "condiție elimină cazurile în care o mână nemișcată seamănă întâmplător cu un semn. "
        "Același cuvânt poate fi repetat după cel puțin 1,2 secunde, iar după acceptarea unui "
        "cuvânt fereastra păstrează doar ultimele 0,35 secunde, pentru ca semnul următor să nu "
        "fie amestecat cu cel anterior.",
        f"Funcționarea algoritmului pe un exemplu cu trei semne este ilustrată în figura {f}. "
        f"Curba deschisă arată activitatea mâinii, curba închisă arată siguranța modelului, iar "
        f"liniile verticale marchează momentele în care a fost acceptat un cuvânt.",
    )
    r.figure(F + "f_decizie.png", "Decizia la sfârșitul semnului pe un șir de trei semne",
             width_cm=16.0)
    r.text(
        "Se observă că pentru WHERE siguranța modelului rămâne aproape de 100% timp de două "
        "secunde, dar cuvântul este adăugat o singură dată, în momentul în care mâna se oprește. "
        "La semnele scurte EAT și TOILET siguranța crește doar pentru un interval scurt, iar "
        "decizia se ia tot la sfârșitul mișcării. Algoritmul are complexitate O(1) pe cadru, "
        "deoarece lucrează doar cu ultimele valori ale activității și cu lista predicțiilor "
        "semnului curent, care are cel mult câteva zeci de elemente.",
    )
    r.section("3.5 Algoritmii direcției text–semne")
    r.text(
        "În direcția inversă, textul introdus este mai întâi împărțit în cuvinte. Fiecare "
        "cuvânt este normalizat prin trecerea la litere mici și eliminarea diacriticelor, apoi "
        "este căutat într-un dicționar care asociază cuvintelor românești un semn. Dicționarul "
        "conține 453 de intrări, inclusiv forme flexionare și expresii de mai multe cuvinte, "
        "de exemplu „bună ziua” sau „mulțumesc frumos”. Căutarea expresiilor se face înaintea "
        "căutării cuvintelor izolate, alegând potrivirea cea mai lungă.",
        "Cuvintele de legătură care nu au semn propriu în limbajul semnelor, de exemplu „și”, "
        "„de”, „să” sau „ca”, sunt omise, așa cum procedează și un interpret. Cuvintele care "
        "nu se găsesc în dicționar, de obicei nume proprii, sunt redate literă cu literă prin "
        "alfabetul dactil. În total, avatarul cunoaște 247 de semne și toate cele 26 de litere.",
        "Pentru fiecare semn există mai multe exemple înregistrate, iar unele sunt executate "
        "neobișnuit sau conțin erori de detectare. Pentru a alege exemplul cel mai reprezentativ "
        f"se folosește medoidul {{kaufman}}, adică exemplul cu suma minimă a distanțelor față "
        f"de toate celelalte, conform formulei {r.next_eq()}.",
    )
    eq = r.formula("m = arg min_{i} Σ_{j=1}^{N} d(s_{i}, s_{j})")
    r.text(
        f"În formula {eq}, s_1, …, s_N sunt exemplele aceluiași semn, aduse la aceeași lungime, "
        "iar d este distanța euclidiană dintre ele. Calculul medoidului are complexitatea "
        "O(N² · T · D), unde T este lungimea și D dimensiunea unei secvențe. Pentru N = 60 de "
        "exemple calculul durează sub o secundă, iar rezultatul este salvat într-un fișier de "
        "cache, deci se face o singură dată.",
        "Secvența aleasă este apoi pregătită pentru afișare: cadrele în care mâna lipsește "
        "sunt completate prin interpolare, mișcarea este netezită cu o medie alunecătoare pe 5 "
        "cadre, iar durata este adusă la viteza reală a semnului. Între două semne se adaugă o "
        "tranziție de 8 cadre, iar între două litere una de 6 cadre, calculată prin interpolare "
        "liniară între poziția finală a unui semn și poziția inițială a următorului.",
        "Setul de date conține doar poziția mâinilor, nu și a brațelor. Pentru avatar, poziția "
        "cotului este calculată prin cinematică inversă cu două segmente: lungimile brațului și "
        "antebrațului sunt fixe, umărul și încheietura sunt cunoscute, iar cotul se află la "
        "intersecția a două cercuri. Dintre cele două soluții posibile se alege cea orientată "
        "spre exteriorul corpului, care corespunde poziției naturale a brațului.",
    )
    r.section("3.6 Argumentarea alegerii algoritmilor")
    t = r.next_tab()
    r.text(
        "La alegerea algoritmilor au fost luate în considerare mai multe alternative. Pentru "
        "literele statice ar fi putut fi folosiți algoritmi clasici, precum k cei mai apropiați "
        "vecini sau mașinile cu vectori suport. Aceștia funcționează bine pe vectori mici, dar "
        "sunt sensibili la variațiile de orientare a mâinii și nu învață trăsături proprii. "
        "Rețeaua convoluțională mică are un cost de calcul la fel de redus și s-a dovedit mai "
        "robustă la diferențele dintre sesiuni.",
        "Pentru cuvinte, alternativele principale au fost rețeaua GRU {gru}, care este o "
        "variantă simplificată a LSTM, și modelele de tip Transformer {vaswani}, folosite de "
        "majoritatea participanților la concursul Kaggle. Rețeaua GRU are rezultate apropiate de "
        "LSTM, iar diferența nu justifica schimbarea. Modelele Transformer obțin acuratețe mai "
        "mare pe seturi foarte mari, dar necesită mai multe date și mai mult timp de antrenare, "
        "iar avantajul lor scade pe ferestre scurte de 30 de pași. Clasificarea directă a "
        "imaginilor cu o rețea convoluțională mare a fost respinsă, deoarece ar fi necesitat "
        "mii de filmări și un procesor grafic.",
        f"Comparația alternativelor după criteriile importante pentru proiect este prezentată "
        f"în tabelul {t}.",
    )
    r.table("Comparația alternativelor pentru recunoașterea cuvintelor",
            ["Metoda", "Date necesare", "Cost pe fereastră", "Ordinea cadrelor", "Ales"],
            [["k vecini (kNN)", "puține", "O(N · T · D)", "nu", "nu"],
             ["CNN pe imagini", "foarte multe", "foarte mare", "parțial", "nu"],
             ["GRU", "medii", "O(T · m · (n + m))", "da", "nu"],
             ["Transformer", "multe", "O(T² · d)", "da", "nu"],
             ["LSTM", "medii", "O(T · m · (n + m))", "da", "da"]],
            widths_cm=[3.6, 3.0, 4.2, 3.4, 1.6], align_cols=[L, C, C, C, C])
    r.text(
        "În tabel, N este numărul de exemple de antrenare, T este lungimea secvenței, D este "
        "dimensiunea unui cadru, m este numărul de unități ale rețelei, iar d este dimensiunea "
        "internă a modelului Transformer. Metoda kNN are costul cel mai mare la clasificare, "
        "deoarece compară fereastra cu toate exemplele, iar modelul Transformer are cost "
        "pătratic în lungimea secvenței. Rețeaua LSTM are cost liniar, ține cont de ordinea "
        "cadrelor și poate fi antrenată pe un set de date de dimensiune medie, ceea ce "
        "corespunde situației proiectului.",
        "Pentru decizia în flux continuu a fost aleasă o regulă bazată pe activitatea mâinii, "
        "nu un model suplimentar de segmentare. Regula are doar câțiva parametri, poate fi "
        "explicată ușor și poate fi reglată prin simulare, așa cum se arată în capitolul 6. "
        "Pentru avatar, medoidul a fost preferat mediei exemplelor, deoarece media a mai multor "
        "execuții ale aceluiași semn produce o mișcare ștearsă, care nu corespunde niciunei "
        "execuții reale.",
        "În ansamblu, algoritmii aleși respectă cerințele formulate în capitolul 1. Toate "
        "modelele rulează pe procesor, timpul de calcul este dominat de detectarea mâinii, iar "
        "reprezentarea prin puncte cheie permite folosirea acelorași date atât pentru "
        "recunoaștere, cât și pentru sinteza semnelor. Implementarea acestor algoritmi este "
        "descrisă în capitolul următor.",
    )
