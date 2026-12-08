"""Capitolul 6 (analiza rezultatelor) și Concluzii. Cifrele sunt citite din
fișierele de rezultate generate de programele de evaluare."""
import re

from report_engine import C, L

F = "results/figuri_final/"
RO = {"DRINK": "a bea", "EAT": "a mânca", "FINE": "bine", "FINISH": "gata", "GO": "a merge",
      "HELLO": "bună ziua", "HOME": "acasă", "HUNGRY": "flămând", "HURT": "durere",
      "NO": "nu", "PLEASE": "te rog", "SICK": "bolnav", "THANKYOU": "mulțumesc",
      "THIRSTY": "însetat", "TOILET": "toaletă", "WAIT": "a aștepta", "WATER": "apă",
      "WHERE": "unde", "WHO": "cine", "WHY": "de ce", "YES": "da"}


def read_results():
    txt = open("results/rezultate_finale.txt", encoding="utf-8").read()
    comb = open("results/evaluare_combinat.txt", encoding="utf-8").read()
    num = lambda pat, s=txt: [float(x) for x in re.search(pat, s).groups()]  # noqa: E731
    res = {
        "k": num(r"persoane noi \(Kaggle\): acc ([\d.]+) prec ([\d.]+) rec ([\d.]+) pe (\d+)"),
        "o": num(r"date proprii:\s+acc ([\d.]+) prec ([\d.]+) rec ([\d.]+) pe (\d+)"),
        "l": num(r"CNN litere:\s+acc ([\d.]+) prec ([\d.]+) rec ([\d.]+) pe (\d+)"),
        "t": num(r"MediaPipe ([\d.]+) ms, CNN ([\d.]+) ms, LSTM ([\d.]+) ms, total ([\d.]+)"),
        "old": num(r"\(vechi\): corecte ([\d.]+), gresite ([\d.]+), ratate ([\d.]+), in plus ([\d.]+)"),
        "new": num(r"\(nou\): corecte ([\d.]+), gresite ([\d.]+), ratate ([\d.]+), in plus ([\d.]+)"),
        "still": num(r"nemi\S+ \(500 de ferestre\): (\d+) cuvinte false sigure \(([\d.]+)%\)", comb),
    }
    block = comb.split("=== Date proprii")[0]
    res["classes"] = re.findall(r"^\s+([A-Z]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)$",
                                block, re.M)
    return res


def ro(x, d=1):
    return f"{x:.{d}f}".replace(".", ",")


def capitolul6(r):
    R = read_results()
    k, o, lt, t = R["k"], R["o"], R["l"], R["t"]
    r.chapter_title("Analiza rezultatelor obținute")
    r.text(
        "Capitolul prezintă metodologia evaluării și rezultatele obținute pentru fiecare "
        "componentă: recunoașterea literelor, recunoașterea cuvintelor, recunoașterea în flux "
        "continuu și timpul de răspuns. La final sunt descrise procedura de testare cu "
        "utilizatori și limitările sistemului."
    )
    r.section("6.1 Metodologia evaluării")
    r.text(
        "Modelele au fost evaluate pe date care nu au fost folosite la antrenare. Pentru "
        "litere s-au folosit ultimele 20% din cadrele fiecărei înregistrări. Pentru cuvinte "
        "s-au folosit două seturi de test: exemplele a trei persoane din setul Kaggle, care nu "
        "au participat deloc la antrenare, și 20% din secvențele proprii. Primul set arată cum "
        "se comportă sistemul cu un utilizator nou, al doilea arată calitatea pentru cuvintele "
        "care există doar în setul propriu.",
        "Pentru fiecare clasă au fost numărate exemplele clasificate corect (TP), exemplele din "
        "alte clase atribuite greșit acestei clase (FP) și exemplele acestei clase atribuite "
        f"altor clase (FN). Din aceste valori au fost calculate acuratețea, precizia, recall-ul "
        f"și scorul F1, conform formulelor {r.next_eq()}–({r.chapter}.{r.eq + 2}) {{powers}}.",
    )
    e1 = r.formula("Acuratețe = (numărul exemplelor corecte) / (numărul total de exemple)")
    r.formula("Precizie = TP / (TP + FP),   Recall = TP / (TP + FN)")
    e3 = r.formula("F1 = 2 · Precizie · Recall / (Precizie + Recall)")
    r.text(
        f"Formulele {e1}–{e3} se aplică fiecărei clase, iar valorile globale de precizie și "
        "recall sunt mediile acestor valori pe toate clasele (media macro). Precizia arată cât de "
        "des este corect un cuvânt atunci când sistemul îl afișează, iar recall-ul arată cât de "
        "des este găsit un cuvânt atunci când este executat. Pentru aplicație, precizia este mai "
        "importantă, deoarece un cuvânt fals schimbă sensul mesajului.",
        "Evaluarea pe semne izolate nu arată însă cum se comportă sistemul atunci când semnele "
        "vin unul după altul. Pentru această situație a fost scris un program de simulare. "
        "Programul construiește șiruri de câte 6 semne ale persoanelor de test, cu pauze de "
        "durată aleatoare între ele, și le trece prin același algoritm de decizie ca aplicația, "
        "ca de la o cameră de 10 cadre pe secundă. Cuvintele găsite sunt comparate cu cele "
        f"adevărate prin distanța de editare {{levenshtein}}, definită de relația {r.next_eq()}.",
    )
    eq = r.formula("D(i, j) = min{ D(i−1, j) + 1,  D(i, j−1) + 1,  D(i−1, j−1) + [a_{i} ≠ b_{j}] }")
    r.text(
        f"În relația {eq}, a este șirul adevărat de cuvinte, b este șirul găsit, D(i, j) este "
        "numărul minim de operații care transformă primele i cuvinte ale lui a în primele j "
        "cuvinte ale lui b, iar [a_i ≠ b_j] este 1 dacă cuvintele diferă și 0 în caz contrar. "
        "Calculul se face prin programare dinamică, cu complexitatea O(n · m) {cormen}. Din "
        "drumul optim se numără înlocuirile (cuvinte greșite), ștergerile (cuvinte ratate) și "
        "inserările (cuvinte în plus).",
    )
    r.section("6.2 Recunoașterea literelor")
    f = r.next_fig()
    r.text(
        f"Rețeaua CNN pentru litere a obținut pe setul de test o acuratețe de {ro(lt[0], 2)}%, "
        f"o precizie medie de {ro(lt[1], 2)}% și un recall mediu de {ro(lt[2], 2)}%, pe "
        f"{int(lt[3])} de cadre. Indicatorii celor trei modele evaluate sunt comparați în "
        f"figura {f}.",
    )
    r.figure(F + "f_indicatori.png", "Acuratețea, precizia și recall-ul modelelor", width_cm=12.5)
    f = r.next_fig()
    r.text(
        "Figura arată că rezultatele cele mai bune se obțin pentru litere și pentru cuvintele "
        "din setul propriu, adică pentru date înregistrate în aceleași condiții ca datele de "
        "antrenare. Rezultatul pe persoane noi este mai mic, ceea ce era de așteptat, dar "
        "rămâne peste 85%. Diferența dintre cele trei grupe de bare arată cât de importantă este "
        "diversitatea persoanelor din setul de antrenare.",
        f"Distribuția erorilor pe litere este prezentată în matricea de confuzie din figura "
        f"{f}. Pe diagonală se află cadrele clasificate corect, iar în afara diagonalei "
        f"confuziile dintre litere.",
    )
    r.figure(F + "f_confuzie_litere.png", "Matricea de confuzie pentru litere", width_cm=10.5)
    r.text(
        "Majoritatea literelor sunt recunoscute fără erori. Confuziile sunt concentrate la trei "
        "litere: E este confundat cu O și C, X cu L, iar B cu F. Literele E, O și C au toate "
        "degetele îndoite și diferă doar prin cât de strânse sunt, iar X diferă de L prin "
        "poziția arătătorului, care este îndoit în formă de cârlig. Pentru astfel de perechi, o "
        "eroare mică de detectare a unui punct poate schimba rezultatul.",
        "Literele B, E și X sunt și cele pentru care au fost înregistrate cadre suplimentare "
        "într-o a doua sesiune, separată de prima, de aceea în test au mai multe exemple. Erorile "
        "arată că variația dintre sesiuni este mai importantă decât variația din interiorul "
        "unei sesiuni. În aplicație, efectul confuziilor este redus de condiția ca litera să "
        "fie ținută o clipă și de pragul de siguranță de 80%.",
        "Literele cu mișcare J și Z nu apar în această matrice, deoarece sunt recunoscute de "
        "rețeaua LSTM. Pe secvențele proprii de test, ambele litere au fost recunoscute corect "
        "în toate cele 6 exemple de test ale fiecăreia. Rezultatul trebuie privit cu prudență, "
        "deoarece exemplele provin de la aceeași persoană care a înregistrat datele de "
        "antrenare.",
    )
    r.section("6.3 Recunoașterea cuvintelor")
    t1 = r.next_tab()
    r.text(
        f"Pe persoanele nevăzute la antrenare, rețeaua LSTM a obținut o acuratețe de "
        f"{ro(k[0], 2)}% pe {int(k[3])} de exemple, cu o precizie medie de {ro(k[1], 2)}% și un "
        f"recall mediu de {ro(k[2], 2)}%. Pe secvențele proprii de test acuratețea a fost de "
        f"{ro(o[0], 2)}% pe {int(o[3])} de exemple. Indicatorii pentru fiecare dintre cele 21 de "
        f"cuvinte ale setului Kaggle sunt prezentați în tabelul {t1}.",
    )
    cells = [[f"{c} ({RO.get(c, '')})", ro(float(p) * 100), ro(float(rc) * 100),
              ro(float(f1) * 100)] for c, p, rc, f1, n in R["classes"]]
    half = (len(cells) + 1) // 2
    rows = [cells[i] + (cells[i + half] if i + half < len(cells) else ["", "", "", ""])
            for i in range(half)]
    r.table("Indicatorii pe cuvinte, persoane nevăzute la antrenare, %",
            ["Cuvântul", "Precizie", "Recall", "F1"] * 2, rows,
            widths_cm=[4.0, 1.7, 1.6, 1.6] * 2, align_cols=[L, C, C, C] * 2, font_size=10)
    ns = [int(x[4]) for x in R["classes"]]
    r.text(f"Pentru fiecare cuvânt au fost testate între {min(ns)} și {max(ns)} de exemple, "
           "provenite de la cele trei persoane păstrate pentru test.")
    best = sorted(R["classes"], key=lambda x: -float(x[3]))[:3]
    worst = sorted(R["classes"], key=lambda x: float(x[3]))[:2]
    f = r.next_fig()
    r.text(
        f"Cele mai bune rezultate au fost obținute pentru cuvintele "
        f"{', '.join(b[0] for b in best)}, cu scorul F1 peste "
        f"{ro(min(float(b[3]) for b in best) * 100, 0)}%. Cele mai slabe rezultate au fost "
        f"pentru {worst[0][0]} și {worst[1][0]}. Matricea de confuzie din figura {f} arată "
        f"cu ce alte cuvinte sunt confundate.",
    )
    r.figure(F + "f_confuzie_cuvinte.png", "Matricea de confuzie pentru cuvinte, persoane noi", width_cm=11.0)
    r.text(
        "Cuvântul WHY este confundat mai ales cu HOME și WAIT, iar GO cu DRINK și cu alte "
        "semne scurte. Aceste semne se execută în zone apropiate ale feței și au mișcări "
        "scurte, iar diferența dintre ele ține de forma mâinii în momente precise ale "
        "mișcării. Rândul NIMIC al matricei este gol, deoarece persoanele de test din setul "
        "Kaggle execută doar semne, iar coloana NIMIC arată cazurile în care un semn nu a fost "
        "recunoscut ca semn. Asemenea cazuri sunt preferabile unei confuzii, deoarece "
        "utilizatorul vede că semnul nu a fost acceptat și îl poate repeta.",
        f"Un test separat a verificat comportamentul la mâna nemișcată. Din 500 de ferestre "
        f"generate cu mâna ținută pe loc, rețeaua a dat o predicție sigură pentru un cuvânt în "
        f"{int(R['still'][0])} de cazuri, adică {ro(R['still'][1])}%. În aplicație aceste "
        f"cazuri sunt filtrate suplimentar de condiția de mișcare minimă și de faptul că decizia "
        f"se ia doar la sfârșitul unui semn, adică după o perioadă de mișcare.",
    )
    r.section("6.4 Recunoașterea în flux continuu")
    t2 = r.next_tab()
    old, new = R["old"], R["new"]
    r.text(
        "Simularea fluxului continuu a fost rulată pe 60 de șiruri a câte 6 semne, adică 360 de "
        "semne executate de persoanele de test. Au fost comparate două variante ale "
        "algoritmului de decizie: varianta inițială, care accepta un cuvânt după trei predicții "
        "sigure la rând, și varianta finală, care decide la sfârșitul semnului. Rezultatele "
        f"sunt prezentate în tabelul {t2}.",
    )
    tot_old, tot_new = old[1] + old[2] + old[3], new[1] + new[2] + new[3]
    r.table("Recunoașterea în flux continuu, în procente din semnele executate",
            ["Varianta", "Corecte", "Greșite", "Ratate", "În plus", "Total erori"],
            [["decizie în timpul semnului"] + [ro(x) for x in old] + [ro(tot_old)],
             ["decizie la sfârșitul semnului"] + [ro(x) for x in new] + [ro(tot_new)]],
            widths_cm=[5.6, 2.2, 2.2, 2.2, 2.2, 2.6], align_cols=[L, C, C, C, C, C])
    f = r.next_fig()
    r.text(
        f"Numărul total de erori a scăzut de la {ro(tot_old)}% la {ro(tot_new)}%. Cea mai mare "
        f"îmbunătățire se observă la cuvintele în plus, care au scăzut de la {ro(old[3])}% la "
        f"{ro(new[3])}%, și la cuvintele greșite, care au scăzut de la {ro(old[1])}% la "
        f"{ro(new[1])}%. Aceeași comparație este prezentată grafic în figura {f}.",
    )
    r.figure(F + "f_flux.png", "Comparația variantelor de decizie în flux continuu", width_cm=14.5)
    r.text(
        f"Prețul acestei îmbunătățiri este creșterea numărului de cuvinte ratate, de la "
        f"{ro(old[2])}% la {ro(new[2])}%. Varianta finală acceptă un cuvânt doar dacă la "
        "sfârșitul semnului modelul este suficient de sigur, iar semnele neclare sunt ignorate. "
        "Pentru utilizator, acest compromis este avantajos: un cuvânt ratat se repetă ușor, în "
        "timp ce un cuvânt fals trebuie observat și șters. De aceea varianta finală a fost "
        "păstrată în aplicație.",
        "Rezultatele simulării sunt mai slabe decât cele pe semne izolate, deoarece simularea "
        "combină toate sursele de eroare: semne executate de persoane noi, camere lente și "
        "pauze de lungimi diferite. Ele dau o estimare realistă a comportamentului aplicației "
        "cu un utilizator nou, care nu a contribuit la setul de date.",
    )
    r.section("6.5 Performanța în timp real")
    f = r.next_fig()
    r.text(
        "Timpul de prelucrare a fost măsurat pe laptopul folosit în proiect, pe cadre reale "
        "de la cameră, ca mediană a 100–300 de rulări pentru fiecare etapă. Detectarea mâinii "
        f"cu MediaPipe a durat {ro(t[0])} ms pe cadru, clasificarea unei litere cu rețeaua CNN "
        f"{ro(t[1], 2)} ms, iar clasificarea unei ferestre cu rețeaua LSTM {ro(t[2], 2)} ms. "
        f"Timpii sunt comparați în figura {f}.",
    )
    r.figure(F + "f_timp.png", "Timpul de prelucrare pe etape", width_cm=14.0)
    r.text(
        f"Timpul total pe cadru, de circa {ro(t[3], 0)} ms, este sub limita de 33 ms "
        "corespunzătoare unei camere de 30 de cadre pe secundă. Practic tot timpul este "
        "consumat de detectarea mâinii, iar rețelele proprii adaugă sub 1 ms. Prin urmare, "
        "viteza aplicației este limitată de cameră și de MediaPipe, nu de algoritmii de "
        "clasificare și decizie, iar aplicația funcționează în timp real și pe calculatoare "
        "mai slabe.",
        "Întârzierea percepută de utilizator este dată în principal de algoritmul de decizie: "
        "un cuvânt apare la circa 0,25 secunde după ce mâna se oprește. Această întârziere "
        "este intenționată, deoarece permite decizia pe semnul complet. Pentru avatar, toate "
        "cadrele sunt pregătite înainte de afișare, iar animația pornește imediat după "
        "apăsarea butonului, indiferent de lungimea mesajului.",
    )
    r.section("6.6 Testarea cu utilizatori și a recunoașterii vocale")
    t3 = r.next_tab()
    r.text(
        "Indicatorii de mai sus descriu modelele, dar nu și experiența reală de folosire. "
        "Pentru evaluarea aplicației în condiții reale a fost elaborat un protocol de testare "
        "cu utilizatori. Participanții sunt persoane care nu au contribuit la setul de date, iar "
        "fiecare execută aceleași scenarii, după o scurtă demonstrație. Pentru fiecare scenariu "
        "se notează dacă a fost îndeplinit, timpul necesar și numărul de corecturi făcute cu "
        f"butonul „Anulează ultimul”. Scenariile sunt prezentate în tabelul {t3}.",
    )
    r.table("Scenariile de testare cu utilizatori",
            ["Nr.", "Scenariul", "Criteriul de reușită"],
            [["S1", "salut și mulțumire prin semne", "ambele cuvinte corecte"],
             ["S2", "cererea de apă sau de ajutor", "mesajul corect, rostit"],
             ["S3", "scrierea unui nume prin litere", "numele corect"],
             ["S4", "răspuns tastat, redat de avatar", "semnele înțelese"],
             ["S5", "răspuns rostit, redat de avatar", "textul recunoscut corect"]],
            widths_cm=[1.4, 8.2, 7.4], align_cols=[C, L, L])
    r.text(
        "După scenarii, participanții răspund la câteva întrebări despre claritatea interfeței, "
        "viteza de răspuns și utilitatea avatarului, pe o scală de la 1 la 5. Rezultatele se "
        "analizează separat pentru persoanele care cunosc limbajul semnelor și pentru cele care "
        "nu îl cunosc, deoarece prima grupă evaluează mai ales recunoașterea, iar a doua mai "
        "ales avatarul.",
        "Recunoașterea vocală se evaluează pe un set fix de fraze scurte, rostite la distanțe "
        "diferite de microfon și cu zgomot de fond diferit. Indicatorul folosit este rata "
        "erorilor de cuvânt, calculată tot prin distanța de editare dintre textul rostit și "
        "textul recunoscut. Deoarece recunoașterea este făcută de serviciul Google, rezultatele "
        "depind în primul rând de calitatea microfonului și de conexiunea la internet. În "
        "testele de dezvoltare, microfonul integrat al laptopului a captat un nivel foarte "
        "scăzut al semnalului, de aceea pentru această funcție se recomandă un microfon extern "
        "sau o cască.",
        "Rezultatele cantitative prezentate în acest capitol provin din evaluarea pe seturile "
        "de date și din simulare. Ele sunt reproductibile: programele de evaluare și datele de "
        "test sunt incluse în proiect, iar rularea lor produce aceleași cifre și figuri.",
    )
    r.section("6.7 Limitările sistemului")
    r.text(
        "Prima limitare este vocabularul. Sistemul recunoaște 23 de cuvinte, 26 de litere și "
        "clasa fără semn, iar avatarul cunoaște 247 de semne. Pentru o conversație liberă sunt "
        "necesare mii de semne. Extinderea vocabularului pentru recunoaștere cere date noi, "
        "înregistrate de mai multe persoane, însă arhitectura și programele de antrenare rămân "
        "aceleași.",
        "A doua limitare este limba. Semnele folosite provin din limbajul american, deoarece "
        "pentru acesta există seturi de date publice mari. Limbajul mimico-gestual folosit în "
        "Republica Moldova are semne proprii. Pentru adaptare este necesară înregistrarea "
        "semnelor locale, cu ajutorul persoanelor care folosesc acest limbaj, după aceeași "
        "procedură ca pentru setul propriu.",
        "A treia limitare ține de gramatică. Sistemul recunoaște și redă cuvinte izolate, în "
        "ordinea în care apar, fără să țină cont de gramatica limbajului semnelor, de expresia "
        "feței sau de folosirea spațiului din fața corpului. Rezultatul este un șir de cuvinte "
        "cheie, suficient pentru mesaje simple, dar nu pentru o traducere completă.",
        "În sfârșit, setul propriu a fost înregistrat de o singură persoană, iar cuvintele "
        "SORRY, HELP și literele J și Z nu au exemple de la alte persoane. Pentru aceste clase, "
        "acuratețea pe utilizatori noi poate fi mai mică decât cea măsurată. Recunoașterea "
        "vocii depinde de un serviciu extern și de internet. Aceste limitări indică direct "
        "direcțiile de dezvoltare: colectarea de date de la mai multe persoane, trecerea la "
        "semnele locale, recunoașterea vocii local și un model care să înțeleagă propoziții.",
    )


def concluzii(r):
    R = read_results()
    k, o, lt, t = R["k"], R["o"], R["l"], R["t"]
    old, new = R["old"], R["new"]
    r.chapter_title("Concluzii", numbered=False)
    r.text(
        "În cadrul proiectului a fost elaborat un sistem de traducere automată bidirecțională "
        "pentru persoane cu deficiențe de auz și vorbire. Sistemul recunoaște semnele executate "
        "în fața unei camere web și le transformă în text și voce, iar mesajele scrise sau "
        "rostite le redă prin semne, cu ajutorul unui avatar 2D sau 3D. Toate prelucrările "
        "principale rulează local, pe un laptop obișnuit.",
        "Problema a fost formulată ca o problemă de clasificare a secvențelor de puncte cheie, "
        "completată de o problemă de segmentare și de una de sinteză. Pentru detectarea mâinii "
        "a fost folosit MediaPipe Hands, pentru literele statice o rețea convoluțională "
        "unidimensională, iar pentru cuvinte și literele J și Z o rețea LSTM. Alegerea a fost "
        "argumentată prin comparație cu alternativele și prin analiza complexității: costul "
        "rețelelor alese este liniar în lungimea ferestrei și neglijabil față de detectarea "
        "mâinii.",
        "Datele de antrenare combină un set propriu, înregistrat cu camera laptopului, și 7 910 "
        "exemple din setul public Google ISLR, executate de 21 de persoane. Normalizarea "
        "punctelor, fereastra definită în timp și augmentarea au făcut posibilă folosirea "
        "datelor din surse diferite în același model.",
        f"Rezultatele confirmă că soluția funcționează. Rețeaua pentru litere a obținut o "
        f"acuratețe de {ro(lt[0])}%, iar rețeaua pentru cuvinte {ro(k[0])}% pe persoane care "
        f"nu au participat la antrenare și {ro(o[0])}% pe datele proprii de test. În flux "
        f"continuu, decizia la sfârșitul semnului a redus numărul total de erori de la "
        f"{ro(old[1] + old[2] + old[3])}% la {ro(new[1] + new[2] + new[3])}%, iar cuvintele "
        f"false de la {ro(old[3])}% la {ro(new[3])}%. Timpul de prelucrare, de circa "
        f"{ro(t[3], 0)} ms pe cadru, permite funcționarea în timp real.",
        "Rularea rețelelor direct cu NumPy, fără TensorFlow, a redus timpul de pornire al "
        "aplicației și timpul unei predicții sub o milisecundă. Avatarul a fost realizat în "
        "două variante: una desenată în timp real și una randată în Blender, iar dicționarul "
        "de 453 de intrări și scrierea literă cu literă permit redarea oricărui mesaj, inclusiv "
        "a numelor proprii.",
        "Interfața grafică a fost proiectată pentru accesibilitate, cu două moduri clare, "
        "butoane mari, contrast ridicat și indicarea permanentă a stării sistemului. "
        "Principalele limitări sunt vocabularul redus, folosirea semnelor din limbajul "
        "american și lipsa gramaticii limbajului semnelor. Direcțiile de dezvoltare sunt "
        "colectarea de date de la mai multe persoane, adaptarea la limbajul mimico-gestual din "
        "Republica Moldova și trecerea de la cuvinte izolate la propoziții.",
        "Proiectul a arătat că o combinație de algoritmi relativ simpli, aleși și reglați "
        "atent, poate oferi un instrument util pentru comunicarea de bază dintre persoanele "
        "surde și cele auzitoare, folosind doar un calculator obișnuit și o cameră web.",
    )
