"""Construiește raportul final (docx). Rulare din folderul sign-translator:
    raport\\generator\\venv\\Scripts\\python.exe raport\\generator\\build_report.py [ieșire.docx]
"""
import ast
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.shared import Cm, Pt  # noqa: E402

import content_part1 as p1  # noqa: E402
import content_part2 as p2  # noqa: E402
import content_part3 as p3  # noqa: E402
import content_part4 as p4  # noqa: E402
from report_engine import C, L, Report, _font  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "raport/Raport_proiect_de_an_final.docx"
GEN = os.path.dirname(os.path.abspath(__file__))
CIT = "[citat 18.11.2026]"

REFS = {
    "who": f"WORLD HEALTH ORGANIZATION. World report on hearing [online]. Geneva: WHO, 2021 {CIT}. ISBN 978-92-4-002048-1. Disponibil: https://www.who.int/publications/i/item/9789240020481",
    "wfd": f"WORLD FEDERATION OF THE DEAF. Our work [online]. WFD, ©2026 {CIT}. Disponibil: https://wfdeaf.org/our-work/",
    "crpd": f"ORGANIZAȚIA NAȚIUNILOR UNITE. Convenția privind drepturile persoanelor cu dizabilități [online]. New York, 13 decembrie 2006 {CIT}. Disponibil: https://www.ohchr.org/en/instruments-mechanisms/instruments/convention-rights-persons-disabilities",
    "lege60": "Legea nr. 60 din 30.03.2012 privind incluziunea socială a persoanelor cu dizabilități. In: Monitorul Oficial al Republicii Moldova, 2012, nr. 155-159, art. 508.",
    "mediapipe": f"ZHANG, Fan, BAZAREVSKY, Valentin, VAKUNOV, Andrey, TKACHENKA, Andrei, SUNG, George, CHANG, Chuo-Ling, GRUNDMANN, Matthias. MediaPipe Hands: On-device Real-time Hand Tracking [online]. arXiv:2006.10214, 2020 {CIT}. Disponibil: https://arxiv.org/abs/2006.10214",
    "stokoe": "STOKOE, William C. Sign Language Structure: An Outline of the Visual Communication Systems of the American Deaf. Buffalo: University of Buffalo, 1960. 78 p. (Studies in Linguistics: Occasional Papers; nr. 8).",
    "lifeprint": f"VICARS, William. ASL University: Fingerspelling [online]. Lifeprint, ©2026 {CIT}. Disponibil: https://www.lifeprint.com/asl101/fingerspelling/",
    "koller": f"KOLLER, Oscar. Quantitative Survey of the State of the Art in Sign Language Recognition [online]. arXiv:2008.09918, 2020 {CIT}. Disponibil: https://arxiv.org/abs/2008.09918",
    "signall": f"SignAll Technologies [online]. SignAll, ©2026 {CIT}. Disponibil: https://www.signall.us/",
    "handtalk": f"Hand Talk: Sign Language Translator [online]. Hand Talk, ©2026 {CIT}. Disponibil: https://www.handtalk.me/en/",
    "kaggle": f"GOOGLE, DEAF PROFESSIONAL ARTS NETWORK. Google - Isolated Sign Language Recognition [online]. Kaggle, 2023 {CIT}. Disponibil: https://www.kaggle.com/competitions/asl-signs",
    "lugaresi": f"LUGARESI, Camillo, TANG, Jiuqiang, NASH, Hadon et al. MediaPipe: A Framework for Building Perception Pipelines [online]. arXiv:1906.08172, 2019 {CIT}. Disponibil: https://arxiv.org/abs/1906.08172",
    "clahe": "ZUIDERVELD, Karel. Contrast Limited Adaptive Histogram Equalization. In: HECKBERT, Paul S., ed. Graphics Gems IV. San Diego: Academic Press, 1994, pp. 474-485. ISBN 0-12-336155-9.",
    "lecun": "LECUN, Yann, BOTTOU, Léon, BENGIO, Yoshua, HAFFNER, Patrick. Gradient-based learning applied to document recognition. In: Proceedings of the IEEE. 1998, vol. 86, nr. 11, pp. 2278-2324. ISSN 0018-9219.",
    "goodfellow": "GOODFELLOW, Ian, BENGIO, Yoshua, COURVILLE, Aaron. Deep Learning. Cambridge (MA): MIT Press, 2016. 775 p. ISBN 978-0-262-03561-3.",
    "dropout": "SRIVASTAVA, Nitish, HINTON, Geoffrey, KRIZHEVSKY, Alex, SUTSKEVER, Ilya, SALAKHUTDINOV, Ruslan. Dropout: A Simple Way to Prevent Neural Networks from Overfitting. In: Journal of Machine Learning Research. 2014, vol. 15, pp. 1929-1958. ISSN 1532-4435.",
    "adam": f"KINGMA, Diederik P., BA, Jimmy. Adam: A Method for Stochastic Optimization [online]. arXiv:1412.6980, 2014 {CIT}. Disponibil: https://arxiv.org/abs/1412.6980",
    "hochreiter": "HOCHREITER, Sepp, SCHMIDHUBER, Jürgen. Long Short-Term Memory. In: Neural Computation. 1997, vol. 9, nr. 8, pp. 1735-1780. ISSN 0899-7667.",
    "kaufman": "KAUFMAN, Leonard, ROUSSEEUW, Peter J. Finding Groups in Data: An Introduction to Cluster Analysis. New York: John Wiley & Sons, 1990. 342 p. ISBN 0-471-87876-6.",
    "gru": f"CHO, Kyunghyun, VAN MERRIËNBOER, Bart, GULCEHRE, Caglar et al. Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation [online]. arXiv:1406.1078, 2014 {CIT}. Disponibil: https://arxiv.org/abs/1406.1078",
    "vaswani": "VASWANI, Ashish, SHAZEER, Noam, PARMAR, Niki et al. Attention Is All You Need. In: Advances in Neural Information Processing Systems 30. Long Beach: Curran Associates, 2017, pp. 5998-6008. ISBN 978-1-5108-6096-4.",
    "python": f"PYTHON SOFTWARE FOUNDATION. Python 3.12 [software]. ©2001-2026 {CIT}. Disponibil: https://www.python.org/",
    "opencv": "BRADSKI, Gary. The OpenCV Library. In: Dr. Dobb's Journal of Software Tools. 2000, vol. 25, nr. 11, pp. 120-125. ISSN 1044-789X.",
    "tensorflow": f"ABADI, Martín, AGARWAL, Ashish, BARHAM, Paul et al. TensorFlow: Large-Scale Machine Learning on Heterogeneous Systems [software]. 2015 {CIT}. Disponibil: https://www.tensorflow.org/",
    "numpy": "HARRIS, Charles R., MILLMAN, K. Jarrod, VAN DER WALT, Stéfan J. et al. Array programming with NumPy. In: Nature. 2020, vol. 585, pp. 357-362. ISSN 0028-0836.",
    "sklearn": "PEDREGOSA, Fabian, VAROQUAUX, Gaël, GRAMFORT, Alexandre et al. Scikit-learn: Machine Learning in Python. In: Journal of Machine Learning Research. 2011, vol. 12, pp. 2825-2830. ISSN 1532-4435.",
    "blender": f"BLENDER FOUNDATION. Blender 5.3 [software]. Amsterdam, ©2026 {CIT}. Disponibil: https://www.blender.org/",
    "sapi": f"MICROSOFT. Microsoft Speech API (SAPI) 5.4 [online]. Microsoft Learn, 2011 {CIT}. Disponibil: https://learn.microsoft.com/en-us/previous-versions/windows/desktop/ee125663(v=vs.85)",
    "speechrec": f"ZHANG, Anthony. SpeechRecognition 3.10 [software]. 2024 {CIT}. Disponibil: https://pypi.org/project/SpeechRecognition/",
    "wcag": f"WORLD WIDE WEB CONSORTIUM. Web Content Accessibility Guidelines (WCAG) 2.1 [online]. W3C, 2018 {CIT}. Disponibil: https://www.w3.org/TR/WCAG21/",
    "powers": "POWERS, David M. W. Evaluation: From Precision, Recall and F-Measure to ROC, Informedness, Markedness and Correlation. In: Journal of Machine Learning Technologies. 2011, vol. 2, nr. 1, pp. 37-63. ISSN 2229-3981.",
    "levenshtein": "LEVENSHTEIN, Vladimir I. Binary codes capable of correcting deletions, insertions, and reversals. In: Soviet Physics Doklady. 1966, vol. 10, nr. 8, pp. 707-710.",
    "cormen": "CORMEN, Thomas H., LEISERSON, Charles E., RIVEST, Ronald L., STEIN, Clifford. Introduction to Algorithms. 3rd ed. Cambridge (MA): MIT Press, 2009. 1292 p. ISBN 978-0-262-03384-8.",
}

ABBR = [
    ("ASL", "American Sign Language, limbajul american al semnelor"),
    ("BLAS", "Basic Linear Algebra Subprograms, bibliotecă de algebră liniară"),
    ("CLAHE", "Contrast Limited Adaptive Histogram Equalization, egalizarea adaptivă a histogramei"),
    ("CNN", "Convolutional Neural Network, rețea neuronală convoluțională"),
    ("FN, FP, TP", "exemple fals negative, fals pozitive, adevărat pozitive"),
    ("GRU", "Gated Recurrent Unit, tip de rețea recurentă"),
    ("ISLR", "Isolated Sign Language Recognition, recunoașterea semnelor izolate"),
    ("LSTM", "Long Short-Term Memory, rețea recurentă cu memorie de lungă durată"),
    ("ReLU", "Rectified Linear Unit, funcția de activare max(0, z)"),
    ("SAPI", "Speech Application Programming Interface, interfața vocală Windows"),
    ("STT", "Speech-to-Text, recunoașterea vorbirii"),
    ("TTS", "Text-to-Speech, sinteza vorbirii"),
    ("WCAG", "Web Content Accessibility Guidelines, ghiduri de accesibilitate"),
    ("Avatar", "personaj animat care execută semnele"),
    ("Dataset", "set de date folosit la antrenare și testare"),
    ("Dropout", "dezactivarea aleatoare a unor neuroni în timpul antrenării"),
    ("Landmark", "punct cheie al mâinii determinat de MediaPipe"),
    ("Medoid", "elementul unui grup cu suma minimă a distanțelor față de celelalte"),
    ("Softmax", "funcție care transformă ieșirile rețelei în probabilități"),
]


# ---------------------------------------------------------------- foaia de titlu
def title_page(r):
    d = r.doc
    p = r.para(align=C, indent=False, line=1.0)
    p.add_run().add_picture(os.path.join(GEN, "imagini", "sigla_utm.png"), width=Cm(2.6))
    for t in ("Ministerul Educației și Cercetării al Republicii Moldova",
              "Universitatea Tehnică a Moldovei",
              "Facultatea Calculatoare, Informatică și Microelectronică",
              "Departamentul Ingineria Software și Automatică"):
        r.para(t, align=C, indent=False, size=16 if "Departamentul" not in t else 14,
               bold=True, line=1.15)
    for _ in range(5):
        r.para(line=1.15)
    r.para("PROIECT DE AN", align=C, indent=False, size=40, bold=True, line=1.5)
    r.para("la Analiza și Proiectarea Algoritmilor", align=C, indent=False, size=18, line=1.5)
    r.para(line=1.0)
    p = r.para(align=C, indent=False, line=1.5)
    _font(p.add_run("Tema: "), 16, True)
    _font(p.add_run("Sistem de traducere automată bidirecțională pentru persoane cu "
                    "deficiențe de auz și vorbire"), 16, False)
    for _ in range(5):
        r.para(line=1.15)
    t = d.add_table(rows=4, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    rows = [("Au efectuat:", "gr. TI-252, Basoc Damian"), ("", "gr. TI-252, Railean Laura"),
            ("", "gr. TI-254, Goncear Cătălina"),
            ("Coordonator:", "Andrievschi-Bagrin Veronica, asist. univ.")]
    for i, (a, b) in enumerate(rows):
        for j, val in enumerate((a, b)):
            c = t.cell(i, j)
            c.width = Cm(4.0 if j == 0 else 9.5)
            pp = c.paragraphs[0]
            pp.paragraph_format.line_spacing = 1.3
            pp.paragraph_format.space_before = Pt(8 if i == 3 else 0)
            _font(pp.add_run(val), 14, bold=(j == 0))
    for _ in range(6):
        r.para(line=1.15)
    r.para("Chișinău, 2026", align=C, indent=False, size=16, bold=True, line=1.0)


def abbreviations(r):
    h = r.doc.add_heading(level=1)
    h.paragraph_format.page_break_before = True
    _font(h.add_run("LISTA DE ABREVIERI ȘI DEFINIȚII"), 13, True)
    for a, b in ABBR:
        p = r.para(indent=False, line=1.5)
        p.paragraph_format.left_indent = Cm(3.0)
        p.paragraph_format.first_line_indent = Cm(-3.0)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(3.0))
        _font(p.add_run(a), 12, True)
        _font(p.add_run("\t– " + b), 12)


def bibliography(r):
    r.chapter_title("Bibliografie", numbered=False)
    for i, k in enumerate(r.refs, 1):
        p = r.para(indent=False, line=1.5)
        p.paragraph_format.left_indent = Cm(1.0)
        p.paragraph_format.first_line_indent = Cm(-1.0)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(1.0))
        p.paragraph_format.alignment = L
        _font(p.add_run(f"{i}.\t{REFS[k]}"), 12)
    missing = [k for k in r.refs if k not in REFS]
    unused = [k for k in REFS if k not in r.refs]
    if missing or unused:
        print("ATENȚIE referințe lipsă:", missing, "nefolosite:", unused)


# ---------------------------------------------------------------- anexe
def source(path, names=None):
    src = open(path, encoding="utf-8").read()
    if not names:
        return src.rstrip("\n").split("\n")
    tree = ast.parse(src)
    lines = src.split("\n")
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            start = node.lineno - 1 - len(node.decorator_list)
            seg = lines[start:node.end_lineno]
            indent = len(seg[0]) - len(seg[0].lstrip())
            out += [ln[indent:] for ln in seg] + [""]
    return out[:-1]


def annex(r, letter, title, intro, lines):
    h = r.doc.add_heading(level=1)
    h.paragraph_format.page_break_before = True
    _font(h.add_run(f"ANEXA {letter}"), 13, True)
    r.para(title, align=C, indent=False, bold=True, space_after=6)
    if intro:
        r.para(intro)
    if lines:
        r.code(lines)


def annexes(r):
    annex(r, "A", "Recunoașterea cuvintelor și decizia în flux continuu",
          "Anexa conține modulul word_recognizer.py, care extrage trăsăturile din fiecare cadru, "
          "construiește fereastra de timp, rulează rețeaua LSTM și decide momentul în care un "
          "cuvânt este adăugat la mesaj.",
          source("src/gesture/word_recognizer.py"))
    annex(r, "B", "Rularea rețelelor neuronale cu NumPy",
          "Anexa conține modulul numpy_models.py, care exportă ponderile modelelor Keras și "
          "implementează straturile Conv1D, LSTM și Dense pentru rularea fără TensorFlow.",
          source("src/gesture/numpy_models.py"))
    annex(r, "C", "Pregătirea semnelor pentru avatar",
          "Anexa conține funcțiile din modulul text_to_sign.py care împart textul în semne, "
          "pregătesc secvența de mișcare, aleg exemplul tipic al unui semn și calculează "
          "poziția cotului.",
          source("src/sign_output/text_to_sign.py",
                 {"tokens_with_display", "prepare_sequence", "_elbow", "_typical_kaggle"}))
    annex(r, "D", "Instrucțiuni de instalare și utilizare", None, None)
    r.text(
        "Aplicația necesită sistemul de operare Windows 10 sau 11, o cameră web și Python 3.12. "
        "Pentru instalare se creează un mediu virtual în dosarul proiectului și se instalează "
        "bibliotecile cu versiunile fixate: numpy 1.26.4, opencv-python 4.10.0.84, mediapipe "
        "0.10.14, protobuf 4.25.3, tensorflow 2.16.2, pandas 2.2.3, scikit-learn, pillow, "
        "pywin32, SpeechRecognition și sounddevice. TensorFlow este necesar doar pentru "
        "reantrenarea modelelor.",
        "Aplicația se pornește din dosarul sign-translator cu comanda "
        "venv\\Scripts\\python.exe src\\app.py. La pornire se deschide camera și apare modul "
        "„Eu fac semne”. Semnele se execută cu mâna bine vizibilă, la o distanță de circa un "
        "metru de cameră, iar după fiecare semn mâna se coboară sau se oprește o clipă. Pentru "
        "scrierea unui nume se alege „Litere (pentru nume)”, iar după ultima literă se apasă "
        "„Gata cuvântul”.",
        "Pentru răspuns se alege cardul „Eu vorbesc sau scriu”. Mesajul se tastează și se "
        "trimite cu tasta Enter sau cu butonul „Arată semnele”, se alege din mesajele rapide "
        "sau se rostește după apăsarea butonului verde. Recunoașterea vorbirii necesită "
        "internet și un microfon. Butoanele „Avatar” și „Viteza semnelor” schimbă tipul "
        "avatarului și viteza animației.",
        "Modelele pot fi reantrenate cu programele din dosarul src\\gesture: record_session.py "
        "și record_letters.py înregistrează date noi, iar train_combined.py și train_letters.py "
        "antrenează rețelele și scriu rezultatele în dosarul results. Programele "
        "simulate_stream.py și make_figures_final.py din dosarul src\\evaluation reproduc "
        "evaluarea și figurile din capitolul 6.",
    )


def main():
    r = Report()
    title_page(r)
    r.page_break()
    r.toc()
    abbreviations(r)
    r.numbered_section()
    p1.introducere(r)
    p1.capitolul1(r)
    p1.capitolul2(r)
    p2.capitolul3(r)
    p3.capitolul4(r)
    p3.capitolul5(r)
    p4.capitolul6(r)
    p4.concluzii(r)
    bibliography(r)
    annexes(r)
    r.save(OUT)
    print("salvat", OUT, "referinte", len(r.refs))


if __name__ == "__main__":
    main()
