"""Funcții de formatare pentru raport, după regulile UTM:
Times New Roman 12, justify, interval 1,5, alineat 1,25 cm; margini sus/jos/stânga
20 mm, dreapta 10 mm; capitole 13 pt bold centrat, majuscule, pagină nouă;
subcapitole 12 pt bold, la stânga; figuri centrate cu denumirea bold dedesubt;
tabele cu denumirea deasupra, la dreapta, text 11 pt interval 1; cod Courier New 10."""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt, RGBColor

FONT = "Times New Roman"
J, C, L, R = (WD_ALIGN_PARAGRAPH.JUSTIFY, WD_ALIGN_PARAGRAPH.CENTER,
              WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT)


def _font(run, size=12, bold=False, italic=False, name=FONT):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(k), name)


def _field(paragraph, code, placeholder=""):
    """Câmp Word (PAGE, TOC...)."""
    r = paragraph.add_run()
    b = OxmlElement("w:fldChar")
    b.set(qn("w:fldCharType"), "begin")
    r._element.append(b)
    r2 = paragraph.add_run()
    t = OxmlElement("w:instrText")
    t.set(qn("xml:space"), "preserve")
    t.text = code
    r2._element.append(t)
    r3 = paragraph.add_run()
    s = OxmlElement("w:fldChar")
    s.set(qn("w:fldCharType"), "separate")
    r3._element.append(s)
    r4 = paragraph.add_run(placeholder)
    r5 = paragraph.add_run()
    e = OxmlElement("w:fldChar")
    e.set(qn("w:fldCharType"), "end")
    r5._element.append(e)
    return [r, r2, r3, r4, r5]


class Report:
    def __init__(self):
        self.doc = Document()
        self.chapter = 0
        self.fig = 0
        self.tab = 0
        self.eq = 0
        self.refs = []          # cheile în ordinea primei citări
        self._setup()

    # ------------------------------------------------------------ stiluri
    def _setup(self):
        d = self.doc
        s = d.sections[0]
        s.page_width, s.page_height = Mm(210), Mm(297)
        s.top_margin = s.bottom_margin = s.left_margin = Mm(20)
        s.right_margin = Mm(10)
        s.header_distance = s.footer_distance = Mm(10)
        st = d.styles["Normal"]
        st.font.name, st.font.size = FONT, Pt(12)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        pf = st.paragraph_format
        pf.space_before = pf.space_after = Pt(0)
        pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
        pf.widow_control = True
        for name, size, align, lvl in (("Heading 1", 13, C, 0), ("Heading 2", 12, L, 1)):
            h = d.styles[name]
            h.font.name, h.font.size, h.font.bold = FONT, Pt(size), True
            h.font.italic = False
            h.font.color.rgb = RGBColor(0, 0, 0)
            rpr = h.element.get_or_add_rPr()
            rf = rpr.find(qn("w:rFonts"))
            if rf is None:
                rf = OxmlElement("w:rFonts")
                rpr.insert(0, rf)
            for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                rf.set(qn(k), FONT)
            for k in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
                if rf.get(qn(k)) is not None:
                    del rf.attrib[qn(k)]
            hp = h.paragraph_format
            hp.alignment = align
            hp.first_line_indent = Cm(0)
            hp.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
            hp.keep_with_next = True
            hp.space_before = Pt(0 if lvl == 0 else 12)
            hp.space_after = Pt(12 if lvl == 0 else 6)
        for name, indent in (("TOC 1", 0), ("TOC 2", 0.6)):
            t = d.styles[name] if name in [x.name for x in d.styles] else d.styles.add_style(name, 1)
            t.font.name, t.font.size = FONT, Pt(12)
            t.paragraph_format.left_indent = Cm(indent)
            t.paragraph_format.space_after = Pt(0)
            t.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE

    # ------------------------------------------------------------ elemente de bază
    def para(self, text="", align=J, indent=True, size=12, bold=False, italic=False,
             space_after=0, space_before=0, keep_next=False, line=1.5):
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.alignment = align
        pf.first_line_indent = Cm(1.25) if indent else Cm(0)
        pf.space_after, pf.space_before = Pt(space_after), Pt(space_before)
        pf.line_spacing = line
        pf.keep_with_next = keep_next
        if text:
            self._rich(p, text, size, bold, italic)
        return p

    def _rich(self, p, text, size=12, bold=False, italic=False):
        """Text cu **bold**, _italic_ și citări {cheie} → [n]."""
        import re
        text = re.sub(r"\{([a-z0-9_,]+)\}", lambda m: self.cite(*m.group(1).split(",")), text)
        for part in re.split(r"(\*\*[^*]+\*\*|__[^_]+__|(?<![\w.])[a-zA-Zα-ω]_(?:\([^)]*\)|[0-9a-z]+))", text):
            if not part:
                continue
            m = re.fullmatch(r"([a-zA-Zα-ω])_(\([^)]*\)|[0-9a-z]+)", part)
            if m:
                _font(p.add_run(m.group(1)), size, bold, italic)
                sub = m.group(2)
                sub = sub[1:-1] if sub.startswith("(") else sub
                r = p.add_run(sub)
                _font(r, size, bold, italic)
                r.font.subscript = True
                continue
            if part.startswith("**"):
                _font(p.add_run(part[2:-2]), size, True, italic)
            elif part.startswith("__"):
                _font(p.add_run(part[2:-2]), size, bold, True)
            else:
                _font(p.add_run(part), size, bold, italic)

    def cite(self, *keys):
        nums = []
        for k in keys:
            if k not in self.refs:
                self.refs.append(k)
            nums.append(self.refs.index(k) + 1)
        return "[" + ", ".join(str(n) for n in nums) + "]"

    def text(self, *paragraphs):
        for t in paragraphs:
            self.para(t)

    def chapter_title(self, title, numbered=True):
        if numbered:
            self.chapter += 1
            self.fig = self.tab = self.eq = 0
            title = f"{self.chapter} {title}"
        h = self.doc.add_heading(level=1)
        h.paragraph_format.page_break_before = True
        _font(h.add_run(title.upper()), 13, True)
        return h

    def section(self, title):
        h = self.doc.add_heading(level=2)
        _font(h.add_run(title), 12, True)

    def dash_list(self, items):
        """Enumerare simplă: liniuță, literă mică, „;” la sfârșit, „.” la ultima."""
        for i, it in enumerate(items):
            end = "." if i == len(items) - 1 else ";"
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.alignment = J
            pf.left_indent = Cm(1.25 + 0.75)
            pf.first_line_indent = Cm(-0.75)
            pf.line_spacing = 1.5
            pf.tab_stops.add_tab_stop(Cm(2.0))
            pf.keep_with_next = i < len(items) - 1
            self._rich(p, "–\t" + it.rstrip(";.") + end)

    def letter_list(self, items):
        """Enumerare cu litere latine a), b) ... (pentru elemente la care se face referință)."""
        for i, it in enumerate(items):
            end = "." if i == len(items) - 1 else ";"
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.alignment = J
            pf.left_indent = Cm(1.25 + 0.75)
            pf.first_line_indent = Cm(-0.75)
            pf.line_spacing = 1.5
            pf.keep_with_next = i < len(items) - 1
            self._rich(p, f"{'abcdefghij'[i]})\t" + it.rstrip(";.") + end)

    def figure(self, path, caption, width_cm=15.0):
        self.fig += 1
        num = f"{self.chapter}.{self.fig}" if self.chapter else f"{self.fig}"
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.alignment = C
        pf.first_line_indent = Cm(0)
        pf.keep_with_next = True
        pf.line_spacing = 1.0
        pf.space_before = Pt(6)
        p.add_run().add_picture(path, width=Cm(width_cm))
        c = self.para(f"Figura {num} – {caption}", align=C, indent=False, bold=True,
                      space_after=6)
        c.paragraph_format.keep_with_next = False
        return num

    def next_fig(self):
        return f"{self.chapter}.{self.fig + 1}"

    def next_tab(self):
        return f"{self.chapter}.{self.tab + 1}"

    def next_eq(self):
        return f"({self.chapter}.{self.eq + 1})"

    def table(self, caption, header, rows, widths_cm=None, font_size=11, align_cols=None):
        self.tab += 1
        num = f"{self.chapter}.{self.tab}"
        cp = self.para(f"Tabelul {num} – {caption}", align=R, indent=False, bold=True,
                       keep_next=True, space_before=6)
        cp.paragraph_format.line_spacing = 1.5
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, row in enumerate([header] + rows):
            tr = t.rows[i]._tr
            trpr = tr.get_or_add_trPr()
            cant = OxmlElement("w:cantSplit")
            trpr.append(cant)
            if i == 0:
                hdr = OxmlElement("w:tblHeader")
                trpr.append(hdr)
            for j, val in enumerate(row):
                cell = t.cell(i, j)
                cell.text = ""
                p = cell.paragraphs[0]
                pf = p.paragraph_format
                pf.line_spacing = 1.0
                pf.first_line_indent = Cm(0)
                pf.space_before = pf.space_after = Pt(1)
                if i == 0:
                    pf.alignment = C
                elif align_cols and j < len(align_cols):
                    pf.alignment = align_cols[j]
                else:
                    pf.alignment = L
                if i < len(rows):
                    pf.keep_with_next = True
                self._rich(p, str(val), font_size, bold=(i == 0))
        if widths_cm:
            for row in t.rows:
                for j, w in enumerate(widths_cm):
                    row.cells[j].width = Cm(w)
        self.doc.add_paragraph().paragraph_format.line_spacing = 0.6
        return num

    def formula(self, expr):
        """Formulă centrată, cu numărul (c.n) la dreapta."""
        self.eq += 1
        num = f"({self.chapter}.{self.eq})"
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.first_line_indent = Cm(0)
        pf.line_spacing = 1.5
        pf.space_before = pf.space_after = Pt(3)
        pf.tab_stops.add_tab_stop(Cm(9.0), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Cm(18.0), WD_TAB_ALIGNMENT.RIGHT)
        _font(p.add_run("\t"), 12)
        self._math(p, expr)
        _font(p.add_run("\t" + num), 12)
        return num

    def _math(self, p, expr):
        """Expresie simplă: _{...} indice, ^{...} exponent, restul italic/normal."""
        import re
        for part in re.split(r"(_\{[^}]*\}|\^\{[^}]*\})", expr):
            if not part:
                continue
            if part.startswith("_{"):
                r = p.add_run(part[2:-1])
                _font(r, 12)
                r.font.subscript = True
            elif part.startswith("^{"):
                r = p.add_run(part[2:-1])
                _font(r, 12)
                r.font.superscript = True
            else:
                _font(p.add_run(part), 12)

    def code(self, lines):
        for i, ln in enumerate(lines):
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.first_line_indent = Cm(0)
            pf.left_indent = Cm(0.6)
            pf.line_spacing = 1.0
            pf.alignment = L
            pf.keep_together = True
            _font(p.add_run(ln if ln else " "), 10, name="Courier New")

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    # ------------------------------------------------------------ cuprins / secțiuni
    def toc(self):
        self.para("CUPRINS", align=C, indent=False, size=13, bold=True, space_after=12)
        p = self.doc.add_paragraph()
        _field(p, 'TOC \\o "1-2" \\h \\z \\u', "Cuprinsul se actualizează în Word (F9).")

    def numbered_section(self):
        """Secțiune nouă de la Introducere: numerele de pagină apar jos, la mijloc,
        și continuă numerotarea (foaia de titlu și cuprinsul sunt numărate, dar fără număr)."""
        sec = self.doc.add_section(WD_SECTION.NEW_PAGE)
        sec.footer.is_linked_to_previous = False
        fp = sec.footer.paragraphs[0]
        fp.alignment = C
        fp.paragraph_format.first_line_indent = Cm(0)
        for r in _field(fp, "PAGE", "1"):
            _font(r, 12)
        first = self.doc.sections[0]
        first.footer.is_linked_to_previous = False
        for p in first.footer.paragraphs:
            p.text = ""
        return sec

    def save(self, path):
        self.doc.save(path)
