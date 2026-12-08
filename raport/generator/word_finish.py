"""Deschide raportul în Word, actualizează cuprinsul, salvează și exportă PDF.
Rulare (cu Python-ul proiectului, care are pywin32):
    venv\\Scripts\\python.exe raport\\generator\\word_finish.py raport\\Raport_proiect_de_an_final.docx
"""
import os
import sys

import win32com.client

path = os.path.abspath(sys.argv[1])
pdf = os.path.splitext(path)[0] + ".pdf"
word = win32com.client.DispatchEx("Word.Application")
word.Visible = False
word.DisplayAlerts = 0
try:
    doc = word.Documents.Open(path)
    for toc in doc.TablesOfContents:
        toc.Update()
    doc.Fields.Update()
    for toc in doc.TablesOfContents:
        toc.Update()
    doc.Save()
    doc.ExportAsFixedFormat(pdf, 17)        # 17 = PDF
    pages = doc.ComputeStatistics(2)        # 2 = pagini
    doc.Close(False)
    print("ok", pages, "pagini ->", pdf)
finally:
    word.Quit()
