"""Capturi ale aplicației pentru raport/prezentare, FĂRĂ cameră (imaginea ei e
înlocuită cu un dreptunghi gri, deci fața nu apare).
    venv\\Scripts\\python.exe raport\\generator\\app_screenshots.py dosar_iesire
"""
import os
import sys
import tkinter as tk

sys.path.insert(0, "src")
from PIL import ImageGrab  # noqa: E402

import app as appmod  # noqa: E402

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)


class FakeCamera:
    def __init__(self, *a):
        pass

    def read(self):
        return False, None

    def release(self):
        pass


appmod.CameraStream = FakeCamera
appmod.speak = lambda *x, **k: None
root = tk.Tk()
root.attributes("-topmost", True)
root.geometry("+0+0")
a = appmod.App(root)


def grab(name):
    root.lift()
    root.update()
    x, y = root.winfo_rootx(), root.winfo_rooty()
    ImageGrab.grab((x, y, x + root.winfo_width(), y + root.winfo_height())).save(
        os.path.join(OUT, name + ".png"))
    print("captura", name, flush=True)


def step1():
    a.show_mode(2)
    a.say_and_show("Mulțumesc")
    root.after(1100, lambda: grab("avatar_multumesc"))
    root.after(2600, step2)


def step2():
    a.say_and_show("Bună ziua")
    root.after(900, lambda: grab("avatar_buna_ziua"))
    root.after(2600, step3)


def step3():
    a.say_and_show("Ana")
    root.after(800, lambda: grab("avatar_litere"))
    root.after(1500, a.close)


root.after(2500, step1)
root.mainloop()
