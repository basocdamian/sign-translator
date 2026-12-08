"""Diagramele raportului (arhitectura, punctele mâinii, rețelele).
Rulare din folderul sign-translator:
    venv\\Scripts\\python.exe raport\\generator\\diagrams.py
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = os.path.join("results", "figuri_final")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
BLUE, LIGHT, PALE, GOLD, INK = "#2a6fdb", "#7fa8e8", "#e6eefb", "#c79a1e", "#1a1a1a"


def box(ax, x, y, w, h, text, fc=PALE, ec=BLUE, fs=11, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=INK, weight="bold" if bold else "normal", wrap=True)


def arrow(ax, a, b, color=INK):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.2, color=color))


# ---------------------------------------------------------------- arhitectura
fig, ax = plt.subplots(figsize=(11, 6.2))
ax.set_xlim(0, 11)
ax.set_ylim(0, 6.2)
ax.axis("off")
ax.text(0.1, 5.9, "Direcția 1: semne → text și voce", fontsize=12, weight="bold", color=BLUE)
r1 = [("Cameră web\n(OpenCV, fir separat)", 0.1), ("MediaPipe Hands\n21 puncte / mână", 2.25),
      ("Normalizare\n(față de încheietură)", 4.4)]
for t, x in r1:
    box(ax, x, 4.55, 1.85, 1.0, t)
for i in range(2):
    arrow(ax, (r1[i][1] + 1.85, 5.05), (r1[i + 1][1], 5.05))
box(ax, 6.65, 5.0, 2.0, 0.75, "CNN 1D – litere\n(un cadru, 63 valori)")
box(ax, 6.65, 4.05, 2.0, 0.75, "LSTM – cuvinte, J, Z\n(fereastră 1,6 s)")
arrow(ax, (6.25, 5.05), (6.65, 5.35))
arrow(ax, (6.25, 5.05), (6.65, 4.45))
box(ax, 9.0, 4.55, 1.9, 1.0, "Decizie: prag,\nsfârșitul semnului")
arrow(ax, (8.65, 5.35), (9.0, 5.1))
arrow(ax, (8.65, 4.45), (9.0, 4.95))
box(ax, 9.0, 3.25, 1.9, 0.8, "Mesaj text +\nvoce (SAPI)", fc="#fff4d6", ec=GOLD)
arrow(ax, (9.95, 4.55), (9.95, 4.05))

ax.text(0.1, 2.75, "Direcția 2: voce sau text → semne", fontsize=12, weight="bold", color=BLUE)
r2 = [("Microfon → STT\n(Google, ro-RO)", 0.1, 1.45), ("Text tastat /\nmesaj rapid", 0.1, 0.25)]
for t, x, y in r2:
    box(ax, x, y, 1.85, 0.95, t)
box(ax, 2.35, 0.85, 1.9, 1.0, "Dicționar RO → semn\n(cuvinte, expresii)")
arrow(ax, (1.95, 1.9), (2.35, 1.5))
arrow(ax, (1.95, 0.7), (2.35, 1.2))
box(ax, 4.65, 1.45, 2.0, 0.95, "Semn cunoscut:\nsecvența tipică")
box(ax, 4.65, 0.25, 2.0, 0.95, "Cuvânt necunoscut:\nliteră cu literă")
arrow(ax, (4.25, 1.5), (4.65, 1.9))
arrow(ax, (4.25, 1.2), (4.65, 0.7))
box(ax, 7.05, 0.85, 1.75, 1.0, "Tranziții +\nnetezire")
arrow(ax, (6.65, 1.9), (7.05, 1.5))
arrow(ax, (6.65, 0.7), (7.05, 1.2))
box(ax, 9.15, 0.85, 1.75, 1.0, "Avatar 3D (Blender)\nsau 2D", fc="#fff4d6", ec=GOLD)
arrow(ax, (8.8, 1.35), (9.15, 1.35))
ax.text(5.5, 3.05, "Date: set propriu (cameră laptop) + Google ISLR (Kaggle, 21 persoane)  •  "
        "modele rulate cu NumPy", ha="center", fontsize=10.5, color="#555555")
fig.savefig(os.path.join(OUT, "f_arhitectura.png"))
plt.close(fig)

# ---------------------------------------------------------------- punctele mâinii
f = sorted(glob.glob("data/letters/*/B.csv"))[0]
pts = pd.read_csv(f, header=None).values[10].reshape(21, 3)
conn = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
        (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
        (17, 18), (18, 19), (19, 20)]
fig, ax = plt.subplots(figsize=(4.6, 5.2))
for a, b in conn:
    ax.plot(pts[[a, b], 0], -pts[[a, b], 1], color=LIGHT, lw=2.5, zorder=1)
ax.scatter(pts[:, 0], -pts[:, 1], s=70, color=BLUE, zorder=2, edgecolor="white")
names = {0: "încheietura", 4: "vârf deget mare", 8: "vârf arătător", 12: "vârf mijlociu",
         16: "vârf inelar", 20: "vârf deget mic"}
for i, (x, y, _) in enumerate(pts):
    ax.text(x + 0.03, -y, str(i), fontsize=9, va="center", color=INK)
legend = "\n".join(f"{i} – {n}" for i, n in names.items())
ax.text(pts[:, 0].max() + 0.25, -pts[:, 1].mean(), legend, fontsize=10, va="center",
        color="#333333", linespacing=1.6)
ax.set_aspect("equal")
ax.axis("off")
fig.savefig(os.path.join(OUT, "f_puncte_mana.png"))
plt.close(fig)

# ---------------------------------------------------------------- rețelele
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
nets = [("CNN 1D pentru litere", ["Intrare 21 × 3", "Conv1D 32, nucleu 3, ReLU",
                                  "Conv1D 64, nucleu 3, ReLU", "Flatten",
                                  "Dropout 0,3", "Dense 64, ReLU", "Softmax 24 litere"]),
        ("LSTM pentru cuvinte", ["Intrare 30 cadre × 132", "LSTM 96 (secvență)",
                                 "LSTM 96 (ultima stare)", "Dropout 0,3", "Dense 64, ReLU",
                                 "Softmax 26 clase"])]
for ax, (title, layers) in zip(axes, nets):
    ax.set_xlim(0, 4)
    ax.set_ylim(0, len(layers) * 0.9 + 0.4)
    ax.axis("off")
    ax.set_title(title, fontsize=12, weight="bold")
    for k, name in enumerate(layers):
        y = (len(layers) - 1 - k) * 0.9 + 0.2
        last = k in (0, len(layers) - 1)
        box(ax, 0.5, y, 3.0, 0.6, name, fc="#fff4d6" if last else PALE, ec=GOLD if last else BLUE)
        if k:
            arrow(ax, (2.0, y + 0.9), (2.0, y + 0.6))
fig.savefig(os.path.join(OUT, "f_retele.png"))
plt.close(fig)
print("diagrame in", OUT)
