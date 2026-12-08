"""Test de microfon: găsește intrarea care te aude cu adevărat.

Pentru fiecare microfon posibil:
  1. ascultă 1,5 s de LINIȘTE (nu vorbi);
  2. ascultă 3 s în care VORBEȘTI („unu, doi, trei, patru, cinci”);
  3. compară volumul: un microfon bun are vorbirea mult mai tare decât liniștea.
La final alege cel mai bun microfon, îl salvează în data/microfon.txt (aplicația
îl folosește de acum) și încearcă recunoașterea textului la Google (internet).

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\speech\\test_microfon.py
"""
import os
import time

import numpy as np
import sounddevice as sd
import speech_recognition as sr

CONFIG = os.path.join("data", "microfon.txt")


def candidates():
    """Microfoanele reale (fără Steam, Stereo Mix, Sound Mapper)."""
    apis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        name = d["name"].lower()
        if d["max_input_channels"] < 1:
            continue
        if any(x in name for x in ("steam", "stereo mix", "mapper", "primary sound")):
            continue
        out.append((i, f'{d["name"]} [{apis[d["hostapi"]]["name"]}]'))
    return out


def rate_for(dev):
    try:
        sd.check_input_settings(device=dev, samplerate=16000, channels=1, dtype="int16")
        return 16000
    except Exception:
        return int(sd.query_devices(dev)["default_samplerate"])


def record(dev, rate, seconds):
    x = sd.rec(int(rate * seconds), samplerate=rate, channels=1, dtype="int16", device=dev)
    sd.wait()
    return x[:, 0]


def rms(x):
    return float(np.sqrt(np.mean(x.astype("float32") ** 2)))


def bar(v, top=3000):
    n = int(min(v / top, 1) * 30)
    return "#" * n + "." * (30 - n)


def main():
    devs = candidates()
    print(f"Am gasit {len(devs)} intrari de microfon de testat.")
    print("La fiecare: intai LINISTE, apoi VORBESTI 3 secunde.")
    input("Apasa Enter cand esti gata... ")
    print()
    results = []
    for k, (dev, name) in enumerate(devs, 1):
        rate = rate_for(dev)
        print(f"--- [{k}/{len(devs)}] {name}")
        try:
            print("   LINISTE, nu vorbi...", end="", flush=True)
            quiet = record(dev, rate, 1.5)
            print(" gata.")
            for c in (3, 2, 1):
                print(f"   VORBESTE in {c}...", end="\r", flush=True)
                time.sleep(0.7)
            print("   >>> VORBESTE ACUM: „unu, doi, trei, patru, cinci” <<<")
            loud = record(dev, rate, 3.0)
        except Exception as e:
            print(f"   nu se poate deschide: {str(e)[:70]}\n")
            continue
        q, l = rms(quiet), rms(loud)
        ratio = l / max(q, 1.0)
        print(f"   liniste {q:7.1f}  {bar(q)}")
        print(f"   vorbire {l:7.1f}  {bar(l)}   raport {ratio:.1f}x\n")
        results.append((ratio, l, dev, name, rate, loud))

    good = [r for r in results if r[0] >= 1.8]
    if not good:
        print("NICIUN microfon nu a auzit vorbirea.")
        print("Verifica: Setari Windows > Sistem > Sunet > Intrare: microfonul ales,")
        print("volumul lui (sa nu fie 0 sau mut) si bara care se misca cand vorbesti.")
        return
    ratio, l, dev, name, rate, audio = max(good, key=lambda r: r[0])
    os.makedirs("data", exist_ok=True)
    with open(CONFIG, "w", encoding="utf-8") as f:
        f.write(f"{name}\n")
    print(f"CEL MAI BUN: {name} (raport {ratio:.1f}x). Salvat in {CONFIG}.")

    if ratio < 3:
        print("Microfonul te aude, dar INCET. Pentru rezultate mai bune: Setari Windows >")
        print("Sistem > Sunet > Intrare > Microphone (Realtek) > volum 100%, si vorbeste mai aproape.")
    print("Trimit inregistrarea la Google (ro-RO), amplificata automat...")
    x = audio.astype("float32") - audio.mean()
    x *= min(20000.0 / max(np.abs(x).max(), 1.0), 30.0)
    audio = np.clip(x, -32768, 32767).astype(np.int16)
    try:
        text = sr.Recognizer().recognize_google(sr.AudioData(audio.tobytes(), rate, 2),
                                                language="ro-RO")
        print(f"TEXT RECUNOSCUT: {text}")
    except sr.UnknownValueError:
        print("Google nu a inteles textul (vorbeste mai tare / mai aproape).")
    except sr.RequestError as e:
        print(f"Eroare de internet: {e}")


if __name__ == "__main__":
    main()
