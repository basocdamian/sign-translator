"""Test pentru microfoane: arată cât sunet primește fiecare microfon.

Pentru fiecare microfon înregistrează 3 secunde. VORBEȘTE TARE în acest timp.
La final vezi volumul fiecăruia:
- 0           = microfonul nu primește nimic (oprit, blocat de Windows sau nefolosit)
- sub 100     = aproape liniște
- peste 300   = te aude bine

Rulare (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\speech\\mic_test.py
"""
import numpy as np
import sounddevice as sd

RATE = 16000
SECONDS = 3

# folosim doar microfoanele din sistemul "MME" (cel mai compatibil pe Windows)
mme = [i for i, h in enumerate(sd.query_hostapis()) if h["name"] == "MME"][0]
mics = [(i, d["name"]) for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"] > 0 and d["hostapi"] == mme
        and "Mapper" not in d["name"]]

results = []
for i, name in mics:
    input(f"\nApasa Enter, apoi VORBESTE 3 secunde -> microfonul [{i}] {name}")
    try:
        audio = sd.rec(RATE * SECONDS, samplerate=RATE, channels=1,
                       dtype="int16", device=i)
        sd.wait()
        vol = float(np.sqrt(np.mean(audio.astype("float32") ** 2)))
        peak = int(np.max(np.abs(audio)))
        print(f"   volum mediu: {vol:.0f}   varf: {peak}")
        results.append((vol, i, name))
    except Exception as e:
        print(f"   eroare: {e}")

print("\nREZULTAT:")
for vol, i, name in sorted(results, reverse=True):
    print(f"   [{i}] {name}: volum {vol:.0f}")
if results:
    best = max(results)
    print(f"\nCel mai bun microfon: [{best[1]}] {best[2]}")
