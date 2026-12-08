"""Recunoașterea vorbirii (Speech-to-Text): vocea persoanei auzitoare -> text.

Cum funcționează:
1. La pornire ascultă 1 secundă "liniștea" din cameră, ca să știe cât de
   zgomotos e fundalul (pragul de volum).
2. Așteaptă până cineva începe să vorbească (volumul trece de prag).
3. Înregistrează până când urmează ~0,8 secunde de liniște (fraza s-a terminat).
4. Trimite fraza la serviciul Google de recunoaștere a vorbirii (în limba
   română) și primește înapoi textul. NECESITĂ INTERNET.

Folosire din alt fișier:
    from speech_to_text import SpeechListener
    listener = SpeechListener()
    text = listener.listen_once()

Test rapid (din folderul sign-translator):
    venv\\Scripts\\python.exe src\\speech\\speech_to_text.py
"""
import queue
import time

import numpy as np
import sounddevice as sd
import speech_recognition as sr

LANGUAGE = "ro-RO"        # limba vorbită de persoana auzitoare
MIC_NAME = "Realtek"      # partea din numele microfonului real (nu "Steam")
RATE = 16000              # 16000 de valori pe secundă: suficient pentru voce
CHUNK = 0.1               # citim sunetul în bucăți de 0,1 secunde
SILENCE_END = 1.2         # câte secunde de liniște înseamnă "fraza s-a terminat"
MAX_PHRASE = 10           # o frază durează cel mult 10 secunde
MIN_PHRASE = 2.5          # dar înregistrăm cel puțin 2,5 s de la primul sunet (pauzele dintre cuvinte)
WAIT_MAX = 6              # după 6 secunde fără prag declanșat, încercăm oricum
CONFIG = "data/microfon.txt"  # microfonul ales de test_microfon.py


def find_microphone(name=MIC_NAME):
    """Caută microfonul: întâi cel ales de test_microfon.py (data/microfon.txt),
    apoi după nume; dacă nu-l găsește, folosește cel implicit."""
    try:
        with open(CONFIG, encoding="utf-8") as f:
            saved = f.read().strip()
        apis = sd.query_hostapis()
        for i, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0 and \
                    f'{dev["name"]} [{apis[dev["hostapi"]]["name"]}]' == saved:
                return i, saved
    except OSError:
        pass
    for i, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0 and name.lower() in dev["name"].lower():
            return i, dev["name"]
    default = sd.default.device[0]
    return default, sd.query_devices(default)["name"]


class SpeechListener:
    def __init__(self, language=LANGUAGE):
        self.language = language
        self.device, self.device_name = find_microphone()
        self.rate = self._rate()
        self.recognizer = sr.Recognizer()
        self.threshold = self._calibrate()

    def _rate(self):
        """16000 Hz dacă microfonul acceptă, altfel frecvența lui proprie."""
        try:
            sd.check_input_settings(device=self.device, samplerate=RATE, channels=1,
                                    dtype="int16")
            return RATE
        except Exception:
            return int(sd.query_devices(self.device)["default_samplerate"])

    def _volume(self, samples):
        """Cât de tare e sunetul (media pătratelor, apoi radical)."""
        return float(np.sqrt(np.mean(samples.astype("float32") ** 2)))

    def _calibrate(self):
        """Ascultă 1 secundă de liniște și pune pragul puțin peste zgomot."""
        noise = sd.rec(int(self.rate * 1.0), samplerate=self.rate, channels=1,
                       dtype="int16", device=self.device)
        sd.wait()
        # Pragul vechi avea minimul 300, dar microfonul laptopului e încet: vorbirea
        # ajungea la ~150-250, deci nu era auzită niciodată. Acum pragul e doar
        # puțin peste zgomotul măsurat.
        self.noise = self._volume(noise)
        return max(self.noise * 1.4, 40.0)

    def record_phrase(self, on_level=None):
        """Înregistrează o frază: pornește când vocea trece de prag și se oprește
        după SILENCE_END secunde de liniște. Dacă pragul nu se declanșează în
        WAIT_MAX secunde (microfon foarte încet), trimitem totuși ce s-a
        înregistrat, dacă a fost ceva mai tare decât zgomotul: Google decide.
        on_level(v): primește volumul (0..1) la fiecare 0,1 s, pentru indicatorul
        din fereastră."""
        chunk_len = int(self.rate * CHUNK)
        frames, all_chunks, speaking, silent_for, waited = [], [], False, 0.0, 0.0
        loud_run = 0                            # câte bucăți tari la rând (zgomotul are vârfuri izolate)
        peak = 0.0
        # Sunetul vine printr-un „callback” (apelat de placa de sunet) într-o coadă.
        # Varianta veche citea cu stream.read() și pierdea bucăți de sunet când
        # programul era ocupat, iar Google primea vorbire ruptă și nu înțelegea.
        chunks = queue.Queue()
        with sd.InputStream(samplerate=self.rate, channels=1, dtype="int16",
                            device=self.device, blocksize=chunk_len,
                            callback=lambda d, n, t, s: chunks.put(d.copy())):
            while True:
                data = chunks.get(timeout=5)
                vol = self._volume(data)
                peak = max(peak, vol)
                if on_level:
                    on_level(min(vol / (self.threshold * 3), 1.0))
                loud = vol > self.threshold
                all_chunks.append(data.copy())
                if not speaking:
                    loud_run = loud_run + 1 if loud else 0
                    if loud_run >= 2:
                        # vorbirea începe abia după 0,2 s de sunet tare (un vârf de
                        # zgomot, de ex. ventilatorul, nu mai pornește înregistrarea);
                        # păstrăm și 0,5 s dinainte, ca primul cuvânt să nu fie tăiat
                        speaking = True
                        frames = all_chunks[-7:]
                    else:
                        waited += CHUNK
                        if waited >= WAIT_MAX:
                            # pragul nu s-a declanșat: trimitem tot, dacă a fost ceva sunet
                            if peak > self.threshold / 1.4 * 1.15:
                                return np.concatenate(all_chunks).tobytes()
                            return b""
                    continue
                frames.append(data.copy())
                # după ce a început vorbirea, ajunge un prag mai mic (silabele finale
                # și cuvintele spuse mai încet nu trebuie să oprească înregistrarea)
                still = vol > max(self.noise * 1.25, 30.0)
                silent_for = 0.0 if still else silent_for + CHUNK
                long_enough = len(frames) * CHUNK >= MIN_PHRASE
                if (silent_for >= SILENCE_END and long_enough) or len(frames) * CHUNK >= MAX_PHRASE:
                    break
        return np.concatenate(frames).tobytes()

    def recognize(self, raw_audio):
        """Transformă sunetul înregistrat în text. Întoarce "" dacă nu a înțeles."""
        if not raw_audio:
            return ""
        # amplificăm automat: microfonul încet dă un semnal mic, iar Google
        # înțelege mai bine o voce adusă la un volum normal
        x = np.frombuffer(raw_audio, dtype=np.int16).astype("float32")
        x -= x.mean()
        peak = np.abs(x).max()
        if peak > 0:
            x *= min(20000.0 / peak, 30.0)
        raw_audio = np.clip(x, -32768, 32767).astype(np.int16).tobytes()
        audio = sr.AudioData(raw_audio, self.rate, 2)   # 2 octeți per valoare (int16)
        try:
            return self.recognizer.recognize_google(audio, language=self.language)
        except sr.UnknownValueError:
            return ""                               # nu s-a înțeles nimic
        except sr.RequestError as e:
            return f"[Eroare internet: {e}]"

    def listen_once(self, on_level=None):
        """Ascultă o frază și întoarce textul ei."""
        return self.recognize(self.record_phrase(on_level))


if __name__ == "__main__":
    listener = SpeechListener()
    print(f"Microfon: {listener.device_name}")
    print(f"Prag de volum: {listener.threshold:.0f}")
    print("Vorbeste in romana. Ctrl+C pentru iesire.\n")
    try:
        while True:
            print("Ascult...")
            raw = listener.record_phrase()
            t0 = time.perf_counter()
            text = listener.recognize(raw)
            ms = (time.perf_counter() - t0) * 1000
            print(f"Text: {text or '(neinteles)'}   [recunoastere: {ms:.0f} ms]\n")
    except KeyboardInterrupt:
        print("Gata.")
