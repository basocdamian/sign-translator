"""Citirea camerei pe un fir de execuție separat.

Problema: cap.read() așteaptă până vine cadrul următor de la cameră (~33 ms).
Dacă aplicația citește și apoi prelucrează pe rând, timpii se adună și
aplicația merge mai încet decât ar putea.

Soluția: un fir separat citește cadrele încontinuu și păstrează doar cel mai
nou. Aplicația ia cadrul gata citit, fără să aștepte, și îl prelucrează.

Folosire:
    cam = CameraStream(0)
    ok, frame = cam.read()     # ok=False dacă nu a venit niciun cadru NOU
    cam.release()
"""
import threading
import time

import cv2


class CameraStream:
    def __init__(self, index=0):
        self.index = index
        self.cap = None            # se deschide în fundal (durează ~2 s)
        self.lock = threading.Lock()
        self.frame = None
        self.frame_id = 0          # crește la fiecare cadru nou
        self.read_id = 0           # ultimul cadru dat aplicației
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        self.cap = cv2.VideoCapture(self.index)
        while self.running:
            if not self.cap.isOpened():
                # camera lipsă sau ocupată de alt program: reîncercăm la 1 s,
                # fără să blocăm restul aplicației
                time.sleep(1.0)
                self.cap.release()
                self.cap = cv2.VideoCapture(self.index)
                continue
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)       # pauză mică, ca firul să nu ocupe procesorul
                continue
            with self.lock:
                self.frame = frame
                self.frame_id += 1

    def read(self):
        """Întoarce cel mai nou cadru, doar dacă nu a fost deja dat."""
        with self.lock:
            if self.frame is None or self.frame_id == self.read_id:
                return False, None
            self.read_id = self.frame_id
            return True, self.frame.copy()

    def release(self):
        self.running = False
        self.thread.join(timeout=3)
        if self.cap is not None:
            self.cap.release()
