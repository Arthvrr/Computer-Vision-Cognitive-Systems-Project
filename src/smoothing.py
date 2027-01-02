N_FRAMES = 5
THRESHOLD = 0.9


class GestureFilter:
    def __init__(self, n_frames=N_FRAMES, threshold=THRESHOLD):
        self.n_frames = n_frames
        self.threshold = threshold
        self.current = None
        self.count = 0
        self.fired = False

    def update(self, hands):
        confident = [h for h in hands if h["gesture"] != "no_gesture" and h["confidence"] >= self.threshold]
        gesture = max(confident, key=lambda h: h["confidence"])["gesture"] if confident else None
        if gesture != self.current:
            self.current, self.count, self.fired = gesture, 0, False
        self.count += 1
        if gesture is not None and self.count >= self.n_frames and not self.fired:
            self.fired = True
            return gesture
        return None

    @property
    def stable(self):
        return self.current if self.current is not None and self.count >= self.n_frames else None

    @property
    def progress(self):
        return 0.0 if self.current is None else min(self.count / self.n_frames, 1.0)
