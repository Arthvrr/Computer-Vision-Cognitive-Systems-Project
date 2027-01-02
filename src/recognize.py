import os
import time

import numpy as np
import torch
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

from src.landmarks import is_valid, normalize, normalize_pairs
from src.model import MLP

HAGRID_ASPECT = 9 / 16
VETO = 0.9


def load_mlp(path):
    ckpt = torch.load(path)
    mlp = MLP(n_in=ckpt.get("n_in", 42), n_out=len(ckpt["classes"]))
    mlp.load_state_dict(ckpt["state_dict"])
    return mlp.eval(), ckpt["classes"]


def predict(mlp, classes, x):
    with torch.no_grad():
        p = mlp(torch.tensor(x, dtype=torch.float32)).softmax(dim=1)[0]
    k = int(p.argmax())
    return classes[k], float(p[k]), {c: float(v) for c, v in zip(classes, p)}


class Recognizer:
    def __init__(self, model_path="models/mlp.pt", pair_path="models/mlp_two_hands.pt",
                 task_path="models/hand_landmarker.task", num_hands=2):
        self.mlp, self.classes = load_mlp(model_path)
        self.pair_mlp, self.pair_classes = load_mlp(pair_path) if os.path.exists(pair_path) else (None, None)
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=task_path),
            running_mode=RunningMode.IMAGE,
            num_hands=num_hands,
        )
        self.detector = HandLandmarker.create_from_options(options)
        self.timing = {"mediapipe": 0.0, "mlp": 0.0}

    def __call__(self, rgb):
        t0 = time.perf_counter()
        result = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        t1 = time.perf_counter()
        out = self.classify(result, rgb.shape)
        self.timing = {"mediapipe": (t1 - t0) * 1000, "mlp": (time.perf_counter() - t1) * 1000}
        return out

    def classify(self, result, shape):
        h, w = shape[:2]
        hands = [np.array([[p.x, p.y] for p in lms], dtype=np.float32) for lms in result.hand_landmarks]
        shapes = [hand * [(w / h) / HAGRID_ASPECT, 1] for hand in hands]
        valid = [bool(is_valid(s[None])[0]) for s in shapes]

        singles = []
        for hand, s, ok in zip(hands, shapes, valid):
            position = (float(hand[9, 0]), float(hand[9, 1]))
            if ok:
                gesture, conf, probs = predict(self.mlp, self.classes, normalize(s[None].astype(np.float32)).reshape(1, 42))
            else:
                gesture, conf, probs = "no_gesture", 1.0, {"no_gesture": 1.0}
            singles.append({"gesture": gesture, "confidence": conf, "position": position, "landmarks": hand, "probs": probs})

        busy = any(r["gesture"] != "no_gesture" and r["confidence"] >= VETO for r in singles)
        if self.pair_mlp is not None and len(hands) == 2 and all(valid) and not busy:
            order = sorted(range(2), key=lambda i: shapes[i][0, 0])
            pair = np.stack([shapes[i] for i in order])[None].astype(np.float32)
            gesture, conf, probs = predict(self.pair_mlp, self.pair_classes, normalize_pairs(pair).reshape(1, 84))
            if gesture != "no_gesture":
                position = tuple(float(v) for v in (hands[0][9] + hands[1][9]) / 2)
                landmarks = np.concatenate([hands[i] for i in order])
                return [{"gesture": gesture, "confidence": conf, "position": position, "landmarks": landmarks, "probs": probs}]
        return singles
