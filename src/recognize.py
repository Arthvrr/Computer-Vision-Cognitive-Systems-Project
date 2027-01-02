import numpy as np
import torch
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode

from src.landmarks import is_valid, normalize
from src.model import MLP

HAGRID_ASPECT = 9 / 16


class Recognizer:
    def __init__(self, model_path="models/mlp.pt", task_path="models/hand_landmarker.task", num_hands=1):
        ckpt = torch.load(model_path)
        self.classes = ckpt["classes"]
        self.mlp = MLP(n_out=len(self.classes))
        self.mlp.load_state_dict(ckpt["state_dict"])
        self.mlp.eval()
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=task_path),
            running_mode=RunningMode.IMAGE,
            num_hands=num_hands,
        )
        self.detector = HandLandmarker.create_from_options(options)

    def __call__(self, rgb):
        result = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        h, w = rgb.shape[:2]
        out = []
        for lms in result.hand_landmarks:
            hand = np.array([[p.x, p.y] for p in lms], dtype=np.float32)[None]
            position = (float(hand[0, 9, 0]), float(hand[0, 9, 1]))
            shape = hand.copy()
            shape[..., 0] *= (w / h) / HAGRID_ASPECT
            if not is_valid(shape)[0]:
                out.append({"gesture": "no_gesture", "confidence": 1.0, "position": position, "landmarks": hand[0]})
                continue
            x = torch.tensor(normalize(shape).reshape(1, 42))
            with torch.no_grad():
                p = self.mlp(x).softmax(dim=1)[0]
            k = int(p.argmax())
            out.append({"gesture": self.classes[k], "confidence": float(p[k]), "position": position, "landmarks": hand[0]})
        return out
