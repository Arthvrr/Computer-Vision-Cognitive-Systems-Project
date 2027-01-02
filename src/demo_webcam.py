import os
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
TIPS = {4, 8, 12, 16, 20}
COLORS = {
    "palm": (88, 166, 255),
    "like": (52, 211, 153),
    "dislike": (248, 113, 113),
    "mute": (167, 139, 250),
    "fist": (251, 191, 36),
    "peace": (244, 114, 182),
    "take_picture": (45, 212, 191),
    "hand_heart": (251, 113, 133),
    "no_gesture": (148, 163, 184),
}


def load_font(size):
    for path in ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


FONT = load_font(30)
SMALL = load_font(22)


def draw_skeleton(frame, pts, color):
    bgr = color[::-1]
    for a, b in EDGES:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), bgr, 4, cv2.LINE_AA)
    for i, p in enumerate(pts):
        r = 8 if i in TIPS else 5
        cv2.circle(frame, tuple(p), r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(p), r, bgr, 2, cv2.LINE_AA)


def blend(frame, patch, x, y):
    rgba = np.asarray(patch)
    ph, pw = rgba.shape[:2]
    roi = frame[y:y + ph, x:x + pw]
    a = rgba[..., 3:4] / 255.0
    roi[:] = (roi * (1 - a) + rgba[..., 2::-1] * a).astype(np.uint8)


def label_patch(gesture, conf, color):
    label = "NO GESTURE" if gesture == "no_gesture" else gesture.replace("_", " ").upper()
    pct = f"{conf * 100:.0f}%"
    pad, gap, bh = 18, 16, 68
    bw = int(FONT.getlength(label) + gap + FONT.getlength(pct) + 2 * pad)
    patch = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    d.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=18, fill=(20, 20, 28, 190))
    d.text((pad, 10), label, font=FONT, fill=(255, 255, 255, 255))
    d.text((bw - pad, 10), pct, font=FONT, fill=color + (255,), anchor="ra")
    bar_w = bw - 2 * pad
    d.rounded_rectangle([pad, bh - 16, pad + bar_w, bh - 10], radius=3, fill=(255, 255, 255, 50))
    d.rounded_rectangle([pad, bh - 16, pad + max(int(bar_w * conf), 6), bh - 10], radius=3, fill=color + (255,))
    return patch


def fps_patch(fps):
    patch = Image.new("RGBA", (134, 40), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    d.rounded_rectangle([0, 0, 133, 39], radius=14, fill=(20, 20, 28, 170))
    d.text((67, 20), f"{fps:.0f} FPS", font=SMALL, fill=(255, 255, 255, 230), anchor="mm")
    return patch


def draw(frame, hands, fps):
    h, w = frame.shape[:2]
    for hand in hands:
        pts = (hand["landmarks"] * [w, h]).astype(int)
        color = COLORS.get(hand["gesture"], (200, 200, 200))
        for one in pts.reshape(-1, 21, 2):
            draw_skeleton(frame, one, color)
        patch = label_patch(hand["gesture"], hand["confidence"], color)
        x = int(np.clip(pts[:, 0].mean() - patch.width / 2, 0, w - patch.width))
        y = int(np.clip(pts[:, 1].min() - patch.height - 20, 0, h - patch.height))
        blend(frame, patch, x, y)
    blend(frame, fps_patch(fps), 16, 16)
    return frame


def main():
    from src.recognize import Recognizer

    rec = Recognizer()
    cap = cv2.VideoCapture(int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("CAMERA", 0)))
    fps, t_prev = 0.0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        hands = rec(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        t = time.time()
        fps = 0.9 * fps + 0.1 / max(t - t_prev, 1e-6)
        t_prev = t
        cv2.imshow("Air Control - press q to quit", draw(frame, hands, fps))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
