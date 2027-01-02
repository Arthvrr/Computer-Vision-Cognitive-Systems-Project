import os
import sys
import time

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"

import cv2
import numpy as np
import pygame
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
GREY = (200, 200, 200)
WINDOWED = (1280, 720)


def load_font(size):
    for path in ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc", "/Library/Fonts/Arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


FONT = load_font(30)
SMALL = load_font(22)
TINY = load_font(18)


def pretty(gesture):
    return "NO GESTURE" if gesture == "no_gesture" else gesture.replace("_", " ").upper()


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
    fh, fw = frame.shape[:2]
    x, y = max(0, min(x, fw - rgba.shape[1])), max(0, min(y, fh - rgba.shape[0]))
    ph, pw = rgba.shape[:2]
    roi = frame[y:y + ph, x:x + pw]
    a = rgba[..., 3:4] / 255.0
    roi[:] = (roi * (1 - a) + rgba[..., 2::-1] * a).astype(np.uint8)


def card(w, h, radius=18, fill=(20, 20, 28, 190)):
    patch = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(patch)
    d.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=fill)
    return patch, d


def label_patch(gesture, conf, color, progress=None):
    label, pct = pretty(gesture), f"{conf * 100:.0f}%"
    pad, gap, bh, ring = 18, 16, 68, 0 if progress is None else 44
    bw = int(ring + FONT.getlength(label) + gap + FONT.getlength(pct) + 2 * pad)
    patch, d = card(bw, bh)
    if progress is not None:
        box = [pad, 12, pad + 30, 42]
        d.ellipse(box, outline=(255, 255, 255, 60), width=4)
        if progress > 0:
            d.arc(box, -90, -90 + 360 * progress, fill=color + (255,), width=4)
    d.text((pad + ring, 10), label, font=FONT, fill=(255, 255, 255, 255))
    d.text((bw - pad, 10), pct, font=FONT, fill=color + (255,), anchor="ra")
    bar_w = bw - 2 * pad
    d.rounded_rectangle([pad, bh - 16, pad + bar_w, bh - 10], radius=3, fill=(255, 255, 255, 50))
    d.rounded_rectangle([pad, bh - 16, pad + max(int(bar_w * conf), 6), bh - 10], radius=3, fill=color + (255,))
    return patch


def metrics_patch(fps, timing, n_hands):
    rows = [("FPS", f"{fps:.0f}"), ("MediaPipe", f"{timing['mediapipe']:.0f} ms"),
            ("MLP", f"{timing['mlp']:.1f} ms"), ("Hands", str(n_hands))]
    patch, d = card(240, 24 + 30 * len(rows))
    for i, (name, value) in enumerate(rows):
        y = 14 + 30 * i
        d.text((18, y), name, font=TINY, fill=(255, 255, 255, 150))
        d.text((222, y), value, font=TINY, fill=(255, 255, 255, 240), anchor="ra")
    return patch


def probs_patch(hands):
    if not hands:
        return None
    w = 400
    patch, d = card(w, 16 + len(hands) * 126)
    y = 12
    for i, hand in enumerate(hands):
        title = "Two hands" if len(hand["landmarks"]) == 42 else f"Hand {i + 1}"
        d.text((18, y), title, font=TINY, fill=(255, 255, 255, 150))
        y += 30
        for name, p in sorted(hand["probs"].items(), key=lambda kv: -kv[1])[:3]:
            color = COLORS.get(name, GREY)
            d.text((18, y), name.replace("_", " "), font=TINY, fill=(255, 255, 255, 230))
            d.rounded_rectangle([160, y + 7, 320, y + 17], radius=4, fill=(255, 255, 255, 40))
            d.rounded_rectangle([160, y + 7, 160 + max(int(160 * p), 4), y + 17], radius=4, fill=color + (255,))
            d.text((w - 18, y), f"{p:.2f}", font=TINY, fill=(255, 255, 255, 230), anchor="ra")
            y += 32
    return patch


def event_patch(gesture, color):
    label = pretty(gesture)
    bw, bh = int(FONT.getlength(label) + 60), 60
    patch, d = card(bw, bh, fill=color + (230,))
    d.text((bw // 2, bh // 2), label, font=FONT, fill=(255, 255, 255, 255), anchor="mm")
    return patch


def help_patch():
    text = "F  fullscreen     P  probabilities     Q  quit"
    patch, d = card(int(TINY.getlength(text) + 40), 40, radius=14, fill=(20, 20, 28, 150))
    d.text((patch.width // 2, 20), text, font=TINY, fill=(255, 255, 255, 200), anchor="mm")
    return patch


def draw(frame, hands, fps, timing, filt, event=None, show_probs=False):
    h, w = frame.shape[:2]
    for hand in hands:
        pts = (hand["landmarks"] * [w, h]).astype(int)
        color = COLORS.get(hand["gesture"], GREY)
        for one in pts.reshape(-1, 21, 2):
            draw_skeleton(frame, one, color)
        progress = filt.progress if hand["gesture"] == filt.current else None
        patch = label_patch(hand["gesture"], hand["confidence"], color, progress)
        blend(frame, patch, int(pts[:, 0].mean() - patch.width / 2), int(pts[:, 1].min() - patch.height - 20))
    blend(frame, metrics_patch(fps, timing, sum(len(hd["landmarks"]) // 21 for hd in hands)), 16, 16)
    if event:
        patch = event_patch(event, COLORS.get(event, GREY))
        blend(frame, patch, (w - patch.width) // 2, 16)
    if show_probs:
        patch = probs_patch(hands)
        if patch is not None:
            blend(frame, patch, w - patch.width - 16, h - patch.height - 72)
    patch = help_patch()
    blend(frame, patch, (w - patch.width) // 2, h - patch.height - 16)
    return frame


def crop_to(frame, aspect):
    h, w = frame.shape[:2]
    if w / h > aspect:
        nw = int(h * aspect)
        x = (w - nw) // 2
        return frame[:, x:x + nw]
    nh = int(w / aspect)
    y = (h - nh) // 2
    return frame[y:y + nh]


def set_screen(full):
    if full:
        return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    return pygame.display.set_mode(WINDOWED, pygame.RESIZABLE)


def quiet_native_logs():
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    sys.stderr = os.fdopen(saved, "w", buffering=1)


def main():
    quiet_native_logs()
    from src.recognize import Recognizer
    from src.smoothing import GestureFilter

    rec = Recognizer()
    filt = GestureFilter()
    cap = cv2.VideoCapture(int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("CAMERA", 0)))
    pygame.init()
    pygame.display.set_caption("Air Control")
    full, show_probs = True, False
    screen = set_screen(full)
    shown, shown_until = None, 0.0
    fps, t_prev = 0.0, time.time()
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_q, pygame.K_ESCAPE):
                    running = False
                elif e.key == pygame.K_f:
                    full = not full
                    screen = set_screen(full)
                elif e.key == pygame.K_p:
                    show_probs = not show_probs
        ok, frame = cap.read()
        if not ok:
            break
        size = screen.get_size()
        frame = crop_to(cv2.flip(frame, 1), size[0] / size[1])
        hands = rec(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        t = time.time()
        fps = 0.9 * fps + 0.1 / max(t - t_prev, 1e-6)
        t_prev = t
        event = filt.update(hands)
        if event:
            print(time.strftime("%H:%M:%S"), pretty(event), flush=True)
            shown, shown_until = event, t + 1.0
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
        frame = draw(frame, hands, fps, rec.timing, filt, shown if t < shown_until else None, show_probs)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        screen.blit(pygame.image.frombuffer(rgb.tobytes(), size, "RGB"), (0, 0))
        pygame.display.flip()
    cap.release()
    pygame.quit()


if __name__ == "__main__":
    main()
