## MediaPipe Hands = pretrained hand detector + landmark tracker (21 points). No body tracker needed.
## Our model: MediaPipe (frozen) -> MLP trained on HaGRID landmarks (no fine-tuning of MediaPipe).
## Comparison on the same HaGRID test split:
###   - MediaPipe Gesture Recognizer (off-the-shelf baseline, no training)
###  - YOLO fine-tuned on HaGRID images (image-based alternative)

---

# How all the tools fit together

## The three building blocks

- **MediaPipe Hands** (by Google) is a pretrained model. Given one image, it finds the hand and returns **21 landmarks** (x, y, z), one per joint: wrist, knuckles, fingertips. We use it **as is, frozen**: we never retrain or fine-tune it. Its job is to be the "eyes" of the system.
- **HaGRID (v2)** is a public dataset of about 1 million hand photos, each labelled with a gesture (palm, like, peace, one, thumb_index, no_gesture, ...). Its annotations **already contain the 21 MediaPipe landmarks** for every hand, so we can train on the points without downloading the images.
- **Our MLP** is a small neural network that we design and train ourselves. Input: the 21 landmarks (normalised by hand position and size). Output: the gesture class. It is the "brain" of the system and our own contribution.

## Training (offline)

1. Download the HaGRID annotations (landmarks + gesture labels).
2. Split by **person** into train / validation / test, so the test set only contains people the model has never seen.
3. Normalise the landmarks (centre on the wrist, scale by palm size) so the model ignores where the hand is in the image and how far it is from the camera.
4. Train the MLP from scratch on (21 landmarks → gesture label). This is **not fine-tuning**: it is a new classifier trained on top of frozen features.

## Runtime (live, on the webcam)

For every webcam frame (about 30 per second):

```
webcam frame -> MediaPipe Hands (frozen) -> 21 landmarks -> our MLP -> gesture -> app logic -> action
```

The **app logic** turns gestures into safe actions: control must first be activated (open palm held 1 s), a gesture must be held a few frames before it counts, and a cooldown prevents repeated triggers. Then it sends the command to the Mac (next slide, volume, screenshot, brightness).

A webcam frame is just one still image, so the processing is exactly the same as during training.

## Comparison (for the report)

All models are evaluated on the **same HaGRID test split**, with the same metrics (accuracy, macro F1, confusion matrix, latency / FPS):

| Model | What it is | Training on our side |
|---|---|---|
| **Ours: MediaPipe + MLP** | Landmark-based classifier | MLP trained from scratch on HaGRID landmarks |
| **MediaPipe Gesture Recognizer** | Google's ready-made gesture model (7 fixed gestures) | None: off-the-shelf baseline, compared only on the gestures we share |
| **YOLO** | Object detector working directly on the **image** (box around the hand + gesture class) | Fine-tuned on HaGRID images: the only model we actually fine-tune |

The question the comparison answers: **is a light landmark-based model (points + MLP) as accurate as a heavier image-based model (YOLO), and how much faster is it in real time?**

## One-sentence summary

We use MediaPipe Hands as a frozen feature extractor (image -> 21 landmarks), train our own MLP classifier on HaGRID landmarks, run both in sequence on every webcam frame, and compare our model with MediaPipe Gesture Recognizer (off-the-shelf baseline) and a YOLO model fine-tuned on HaGRID images (image-based alternative).
