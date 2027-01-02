# Gesture recognizer: how to use it in the app

Hi Vojtech! This is everything you need to plug the gesture models into the app. The short version: you only ever call two classes, `Recognizer` and `GestureFilter`. You never have to touch the `.pt` files yourself. Hope it will be clear for u !

## 1. Try it first

From the root folder linked with the repo:

```bash
pip install -r requirements.txt
./launch_test
```

This opens the webcam demo. If the wrong camera opens, pick another one with `CAMERA=1 ./launch_test` (but normally it works well).

Keys: **F** fullscreen on/off, **P** show the probabilities, **Q** (or Esc) quit.

Hold a gesture still for a moment: the small ring next to the label fills up, then a banner appears and the terminal prints the time and the gesture (`17:02:41 PALM`). That printed line is exactly the moment your app should run the action.

The code of the demo is in `src/demo_webcam.py` if you want to see how everything is wired together.

## 2. What the two model files are

- `models/mlp.pt`: one-hand gestures (palm, like, dislike, mute, fist, peace, or no_gesture).
- `models/mlp_two_hands.pt`: two-hand gestures (take_picture, hand_heart, or no_gesture).
- `models/hand_landmarker.task`: MediaPipe, which finds the 21 points of each hand. We don't train it.

`Recognizer` loads all three and decides on its own which model to use: it always tries the one-hand model first, and only asks the two-hand model when two hands are visible and neither of them is clearly doing a one-hand gesture. So from your side it's a single call.

## 3. Calling the recognizer

```python
import cv2
from src.recognize import Recognizer
from src.smoothing import GestureFilter

rec = Recognizer()
filt = GestureFilter()

frame = cv2.flip(frame, 1)
hands = rec(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
```

Please mirror the frame first: the models expect the selfie view.

`hands` is a list with one dict per detected hand (empty list if no hand). When a two-hand gesture is recognised, the list has a single dict for both hands. Each dict has:

| key | what it is |
|---|---|
| `gesture` | `"palm"`, `"like"`, `"dislike"`, `"mute"`, `"fist"`, `"peace"`, `"take_picture"`, `"hand_heart"` or `"no_gesture"` |
| `confidence` | 0 to 1 |
| `position` | `(x, y)` of the centre of the palm, between 0 and 1 (0, 0 = top left of the image). For two hands, the middle between them |
| `landmarks` | the raw points (21 × 2, or 42 × 2 for two hands), if you want to draw them or compute things like the pinch distance |
| `probs` | the probability of every class, for debugging |

`rec.timing` gives the time of the last call in milliseconds (`mediapipe` and `mlp`), if you want to show it.

## 4. Don't fire on every frame: use the filter

The raw result changes every frame and can flicker. `GestureFilter` fixes that:

```python
event = filt.update(hands)
if event == "like":
    volume_up()
```

- `update()` returns a gesture name **only once**, when that gesture has been held with confidence ≥ 0.9 for 5 frames in a row (about a third of a second at 15 FPS). Otherwise it returns `None`. To fire again, the user has to change gesture or drop the hand first. This is what you want for volume, mute, play/pause, screenshot...
- `filt.stable` is the gesture that is being held right now (or `None`). Use it for things that last, like drag and drop with the fist held.
- `filt.progress` goes from 0 to 1 while a gesture is being held, if you want to show a loading ring like the demo.

The two settings (`N_FRAMES = 5`, `THRESHOLD = 0.9`) are at the top of `src/smoothing.py` if you want to tune them.

## 5. Good to know

- **Palm means fingers spread.** With the fingers pressed together the model says no_gesture, on purpose (HaGRID has a separate "stop" gesture for that).
- The models were trained on HaGRID photos, and in that dataset most of them are portrait. `Recognizer` corrects for the landscape webcam itself, so just pass the full frame.
- Works with any camera resolution. Speed on Arthur's MacBook Air: about 19 FPS, MediaPipe ~29 ms per frame, our models ~0.3 ms.
- All the choices and results are logged in `docs/NOTES.md` if you're curious about why things are the way they are.