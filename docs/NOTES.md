# Implementation notes

Design choices made along the notebooks, with the reason for each one.

---

## 1. HaGRIDv2: we download only the annotations, not the images

**Choice.** We download only the HaGRIDv2 annotation archive (`annotations_with_landmarks/annotations.zip`), not the images.

**What it contains.** The annotations cover the whole dataset (about 1 million images, 33 gestures + `no_gesture`, official train / val / test split by person). They are stored in `data/hagrid_ann/annotations/{train,val,test}/`, with one JSON file per gesture. For each hand of each image they give:

- `labels`: the gesture of the hand;
- `bboxes`: the hand bounding box `[x, y, width, height]`, normalised to the image size;
- `hand_landmarks`: the **21 MediaPipe hand landmarks** `[x, y]`, normalised to the image size;
- `user_id`: an anonymous person ID (used for the person-wise split).

**Why.**

- **Size:** the annotations take about **4 GB**, while the full image set is more than **1 TB** (about 40-60 GB per gesture). The images would not fit on our laptops or on Colab.
- **It is enough for our model:** our classifier (MLP) takes the 21 hand landmarks as input, not the image. The landmarks are already provided for every hand, so we can train and evaluate the MLP without a single image.
- **Consistent with the live app:** the HaGRID landmarks were computed with MediaPipe Hands, the same tracker we run on the webcam. The MLP is therefore trained on exactly the same kind of input it receives at runtime.

**Limit.** Image-based models (MediaPipe Gesture Recognizer baseline, YOLO) cannot be evaluated from landmarks. For those comparisons we will use a small separate subset of HaGRID images.

---

## 2. The 10 gestures we implement

Full table in `GESTURES.md`.

| # | Gesture | HaGRID class | Type | Action |
|---|---|---|---|---|
| 1 | Open palm, held still | `palm` | static, 1 hand | Activate control mode |
| 2 | Swipe right | - | dynamic, 1 hand | Next slide |
| 3 | Swipe left | - | dynamic, 1 hand | Previous slide |
| 4 | Thumbs up | `like` | static, 1 hand | Volume up (held = keeps increasing) |
| 5 | Thumbs down | `dislike` | static, 1 hand | Volume down (held = keeps decreasing) |
| 6 | Finger on lips | `mute` | static, 1 hand | Mute / unmute |
| 7 | Closed fist | `fist` | static, 1 hand | Play / pause |
| 8 | Peace / V sign | `peace` | static, 1 hand | Start / exit slideshow |
| 9 | Frame with both hands | `take_picture` | static, 2 hands | Screenshot |
| 10 | Heart with both hands | `hand_heart` | static, 2 hands | Easter egg |

**Why these gestures.**

- **Natural and easy to remember:** each gesture mimics its action (thumbs up = more, "shh" = mute, frame = photo, swipe = turn the page).
- **Visually distinct from each other**, to limit confusions between classes.
- **Available in HaGRIDv2** (except swipes), so every static gesture can be trained on public data with no data collection on our side.
- **Comparable with MediaPipe Gesture Recognizer:** 5 static gestures are shared with its built-in classes: `palm` (Open_Palm), `fist` (Closed_Fist), `like` (Thumb_Up), `dislike` (Thumb_Down), `peace` (Victory). This gives a fair baseline comparison on the same test data.
- **Simple rule: horizontal motion = slides, static pose = everything else.** We first considered vertical swipes for the volume, but rejected them: raising the hand into the camera view looks like a "swipe up" (false triggers), and a held static pose allows continuous volume change. Keeping `like` / `dislike` static also keeps them in the MediaPipe comparison.
- **Swipes are detected with rules** on the wrist trajectory (no training needed); a learned temporal model is left as an optional extension.
- **`palm` activates control mode**, so no action fires while the user simply talks and moves their hands.
- We dropped `ok` for the screenshot in favour of `take_picture` (more intuitive), and `one` (Pointing_Up) because it is too close to a natural pointing hand.

The MLP is therefore trained on **8 HaGRID classes + `no_gesture`** (9 classes); swipes are handled separately.

---

## 3. HaGRIDv2 statistics for our classes (notebook `02_explore_hagrid`)

### One-hand gestures

| Class | Train images | Train people | Val / Test images | Hands without landmarks (train) |
|---|---|---|---|---|
| `palm` | 23,710 | 7,794 | 3,000 / 5,000 | 2.5 % |
| `like` | 23,244 | 7,482 | 3,000 / 5,000 | 4.2 % |
| `dislike` | 23,624 | 7,561 | 3,000 / 5,000 | 3.9 % |
| `mute` | 24,349 | 8,560 | 3,000 / 5,000 | 3.8 % |
| `fist` | 23,543 | 8,055 | 3,000 / 5,000 | 4.9 % |
| `peace` | 23,801 | 8,088 | 3,000 / 5,000 | 3.7 % |

- **Balanced classes** (about 23-24k training images each): no rebalancing needed.
- **High diversity:** 7,500-8,500 different people per class in train (about 3 images per person), so the model should generalise to new users.
- **MediaPipe almost always succeeds on a single hand:** only 2.5-4.9 % of hands have no landmarks; these hands are discarded.

### `no_gesture` (negative class)

- The file `no_gesture.json` alone has only 1,464 training images.
- But in every gesture file, the **second hand** of the person is often labelled `no_gesture` (about 5,000 per gesture file). In total we get about **33,000 `no_gesture` hands in train**.
- These are real resting hands, the best possible negatives to teach the model to do nothing (key against false triggers).

### Two-hand gestures

An image is usable only if **both hands** have their 21 landmarks.

| Class | Train usable | Val usable | Test usable | Train people | Hands without landmarks (train) |
|---|---|---|---|---|---|
| `take_picture` | 11,239 / 20,767 (54.1 %) | 1,886 / 3,000 (62.9 %) | 2,778 / 5,000 (55.6 %) | 2,750 | 28.7 % |
| `hand_heart` | 18,358 / 21,576 (85.1 %) | 2,605 / 3,000 (86.8 %) | 4,222 / 5,000 (84.4 %) | 3,554 | 9.5 % |

- **MediaPipe fails much more often on two-hand gestures**, because the hands touch and hide each other (occlusion). For `take_picture`, almost half of the images are lost.
- Two-hand gestures also come from **fewer people** (2,750-3,554 vs ~8,000).
- This is a measured limit of the hand tracker, and the reason why two-hand gestures are implemented **after** the one-hand gestures, as a bonus. Even so, more than 11,000 usable training images remain for each, which is enough to train them.
