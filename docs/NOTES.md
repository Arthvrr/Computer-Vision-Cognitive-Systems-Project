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

---

## 4. Landmark normalisation (notebook `02_explore_hagrid`)

**Choice.** Each hand is normalised before entering the MLP:

1. **Translation:** subtract the wrist (landmark 0), so every hand starts at (0, 0).
2. **Scale:** divide by the palm size = distance wrist (0) -> base of the middle finger (9).
3. **No rotation normalisation.**

**Why (observed on 50 overlaid hands per gesture).**

- **Raw landmarks are scattered:** hands appear anywhere in the image and with very different sizes (e.g. one `like` hand covers 8 % of the image width, one `palm` hand 36 %, because of the distance to the camera). Without normalisation the MLP would have to learn that the same gesture can appear at any position and scale.
- **After normalisation, each gesture has a clear, compact shape** (fan of 5 fingers for `palm`, compact bundle for `fist`, 2 raised fingers for `peace`).
- **Rotation must be kept:** normalised `like` and `dislike` have almost the same shape (a fist lying sideways); the only difference is the thumb pointing **up** or **down**. Normalising rotation would make the two classes identical.

**Left and right hands.** Normalised `like` / `dislike` show two mirrored clusters: left and right hands. Since all our gestures keep their meaning when mirrored (a left-hand thumbs up is still `like`), we can use **horizontal flip augmentation** (x -> -x) to double the training data and make the model equally good for left- and right-handed users.

**Outliers.** A few hands have landmarks very far from the wrist (up to ~3.7 palm sizes), probably MediaPipe errors. They are rare and can be filtered with a distance threshold.

**Two-hand gestures** (`take_picture`, `hand_heart`) need a different normalisation: centre on the midpoint of the two wrists and scale by the mean palm size of both hands, to keep the position of one hand relative to the other (which is what forms the frame or the heart).

## 5. Two-hand gestures and class separability (notebook `02_explore_hagrid`)

**Two-hand gestures.** After normalisation (centre = midpoint of the two wrists, scale = mean palm size), both gestures have a clear and very different shape: `take_picture` is a rectangular "frame" (one hand on top, one at the bottom), `hand_heart` shows the two lobes with the wrists at x ≈ ±1.6. In raw coordinates they sit closer to the image centre than one-hand gestures.
- **Design choice:** the 42-point input needs a fixed hand order (HaGRID does not guarantee one). We sort the two hands by wrist x (left-most hand in the image first), both in training and live.

**Separability of one-hand gestures** (500 normalised hands per class, 42 features, PCA and t-SNE):
- t-SNE: every gesture forms compact, well-separated clusters, so a small MLP should reach a high F1.
- Every gesture is split into **two clusters** (left and right hands). In PCA the first component is the left/right mirror axis (symmetric "U" shape). This confirms the **horizontal flip augmentation**.
- PCA's second component follows finger/thumb orientation: dislike > like > fist / mute > peace > palm.
- `no_gesture` is the hard class: it is spread everywhere in PCA and forms several small clusters in t-SNE right next to `palm` and `like` (relaxed open hands, half-raised thumbs). Expected main source of errors and false triggers.
- A few `mute` points fall inside `fist` clusters (both are closed hands).

## 6. Linear baseline: logistic regression on normalised landmarks (notebook `02_explore_hagrid`)

Setup: 7 classes (6 one-hand gestures + `no_gesture`), 3,000 hands per class from `train`, 1,000 per class from `test` (different people). Input = 42 normalised (x, y) values. `no_gesture.json` alone has only 1,858 usable train hands and 607 test hands, so `no_gesture` is topped up with the "second hands" labelled `no_gesture` in the other gesture files (realistic resting hands).

| class | precision | recall | F1 |
|---|---|---|---|
| palm | 0.988 | 0.999 | 0.994 |
| like | 0.977 | 0.997 | 0.987 |
| dislike | 0.989 | 0.994 | 0.992 |
| mute | 0.984 | 0.973 | 0.978 |
| fist | 0.980 | 0.997 | 0.989 |
| peace | 0.996 | 0.991 | 0.993 |
| no_gesture | 0.991 | 0.954 | 0.972 |
| **macro avg** | **0.986** | **0.986** | **0.986** |

- A simple **linear** model already beats our M1 target (macro F1 ≥ 0.90): the normalised landmarks make the static gestures almost linearly separable. This is the baseline the MLP must beat.
- Main error: **4.6 % of `no_gesture` hands are predicted as a gesture** (2 % like, 1 % dislike, 1 % mute). In the app this means false triggers, so the real challenge is rejecting non-gestures, not separating gestures.
- Second error: mute → fist (2 %), two closed hands.
- Caveats: first N hands of each file (not a random sample); clean HaGRID photos, while the live webcam will add motion blur, transition poses and different framing.

## 7. Confidence threshold, hand size/position, orientation (notebook `02_explore_hagrid`)

**Confidence threshold (logistic regression).** Threshold tuned on `val`, reported once on `test` (tuning on test would give optimistic numbers). Smallest threshold with ≤ 1 % of `no_gesture` hands triggering a gesture on val = **0.98**; on test this gives **1.00 % false triggers but only 81.8 % of real gestures correctly triggered**. Lower thresholds keep ~97-99 % of gestures but 2-6 % false triggers.
- A per-frame threshold alone is not enough (and 1 % per frame is still frequent at 20 FPS). The app needs **temporal filtering** (gesture held for k consecutive frames) plus the palm activation step; the MLP should also be better calibrated than the linear model.

**Hand size and position.** Median hand size (sqrt of bbox area, fraction of image): palm 0.17, peace 0.14, mute 0.14, dislike 0.13, like 0.13, fist 0.11 (open hands have bigger boxes). Almost no hands below 0.04. Hands are mostly central (x 0.2-0.8, y 0.3-0.7, peak at the centre). → Distance tests in the evaluation should include a "far" setting near the lower tail of this distribution.

**Orientation** (angles after normalisation, 90° = up):
- Palm direction (wrist → middle finger base): palm, peace, mute ≈ 90° (fingers up); fist broader (50-130°); like and dislike are **sideways** (≈ ±10° or ≈ ±170°, two peaks = left/right hands).
- Thumb direction (thumb base → tip): like ≈ +50 to +110° (up), dislike ≈ −150 to −50° (down). **The thumb is what separates like from dislike**; rotation normalisation would erase it (confirms section 4).
- `no_gesture` hands mostly point **down** (≈ −90°): they are mostly arms hanging along the body. Live "resting" hands (on the desk, near the face, typing) look different, so **the false-trigger rate measured on HaGRID is probably optimistic**; it must be measured live too.

## 8. People in the dataset (notebook `02_explore_hagrid`, train split, our 7 classes)

- **19,187 people** for ~148k images, so ~7.7 images per person on average. Very long tail: most people have fewer than 10 images, a few have several hundred (max ≈ 450). Taking "the first N hands" of a file may over-represent some people → sample randomly when building the dataset.
- **Person-wise split confirmed:** 0 people shared between train and test, 0 between train and val. Test results measure generalisation to **new users**.
- Metadata is **estimated automatically by models** (not declared), so it is approximate.
- Gender: 53.5 % female, 46.5 % male → balanced.
- Race: White 84.6 %, Asian 4.3 %, Black 4.0 %, Indian 3.9 %, unknown 3.3 % → **strongly imbalanced**. Skin tone can mainly affect MediaPipe's hand detection (step 1) rather than our classifier, which only sees coordinates. Possible fairness check: detection failure rate and F1 per group on test.
- Age: mostly 15-55, peak around 27; very few children and people over 65.

## 9. Error analysis and MediaPipe failures per group (notebook `02_explore_hagrid`)

**Misclassified test hands (logistic regression).**
- `no_gesture` → `like` / `dislike`: mostly **relaxed hands seen sideways** with half-curled fingers, sometimes with the thumb slightly raised or lowered. They really resemble like/dislike, so these are **genuinely ambiguous poses**, not obvious label errors. Hard to fix with a better classifier alone → temporal filtering + activation step in the app.
- `mute` → `fist`: the raised index finger is folded or crosses the palm. Mute is made **against the lips**, so the face probably confuses or hides the finger for MediaPipe, and the landmarks look like a fist. Our model only sees the hand, not the mouth.
- Some misclassified hands extend to 4-7 palm sizes: when the hand points toward the camera, the wrist → middle-finger-base vector is foreshortened, the "palm size" becomes tiny and the normalised hand explodes. → In `03_build_dataset`, consider a more robust scale (e.g. max distance of the 21 points from the wrist) and/or filter these outliers.

**MediaPipe failure rate (hands with no landmarks), test split, 9 classes, by estimated race:**

| group | hands | failed |
|---|---|---|
| White | 50,463 | 8.3 % |
| Asian | 2,235 | 8.4 % |
| Black | 2,122 | 11.5 % |
| Indian | 935 | 14.4 % |
| unknown | 1,150 | 16.1 % |

- MediaPipe fails more often on hands of people estimated Black (+3 pts) and Indian (+6 pts). With these sample sizes the gaps are larger than the noise (95 % margin ≈ ±1.4 pts for Black, ±2.3 pts for Indian).
- "unknown" (the race model also failed) has the highest rate: probably harder images (dark, blurry, far), which suggests **image quality** plays a big role.
- Caveats: race is estimated by a model; gesture mix and lighting may differ between groups. Effect on our app: no landmarks = no detected gesture (missed command, not a wrong command). To mention as a **fairness limitation** inherited from the frozen MediaPipe tracker.

## 10. Update 2026-12-30: mouse mode replaces the swipes

Decided in a team meeting: the flat-hand swipes are dropped and replaced by a **mouse mode** (entered with `palm` held still): the cursor follows the hand, `fist` = click, `fist` held = drag and drop, pinch = scroll. Command-mode gestures are unchanged. See `docs/GESTURES.md`.
- The **MLP classes do not change** (palm, like, dislike, mute, fist, peace, no_gesture), so the data pipeline and the analyses above stay valid.
- Pinch is rule-based (no HaGRID class); HaGRID `ok` can be used to evaluate it.
- `fist` has two meanings depending on the mode (play/pause vs click).
- Cursor should be anchored on the wrist / palm centre, which moves little when the hand closes into a fist (otherwise clicking moves the cursor).
- Possible evaluation for the mouse mode: time and error rate to click targets on screen (Fitts-style pointing test).

## 11. Building the training dataset (notebook `03_build_dataset`)

**Loading.** All hands of our 7 classes with 21 landmarks, from the 7 class files of each split (the `no_gesture` "second hands" of the gesture files included), with their `user_id`.

| split | hands | people | per gesture | no_gesture |
|---|---|---|---|---|
| train | 168,674 | 19,033 | 22,824 - 23,895 | 28,774 |
| val | 21,782 | 1,173 | 2,923 - 2,995 | 4,053 |
| test | 35,829 | 1,269 | 4,877 - 4,991 | 6,214 |

Mild imbalance (~1.25x more `no_gesture`): no resampling needed.

**Outlier filter.** Ratio = (max distance of the 21 points from the wrist) / (palm size). It is ≥ 1 by construction; open hands (palm, peace, mute) ≈ 2, closed hands (fist, like, dislike) ≈ 1.4. Gestures almost never exceed 4 (like 60, dislike 49 out of ~23k: sideways hands, palm seen edge-on); `no_gesture` has a long tail (522 hands > 4 in train, up to 8+: hands pointing at the camera, MediaPipe errors).
- **Choice:** keep the palm size as scale (works well, separates open / closed hands) and **drop hands with ratio > 4** in all splits: train 638 (0.4 %), val 138, test 164 removed, mostly `no_gesture`.
- The same rule is used in the app (`is_valid` in `src/landmarks.py`): such a hand is ignored ("no gesture"), so training and live behave the same.

**Shared code.** `src/landmarks.py` (`center`, `palm_size`, `is_valid`, `normalize`) is imported by the notebooks and by the app, so training and live normalisation are identical. Any future fix (e.g. image aspect ratio) goes there only.

**Balancing and augmentation.** No resampling (imbalance is mild). The horizontal-flip augmentation (x → −x, left/right hands) is applied **on the fly during training** (notebook `04`), on the train split only: the saved file stays small and val/test are never modified.

**Output: `data/processed/one_hand.npz`** (36.7 MB, compressed, not versioned).

| key | shape | content |
|---|---|---|
| `classes` | (7,) | class names, fixed order used by training and the app |
| `X_train` / `X_val` / `X_test` | (168,036 / 21,644 / 35,665, 21, 2) float32 | normalised landmarks (wrist at origin, palm size = 1) |
| `y_train` / `y_val` / `y_test` | (N,) str | class label |
| `users_train` / `users_val` / `users_test` | (N,) str | HaGRID `user_id` |

**Checks on the reloaded file:** 0 people shared between train and test or train and val; no NaN; wrist exactly at (0, 0); palm size exactly 1 for every hand.

## 12. MLP training (notebook `04_train_mlp`)

**Data loading.** `one_hand.npz` → PyTorch tensors. Each hand is flattened to 42 values in the order `x0, y0, x1, y1, ...` (x at even indices, used by the flip augmentation). Class names are mapped to indices with the order stored in the file: 0 palm, 1 like, 2 dislike, 3 mute, 4 fist, 5 peace, 6 no_gesture. Train 168,036 × 42, val 21,644 × 42, test 35,665 × 42. Train counts per class: 23,659 / 22,786 / 23,190 / 23,891 / 22,821 / 23,437 / 28,252.

**Architecture.** MLP `42 → 128 → 64 → 7`, ReLU, dropout 0.2 after each hidden layer, 14,215 parameters. Defined once in `src/model.py` so that the notebook and the live app build exactly the same network. Small on purpose: the input is only 42 numbers, the classes are almost linearly separable (logistic regression: macro F1 0.986), and it must run in well under a millisecond on a laptop CPU.

**Training setup.** Adam (lr 1e-3), cross-entropy loss, batches of 256 shuffled hands, random horizontal flip (x → −x, probability 0.5) applied on the fly to each training batch. Model selection on **val macro F1** with early stopping (patience 5 epochs, max 50); the best weights are restored at the end. Seed 0.

**Training run.** Val macro F1 = 0.9891 after the first epoch, 0.9945 after 7 epochs, then a plateau around 0.995. Stopped at epoch 27; **best val macro F1 = 0.9955** (epoch 22). Train loss decreases slowly (0.20 → 0.031) with no drop of the val score, so no sign of overfitting. ~1 min on a MacBook Air CPU.
- On val, 0.45 % of errors (1 − F1) vs ~1.4 % for the logistic regression of section 6 (not the same sample size: see the fair comparison on test below).

**Test results (MLP, evaluated once on the test split, 35,665 hands, 1,269 unseen people).**

| class | precision | recall | F1 |
|---|---|---|---|
| palm | 0.9992 | 0.9984 | 0.9988 |
| like | 0.9951 | 0.9959 | 0.9955 |
| dislike | 0.9974 | 0.9945 | 0.9959 |
| mute | 0.9937 | 0.9945 | 0.9941 |
| fist | 0.9977 | 0.9975 | 0.9976 |
| peace | 0.9986 | 0.9972 | 0.9979 |
| no_gesture | 0.9880 | 0.9909 | 0.9895 |
| **macro avg** | **0.9957** | **0.9956** | **0.9956** |

- Accuracy 0.9954. Test F1 matches val F1 (0.9955): the model selection on val did not overfit.
- `no_gesture` is still the weakest class, but its recall went from 0.954 (logistic regression, section 6) to **0.991**: about 5x fewer resting hands taken for a gesture.
- Why it is this easy: MediaPipe does the hard vision work (finding the hand and its keypoints), and the normalisation removes position and size, so the classifier only has to separate 7 hand shapes from 42 numbers.
- Caveat: HaGRID test is easier than live use (resting hands mostly hanging down, clean photos, possible image aspect-ratio mismatch). The real check is the live test with `recognize()`.

**Fair comparison (same 168,036 training hands, same test split).**

| model | test macro F1 | errors (1 − F1) |
|---|---|---|
| Logistic regression (linear baseline, no flip augmentation) | 0.9861 | 1.39 % |
| **Our MLP** (42 → 128 → 64 → 7, flip augmentation) | **0.9956** | **0.44 %** |

The MLP makes about **3x fewer errors** than the linear baseline. Saved as `models/mlp.pt` (`state_dict` + class list, ~60 KB, versioned so the app can use it without retraining).

## 13. Live recognition (`src/recognize.py`, `src/demo_webcam.py`)

- `Recognizer(image)` → list of hands, each `{"gesture", "confidence", "position", "landmarks"}`. Pipeline: MediaPipe **Hand Landmarker** (Tasks API, model file `models/hand_landmarker.task`) → 21 (x, y) in [0, 1] → `is_valid` (ratio > 4 → `no_gesture`) → `normalize` → MLP → softmax.
- `position` = landmark 9 (base of the middle finger, centre of the palm), in [0, 1] image coordinates: moves little when the hand closes into a fist (useful for the mouse mode).
- Uses exactly the same `src/landmarks.py` and `src/model.py` as training.
- First version: `RunningMode.IMAGE` (each frame processed independently), one hand. The webcam image is mirrored (selfie view) before detection; harmless since the MLP was trained with flip augmentation.

**First live test (2026-12-30, Arthur's MacBook Air webcam).** The 6 one-hand gestures and resting hands are recognised well. The two failures are the two-hand gestures, which the model has **not been trained on yet**:
- `take_picture` (frame) → one hand seen as **`dislike` with confidence 1.00** (the hand of the frame has a sideways thumb, like a thumbs-down).
- `hand_heart` → **`mute` with confidence 0.43**.
- Cause: `Recognizer` looks at one hand only, and the MLP must choose among its 7 classes (softmax): it has no way to say "I don't know". A pose it never saw can still get a very high confidence, so a confidence threshold does **not** protect against unknown gestures (closed-set problem).
- Fixes: (1) two-hand model for `take_picture` / `hand_heart`, with `num_hands=2`; (2) add the other HaGRID gestures (call, ok, one, rock, three, ...) to `no_gesture` / an "other" class so the MLP learns to reject poses that are not ours.

## 14. v2: rejecting unknown gestures (other HaGRID classes as negatives)

**Problem (live test, section 13):** the MLP is closed-set: any hand is forced into one of the 7 classes, sometimes with confidence 1.00 (the `take_picture` frame → `dislike`).

**Fix:** add hands of the other HaGRID gestures to the `no_gesture` class, so the MLP learns "a hand that is not one of our 6 gestures".
- Sources: all HaGRID gesture files except our 7 classes and 3 classes **too similar to ours**, which would teach the model to reject our own gestures from the landmarks alone:
  - `one` (index up) ≈ `mute` (index up in front of the lips: the difference is the face, which the landmarks do not see);
  - `stop` (flat hand, fingers together) ≈ `palm`;
  - `two_up` (index + middle together) ≈ `peace`.
- 24 "other" classes kept (call, four, grabbing, grip, holy, little_finger, middle_finger, ok, peace_inverted, point, rock, stop_inverted, three, three2, three3, three_gun, thumb_index, thumb_index2, timeout, xsign, take_picture, hand_heart, hand_heart2, ...). Only hands labelled with the gesture itself are used.
- Random sample per other class (seed 0): **1,000 hands in train, 150 in val, 250 in test**, so `no_gesture` grows to ~2x the size of a gesture class instead of being flooded.
- The original HaGRID class of each hand is saved (`sources_*` in the `.npz`) to measure the rejection rate per unknown gesture.
- Note: label names in the JSON files are the file names; the annotation folders can contain `.ipynb_checkpoints`, so only `*.json` files are listed.
- The previous model is kept as `models/mlp_v1.pt` for comparison.
- Data issue found: in **train**, `middle_finger.json` (777 images) and `thumb_index.json` (6,359 images) have `user_id = None`. NumPy then stores the user ids as Python objects and `np.load` refuses them. Fix: replace a missing id by `"unknown"`. It only concerns train (val/test have all ids), so the person-wise check train/test is not affected; these hands are only used as `no_gesture` negatives.
- v2 dataset built (`one_hand.npz`, 42.8 MB): train 191,699 hands (no_gesture 51,915 ≈ 2.2× a gesture class), val 25,197, test 41,582 after the ratio filter. The ratio filter removes mostly the new negatives (train 859 of 975 removed hands are no_gesture), which is expected: some other gestures (point, little_finger...) stretch one finger far from the wrist. Checks: 0 shared people train/test and train/val, no NaN, wrist at 0, palm size 1.
- v2 training: best val macro F1 0.9933 (epoch 18), stopped epoch 23. Test (new, harder test with 24 unknown gestures inside no_gesture): macro F1 **0.9938**, no_gesture recall 0.992 / precision 0.986, weakest class mute recall 0.987. Logistic regression on the same data: 0.9443 (vs 0.9861 on v1 data), so the linear model struggles much more to separate unknown gestures: a good argument for the MLP in the report.
- v1 vs v2 on the same new test: macro F1 0.9042 → 0.9938. Rejection of unknown gestures per source: v1 0–92% (e.g. call 1.2%, ok 0.8%, rock 1.6%, three 0.4%, take_picture 7.8%, hand_heart 11.2%), v2 95.2–100% for all 24. Remaining v2 confusions make sense: xsign 95.2% (→ dislike/fist), thumb_index2 96.0% (→ fist/mute), take_picture 97.5% (→ dislike), peace_inverted 97.6% (→ peace).
- Threshold trade-off (unknown gestures firing an action / our gestures recognized): v1 t=0.5 72.9% / 99.6%, t=0.98 35.9% / 98.4% (threshold does NOT protect v1); v2 t=0.5 0.9% / 99.3%, t=0.9 0.4% / 98.7%, t=0.98 0.2% / 97.3%. Conclusion: adding negatives is what fixes the closed-set problem, the threshold only refines. Suggested app threshold ≈ 0.9 (to re-tune on val + live). v1 kept as models/mlp_v1.pt, v2 = models/mlp.pt.

## 15. Live test of v2 and the aspect-ratio bug
- Live v2: hand on the chin → NO GESTURE 97% (good), but a real open palm → NO GESTURE 77–89% (bad). v1 only gave palm 55% live, so the problem existed before; v2 just made it visible because it now has negatives like `four` or `stop_inverted`.
- Cause: MediaPipe (and HaGRID) landmarks are divided by image width and height. HaGRID annotations carry no image size, but the open palm has a median width/height of **1.17** in normalised coordinates (val, 2,995 hands), while a real spread hand is about 0.65–0.7 in pixels: this fits mostly **portrait 9:16** photos (x stretched). Our webcam is **landscape 16:9** (x squeezed). Between the two, the hand's width/height is off by (16/9)² ≈ 3.2: live, the palm looks very thin, like fingers held together.
- Fix (src/recognize.py, no retraining): before the outlier check and the normalisation, multiply live x by (W/H) / (9/16), i.e. express the live hand as if it were in a portrait HaGRID photo. The drawn landmarks and the position sent to the app stay unchanged. Constant `HAGRID_ASPECT = 9 / 16` (an estimate; cleaner long-term = pixel coordinates everywhere, impossible without HaGRID image sizes).
- After the fix: peace and mute OK live, but the open palm (fingers fairly close together) is still NO GESTURE 71%. Measured on the screenshot: the live palm is about 0.44 wide/high in pixels, i.e. about 0.78 in "HaGRID space" after the correction, while HaGRID palms have median 1.17 (25th percentile 0.84). So our palm is narrower than most training palms (fingers less spread, and the 9:16 guess is probably not true for every HaGRID image: 10th percentile 0.57 suggests a mix of portrait and landscape photos).
- Next fix (v3): make the MLP insensitive to the image aspect with a **random horizontal stretch** augmentation in training (x multiplied by a factor between 0.6 and 1.65, then re-normalised by palm size), on top of the flip. The live 9:16 correction is kept.
- Live check: with the **fingers spread**, the palm is PALM 100%. Fingers held together is HaGRID's `stop` gesture, which we excluded on purpose, so the model is right to hesitate. Decision: `palm` = fingers spread (written in GESTURES.md), v2 (`models/mlp.pt`) stays the model. The stretch augmentation is not applied to the main model; it becomes one row of the ablation (section 16).
- `src/model.py`: `MLP` now takes `hidden=(128, 64)` (list of hidden sizes, `()` = linear model) for the ablation. Same layer indices for the default, so `mlp.pt` / `mlp_v1.pt` still load.

## 17. Two-hand model (notebook 05_two_hands)
- Order changed: the two-hand model comes before the ablation (features first, analysis after). The ablation moves to notebook 06.
- Pair count in train (images where both hands have 21 landmarks): **hand_heart 18,358, take_picture 11,239** (our two classes). Other two-hand gestures: holy 14,162, xsign 12,388, thumb_index2 10,022, hand_heart2 8,189, timeout 5,244. One-hand gesture + idle other hand ("X + no_gesture"): 3,452 to 8,362 per gesture, 31 gestures, about 160k in total. Pure no_gesture pairs: only 416. A few images with two identical one-hand labels (rock + rock: 6...) are annotation noise, ignored.
- Proposed (to confirm with Arthur): negatives = other two-hand gestures + one-hand gesture with idle other hand (including OUR gestures, e.g. palm + no_gesture, so that the two-hand model says no_gesture and the app falls back to the one-hand model) + pure no_gesture pairs, with a cap per source. hand_heart2 (another heart shape) excluded like one/stop/two_up for the one-hand model, as it is too close to hand_heart.
- Pairs loaded (cell 2 of 05): train 68,013 pairs / 10,085 people (hand_heart 18,358, take_picture 11,239, no_gesture 38,416), val 10,229 (2,605 / 1,886 / 5,738), test 16,622 (4,222 / 2,778 / 9,622). Rules: two-hand files need both hands with the file's label; one-hand files need "gesture + no_gesture"; hands sorted by wrist x (leftmost first); negatives capped at 1,000 per file (train), 3,000 for other two-hand gestures (hardest negatives); hand_heart2 excluded.
- Pair normalisation (chosen): NOT each hand on its own (the model would lose where one hand is relative to the other, which is what makes a heart). Joint normalisation instead: origin = midpoint of the two wrists, scale = mean of the two palm sizes. Outlier filter = is_valid on each hand.
- Outlier filter on pairs: train kept 66,794 / 68,013 (removed no_gesture 891, hand_heart 81, take_picture 247), val 10,006 / 10,229, test 16,268 / 16,622. About 1.8% removed, as for one hand.
- Median wrist-to-wrist distance (in palm sizes): hand_heart 3.33, take_picture 2.93, no_gesture 7.60. My guess (heart = wrists close) was wrong: in a heart the hands touch at the fingertips and thumbs, the wrists stay apart; in take_picture the two hands form a frame and the wrists are about as far. So distance tells "two-hand gesture vs random pair" (7.6), but not heart vs take_picture: the model needs the finger shapes AND the relative position, which justifies the joint normalisation and an MLP.
- Saved `data/processed/two_hands.npz` (31.1 MB): classes order 0 take_picture, 1 hand_heart, 2 no_gesture; X (N, 2, 21, 2) jointly normalised, y, users, sources per split. Check: 0 shared people train/test.
- Two-hand MLP (84 → 128 → 64 → 3, 19,331 params, same recipe as one hand; mirror = negate x of both hands AND swap the two hands, so the leftmost hand stays first). Val macro F1 0.9947 after epoch 0, best **0.9983** (epoch 16), stopped epoch 21. Train loss 0.0096 vs val still rising slowly → no sign of overfitting (val = unseen people). The task is easy on HaGRID: the pairs are clean and random pairs are far apart (wrist distance 7.6 vs about 3 palm sizes). The real test is live.
- Two-hand test (16,268 pairs, evaluated once): macro F1 **0.9954**, accuracy 0.9963. take_picture P 0.9948 / R 0.9860 (38 missed: weakest point), hand_heart P 0.9995 / R 0.9986, no_gesture P 0.9953 / R 0.9983. Errors by source: take_picture 38, dislike 9, hand_heart 6, like 3, then 1 each (call, holy, three_gun, thumb_index2). Negatives that fool the model are mostly like/dislike + idle hand: a thumb sticking out looks like the thumb of the take_picture frame. For the app: take_picture = screenshot, so a false trigger is annoying but harmless; use the confidence threshold + held N frames as for one hand.
- Saved `models/mlp_two_hands.pt` (81 KB, with `"n_in": 84` so the loader knows the input size).
- Live integration (`src/recognize.py`, `src/landmarks.py`, `src/demo_webcam.py`): MediaPipe now detects up to 2 hands. Logic: if 2 valid hands are seen, the two-hand MLP runs first (hands sorted by wrist x, same aspect correction, `normalize_pairs` now in src/landmarks.py). If it says take_picture or hand_heart, ONE result is returned (position = midpoint of the two landmark-9 points, 42 landmarks). Otherwise (no_gesture, or 0/1 hand, or an invalid hand) the one-hand MLP runs on each hand as before. Tested in a mock (no camera) for 0, 1, 2 hands and drawing; live test pending.
- Live test two hands (15 FPS): take_picture 100%, two fists → FIST + FIST, two peace → PEACE + PEACE (fallback to the one-hand model works). **Bug: two open palms raised → HAND HEART 99%.** Cause = closed-set problem again: the two-hand model never saw "the same one-hand gesture with both hands" (HaGRID only has gesture + idle hand), and two raised symmetric palms look like a heart.
- Fix (src/recognize.py, no retraining): run the one-hand model on each hand FIRST; if at least one hand is confidently (≥ 0.9, `VETO`) one of our one-hand gestures, skip the two-hand model. Cost measured on the two-hand test set: take_picture pairs kept 98.0%, hand_heart 99.7% (a vetoed pair falls back to the one-hand results). Cleaner alternative for later if needed: synthetic negatives made of two one-hand gestures side by side.
- Live after the veto: two spread palms → PALM 99% + PALM 100% (fixed). But two palms with **fingers together** (HaGRID `stop` shape, not confident palm for the one-hand model, so no veto) → HAND HEART 97%.
- Proper fix (v2 of the two-hand model): **synthetic negative pairs**. For every one-hand HaGRID gesture (including one/stop/two_up), take two random normalised hands of that gesture, mirror the second one (other hand), scale it by 0.8–1.25, place it 2–8 palm sizes to the right and ±1 palm size vertically, then normalise the pair. Label no_gesture, source `two_<gesture>`, user `synthetic_<split>`. 500 per gesture in train, 75 val, 125 test. Both hands come from the same split, so no train/test leakage. The veto stays as a second safety net.
- Synthetic pairs added: train 13,000 (26 one-hand gestures × 500), val 1,950, test 3,250 → train 79,794 pairs (no_gesture 50,525). npz 36.8 MB, 0 shared people.
- Retrained two-hand MLP: best val macro F1 0.9962 (epoch 7), stopped epoch 12. Test (now includes synthetic negatives, so harder): macro F1 **0.9949** (was 0.9954 without them), take_picture P 0.9978 / R 0.9845, hand_heart P 0.9955 / R 0.9976, no_gesture P 0.9959 / R 0.9980. Errors on synthetic pairs: two_ok 9, two_grabbing 3, two_palm 2 → about 14 / 3,250 = 0.4% of synthetic pairs still accepted as a two-hand gesture. Saved as models/mlp_two_hands.pt (the pre-synthetic model was overwritten; its numbers are above).
- Live after retraining: two spread palms → PALM 100% + PALM 100%; two palms with fingers together → NO GESTURE 77% + 82% (no false heart any more). take_picture, hand_heart, double fist, double peace OK (earlier test). **Two-hand model done.**

## 18. Temporal filter and live demo (src/smoothing.py, src/demo_webcam.py)
- `GestureFilter` (src/smoothing.py): a gesture fires only when it is the most confident non-no_gesture result with confidence ≥ `THRESHOLD` = 0.9 for `N_FRAMES` = 5 consecutive frames (≈ 0.33 s at our 15 FPS). It fires once per hold; the hand must change gesture (or drop it) to fire again. `stable` = gesture currently held for ≥ N frames (for continuous actions such as drag); `progress` = count / N (0 → 1) for the hold gauge. Both parameters are constants at the top of the file.
- `Recognizer` now also returns `probs` (softmax over all classes of the model that answered) for each result, and stores `timing` = {"mediapipe": ms, "mlp": ms} for the last frame (MLP = both MLPs + normalisation).
- Fullscreen grey bar: not our frame but the OpenCV (highgui, Cocoa backend) window on macOS, which keeps a toolbar/title area even with WINDOW_GUI_NORMAL. Fix: display with **pygame** (SDL real fullscreen) instead of cv2.imshow; OpenCV is still used for the camera, drawing and resizing. The frame is cropped to the screen aspect ratio before recognition, so landmarks and drawing match. pygame added to requirements.txt.
- Demo overlays: hand skeleton in the gesture colour; label card per hand with confidence bar and a **hold ring** filling over the N frames for the gesture being held; **metrics** card top left (FPS, MediaPipe ms, MLP ms, number of hands); event banner top centre for 1 s when a gesture fires (also printed as `ACTION: <gesture>`); **probabilities** card bottom right (top 3 classes per hand, toggle with P); help bar bottom centre.
- Keys: F fullscreen on/off, P probabilities on/off, Q or Esc quit.
- Tested headless (fake hands, fake camera, dummy SDL display): render and key loop OK; live test on the Mac pending.
- Live test on the Mac (2 Jan): fullscreen bar gone with pygame. ~19 FPS, MediaPipe ≈ 29 ms per frame, our MLPs ≈ 0.3 ms (MediaPipe is ~99% of the recognition time). All 8 gestures fired (palm, fist, like, dislike, mute, take_picture, hand_heart).
- Terminal output cleaned: native MediaPipe/LiteRT INFO lines are hidden by redirecting file descriptor 2 to /dev/null (Python errors still shown, through a copy of the original stderr); pygame banner hidden (PYGAME_HIDE_SUPPORT_PROMPT). Each fired gesture is printed as `HH:MM:SS GESTURE`.
- Handover: docs/RECOGNIZER_GUIDE.md written for Vojtech (how to run launch_test, Recognizer output format, GestureFilter update/stable/progress, mouse mode = position every frame + pinch from landmarks 4 and 8). Our part of the live pipeline is done.
