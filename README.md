# Air Control: hand-gesture control of a computer with a webcam

Group project for **Computer Vision and Cognitive Systems** (Prof. Lamberto Ballan, University of Padova, 2026/27).
Authors: Arthur Louette, Vojtech Karger.

## Goal

Control a laptop (mouse cursor, clicks, scroll, volume, media, slides, screenshots) with hand gestures in front of the built-in webcam, in real time and fully on-device. The demo at the oral exam: presenting our own slides by hand.

## Pipeline

```
webcam frame
   └─> MediaPipe Hands (pre-trained, frozen)   -> 21 hand landmarks (x, y) per hand
         └─> normalisation                      -> translation (wrist) + scale (hand size), no rotation
               └─> our MLP (trained from scratch on HaGRIDv2 landmarks) -> static gesture + confidence
               └─> hand position + rules on landmarks                     -> cursor, pinch (scroll)
                     └─> app logic (activation, confidence threshold, gesture held over several frames)
                           └─> macOS action (keyboard shortcut, volume, screenshot...)
```

- **Dataset:** [HaGRIDv2](https://github.com/hukenovs/hagrid) (~1M images, 33 gestures + `no_gesture`, split by person). We only use its annotations, which already contain MediaPipe landmarks (4 GB instead of > 1 TB of images).
- **Comparison** (same HaGRIDv2 test split): threshold rules, MediaPipe Gesture Recognizer (off-the-shelf), our MLP, and YOLO fine-tuned on HaGRID images (offline only).
- **Evaluation:** model (macro F1), system (latency, FPS, false triggers), users (success rate, SUS).

## Gestures

Two modes. **Command mode** (default): `palm` held still = enter mouse mode, `like` / `dislike` = volume up / down, `mute` = mute, `fist` = play / pause, `peace` = start / exit slideshow, `take_picture` (2 hands) = screenshot, `hand_heart` (2 hands) = easter egg.
**Mouse mode**: the cursor follows the hand, `fist` = click, `fist` held = drag and drop, pinch = scroll.

The MLP recognises `palm`, `like`, `dislike`, `mute`, `fist`, `peace` and `no_gesture` (two-hand gestures in a second step); the pinch is detected with a rule.

Details and design choices: [`docs/GESTURES.md`](docs/GESTURES.md) and [`docs/NOTES.md`](docs/NOTES.md).

## Repository structure

```
.
├── README.md
├── data/                        # not versioned (.gitignore)
│   ├── hagrid_ann/annotations/  # HaGRIDv2 annotations: {train,val,test}/<gesture>.json (34 files each)
│   └── processed/               # (planned) normalised landmark datasets (.npz) from notebook 03
├── docs/
│   ├── GESTURES.md              # the 10 gestures and their actions
│   ├── NOTES.md                 # design choices and data analyses (source for the report)
│   ├── ARTHUR.md                # personal plan
│   ├── LINKS.md                 # useful links
│   └── *.pdf                    # course project ideas, example report
├── notebooks/
│   ├── 01_download_data.ipynb   # download and unzip HaGRIDv2 annotations
│   ├── 02_explore_hagrid.ipynb  # data exploration, normalisation, linear baseline
│   ├── 03_build_dataset.ipynb   # (planned) JSON -> clean normalised arrays X (N x 42), y, saved as .npz
│   ├── 04_train_mlp.ipynb       # (planned) MLP training (PyTorch) + comparison with the linear baseline
│   ├── 05_recognize.ipynb       # (planned) recognize() on a picture, a video and the webcam; latency
│   └── 06_evaluation.ipynb      # (planned) comparison with MediaPipe Gesture Recognizer / YOLO on the test split
├── src/                         # (planned) code shared by notebooks and app
│   ├── landmarks.py             # landmark normalisation (same in training and live)
│   ├── recognize.py             # recognize(image) -> gesture, confidence, hand position (MediaPipe + MLP)
│   └── app.py                   # live application (modes, mouse, actions)
├── report/report_template/      # CVPR LaTeX template for the final report
└── presentation/                # slides for the oral exam
```

## Getting started

```bash
pip install numpy matplotlib scikit-learn jupyter mediapipe opencv-python
jupyter notebook notebooks/01_download_data.ipynb
```

Run the notebooks in order: `01` downloads the annotations into `data/`, `02` explores them, `03` builds the training dataset.
