# Air Control: hand-gesture control of a computer with a webcam

Group project for **Computer Vision and Cognitive Systems** (Prof. Lamberto Ballan, University of Padova, 2026/27).
Authors: Arthur Louette, Vojtech Karger.

## Goal

Control a laptop (slides, volume, media, screenshots) with hand gestures in front of the built-in webcam, in real time and fully on-device. The demo at the oral exam: presenting our own slides by hand.

## Pipeline

```
webcam frame
   └─> MediaPipe Hands (pre-trained, frozen)   -> 21 hand landmarks (x, y) per hand
         └─> normalisation                      -> translation (wrist) + scale (hand size), no rotation
               └─> our MLP (trained from scratch on HaGRIDv2 landmarks) -> static gesture + confidence
               └─> rules on the wrist trajectory                           -> swipes left / right
                     └─> app logic (activation, confidence threshold, gesture held over several frames)
                           └─> macOS action (keyboard shortcut, volume, screenshot...)
```

- **Dataset:** [HaGRIDv2](https://github.com/hukenovs/hagrid) (~1M images, 33 gestures + `no_gesture`, split by person). We only use its annotations, which already contain MediaPipe landmarks (4 GB instead of > 1 TB of images).
- **Comparison** (same HaGRIDv2 test split): threshold rules, MediaPipe Gesture Recognizer (off-the-shelf), our MLP, and YOLO fine-tuned on HaGRID images (offline only).
- **Evaluation:** model (macro F1), system (latency, FPS, false triggers), users (success rate, SUS).

## The 10 gestures

| # | Gesture | HaGRID class | Hands | Type | Action |
|---|---|---|---|---|---|
| 1 | Open palm, held still | `palm` | 1 | static | Activate control mode |
| 2 | Swipe right (flat hand) | - (motion) | 1 | dynamic | Next slide |
| 3 | Swipe left (flat hand) | - (motion) | 1 | dynamic | Previous slide |
| 4 | Thumbs up | `like` | 1 | static | Volume up (held = keeps increasing) |
| 5 | Thumbs down | `dislike` | 1 | static | Volume down (held = keeps decreasing) |
| 6 | Finger on lips | `mute` | 1 | static | Mute / unmute |
| 7 | Closed fist | `fist` | 1 | static | Play / pause |
| 8 | Peace / V sign | `peace` | 1 | static | Start / exit slideshow |
| 9 | Frame with both hands | `take_picture` | 2 | static | Screenshot |
| 10 | Heart with both hands | `hand_heart` | 2 | static | Easter egg |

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
│   ├── 03_build_dataset.ipynb   # (planned) clean, normalise, split, save .npz
│   ├── 04_mediapipe.ipynb       # (planned) live landmark extraction, consistency check, latency
│   ├── 05_train_mlp.ipynb       # (planned) MLP training
│   ├── 06_baselines.ipynb       # (planned) rules, MediaPipe Gesture Recognizer, YOLO
│   └── 07_evaluation.ipynb      # (planned) comparison on the test split
├── src/                         # (planned) code shared by notebooks and app
│   ├── landmarks.py             # landmark extraction + normalisation (same in training and live)
│   └── app.py                   # live webcam application
├── report/report_template/      # CVPR LaTeX template for the final report
└── presentation/                # slides for the oral exam
```

## Getting started

```bash
pip install numpy matplotlib scikit-learn jupyter mediapipe opencv-python
jupyter notebook notebooks/01_download_data.ipynb
```

Run the notebooks in order: `01` downloads the annotations into `data/`, `02` explores them, `03` builds the training dataset.
