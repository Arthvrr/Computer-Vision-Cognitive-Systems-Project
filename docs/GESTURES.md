# Gestures

Updated 2026-12-30 (team meeting): the flat-hand swipes are replaced by a **mouse mode**.

The app has two modes.

## Command mode (default)

| # | Gesture | HaGRID class | Hands | Type | Action |
|---|---|---|---|---|---|
| 1 | Open palm, fingers spread, held still | `palm` | 1 | static | Enter mouse mode |
| 2 | Thumbs up | `like` | 1 | static | Volume up (held = keeps increasing) |
| 3 | Thumbs down | `dislike` | 1 | static | Volume down (held = keeps decreasing) |
| 4 | Finger on lips ("shh") | `mute` | 1 | static | Mute / unmute |
| 5 | Closed fist | `fist` | 1 | static | Play / pause (music, video) |
| 6 | Peace / V sign | `peace` | 1 | static | Start / exit slideshow (full screen) |
| 7 | Frame with both hands | `take_picture` | 2 | static | Screenshot |
| 8 | Heart with both hands | `hand_heart` | 2 | static | Easter egg (confetti / emoji on screen) |

## Mouse mode

| # | Gesture | Detected by | Action |
|---|---|---|---|
| 9 | Hand moves | hand position (landmarks) | Cursor follows the hand |
| 10 | Fist (short) | MLP (`fist`) | Click |
| 11 | Fist held | MLP (`fist`) + duration | Drag and drop (release = open the hand) |
| 12 | Pinch (thumb tip touches index tip) | rule on landmarks 4 and 8 | Scroll |

## Notes

- **MLP classes:** `palm`, `like`, `dislike`, `mute`, `fist`, `peace`, `no_gesture` (+ `take_picture`, `hand_heart` in a separate two-hand model, after the one-hand gestures work).
- **Pinch** has no HaGRID class: detected with a rule (thumb tip–index tip distance / hand size, two thresholds to avoid flickering). The HaGRID `ok` class can be used to evaluate the rule.
- **Same gesture, two meanings:** `fist` = play/pause in command mode, click in mouse mode. The current mode decides.
- **Cursor anchor:** take the cursor position from a point that moves little when the hand closes (wrist or palm centre, landmarks 0 / 9), not from the fingertips, otherwise the cursor jumps at every click.
- Static gestures shared with MediaPipe Gesture Recognizer (for the comparison): `palm` (Open_Palm), `fist` (Closed_Fist), `like` (Thumb_Up), `dislike` (Thumb_Down), `peace` (Victory).

## Open questions

- How do we **leave** mouse mode? (palm held still again, hand out of frame for 2 s, a timeout?)
- **Slides:** without swipes, how do we go to the next / previous slide during the oral demo? (click in mouse mode, or keep a dedicated gesture?)
- Scroll direction with the pinch: vertical movement of the pinched hand?
