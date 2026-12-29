# Gestures

| # | Gesture | HaGRID class | Hands | Type | Action |
|---|---|---|---|---|---|
| 1 | Open palm, held still | `palm` | 1 | static | Activate control mode (the next gesture is executed) |
| 2 | Swipe right (flat hand) | - (hand motion) | 1 | dynamic | Next slide |
| 3 | Swipe left (flat hand) | - (hand motion) | 1 | dynamic | Previous slide |
| 4 | Thumbs up | `like` | 1 | static | Volume up (held = keeps increasing) |
| 5 | Thumbs down | `dislike` | 1 | static | Volume down (held = keeps decreasing) |
| 6 | Finger on lips ("shh") | `mute` | 1 | static | Mute / unmute |
| 7 | Closed fist | `fist` | 1 | static | Play / pause (music, video) |
| 8 | Peace / V sign | `peace` | 1 | static | Start / exit slideshow (full screen) |
| 9 | Frame with both hands | `take_picture` | 2 | static | Screenshot |
| 10 | Heart with both hands | `hand_heart` | 2 | static | Easter egg (confetti / emoji on screen) |

Notes:
- Swipes (2-3) are detected with rules on the wrist trajectory over the last ~0.5 s, only when control mode is active.
- Two-hand gestures (9-10) use HaGRID's `united_label` and the landmarks of both hands; they are implemented after the one-hand gestures work.
- Static gestures shared with MediaPipe Gesture Recognizer (for the comparison): `palm` (Open_Palm), `fist` (Closed_Fist), `like` (Thumb_Up), `dislike` (Thumb_Down), `peace` (Victory).
