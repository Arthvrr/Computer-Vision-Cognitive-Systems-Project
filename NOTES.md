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
