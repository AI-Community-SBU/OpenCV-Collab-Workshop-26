# OpenCV HSV Colour Detector

A beginner-friendly real-time colour detection app built with Python and OpenCV.  
Pick any colour by clicking on a 2-D colour wheel, tune the detection range with
drag sliders, and watch green bounding boxes appear around that colour in your
live webcam feed.

---

## What it looks like

```
┌─────────────────────────┬─────────────────────────┐
│   LIVE FEED             │   DETECTION MASK        │
│   green boxes =         │   white = pixels that   │
│   detected colour       │   matched the range     │
├─────────────────────────┴─────────────────────────┤
│   HSV Colour Picker     │   Sliders               │
│   (click to choose)     │   Brightness (V)        │
│   colour swatch strip   │   Hue Tolerance         │
│                         │   Sat Tolerance         │
│                         │   Val Tolerance         │
└─────────────────────────┴─────────────────────────┘
```

---

## Files

| File | Purpose |
|---|---|
| `color_detector.py` | Main application — run this |
| `worksheet.py` | Student fill-in-the-blanks exercises |
| `README.md` | This file |

---

## Requirements

- Python 3.8+
- OpenCV (`opencv-python`)
- NumPy

Install with:

```bash
pip install opencv-python numpy
```

Run the app:

```bash
python3 color_detector.py
```

---

## Controls

| Action | What it does |
|---|---|
| Click the colour picker | Sets the target Hue and Saturation |
| Drag the colour picker | Updates H + S as you move |
| Drag **Brightness (V)** slider | Controls how dark/bright the target colour is |
| Drag **Hue Tolerance** slider | Widens or narrows the hue range accepted |
| Drag **Sat Tolerance** slider | Widens or narrows the saturation range  |
| Drag **Val Tolerance** slider | Widens or narrows the brightness range |
| Press **Q** or **Esc** | Quit |

---

## Key Concepts

### Why HSV instead of BGR/RGB?

OpenCV stores colours as **BGR** (Blue, Green, Red) by default.  
Detecting a colour in BGR is tricky because the same colour looks different
under bright light vs dim light — all three values change.

**HSV** (Hue, Saturation, Value) separates the colour information from the
brightness information:

| Channel | What it means | Range in OpenCV |
|---|---|---|
| **H** (Hue) | The "pure" colour — red, green, blue, etc. | 0 – 179 |
| **S** (Saturation) | How vivid the colour is (0 = grey, 255 = full colour) | 0 – 255 |
| **V** (Value) | How bright the colour is (0 = black, 255 = full bright) | 0 – 255 |

Because the *colour identity* is entirely in the Hue channel, you can detect
a colour robustly by just thresholding Hue — the lighting just affects V.

> **Note:** OpenCV squashes the standard 0–360 degree Hue circle into 0–179
> to fit in an 8-bit integer.  Keep this in mind when looking up HSV values
> from other sources that use 0–360.

---

### The colour picker

The 2-D picker is a pre-built gradient image:

- **x-axis → Hue** (0 on the left, 179 on the right)
- **y-axis → Saturation** (255 vivid at the top, 0 grey at the bottom)

When you click a point, the program converts the pixel position into
an H and S value using simple proportional scaling.

The **Brightness slider** then sets the V value independently, because
brightness doesn't affect the identity of the colour — only how light/dark it appears.

---

### How detection works

```
Camera frame (BGR)
       │
       ▼
cv2.cvtColor → HSV frame
       │
       ▼
cv2.inRange(hsv, lower_bound, upper_bound)
       │
       ▼
Binary mask  (white = pixel in range, black = not in range)
       │
       ▼
Morphological clean-up
  OPEN  → removes tiny noise dots
  CLOSE → fills small holes in blobs
       │
       ▼
cv2.findContours → list of blob outlines
       │
       ▼
For each blob bigger than 800 px²:
  cv2.boundingRect → x, y, w, h
  cv2.rectangle   → draw green box on live feed
```

---

### Hue wrap-around (why red is tricky)

Hue is a *circular* value — 0 and 179 represent the same red.  
If your target hue is 5 with a tolerance of 10, the range is **-5 to 15**.  
Negative hues don't exist, so the code splits this into two separate masks
and combines them with `cv2.bitwise_or`:

```
mask1 = inRange(hsv,  [0,  ...], [15, ...])   # above 0
mask2 = inRange(hsv,  [175,...], [179,...])    # wraps back from -5 → 175
final = mask1 OR mask2
```

The same wrap applies to the upper end (hue > 179).

---

### Morphological operations

After thresholding, the mask is noisy — small specks appear where there
should be nothing, and small holes appear inside solid blobs.

Two morphological passes fix this:

| Operation | What it does |
|---|---|
| **OPEN**  (erode then dilate) | Removes tiny isolated white pixels |
| **CLOSE** (dilate then erode) | Fills small black holes inside white regions |

Both use a 7×7 elliptical *structuring element* — this is the "brush" shape
used to grow or shrink the white regions.

---

## Worksheet

`worksheet.py` contains 15 fill-in-the-blank exercises covering:

1. **Easy** — opening a window, reading a frame, showing video (Q1–Q5)
2. **Medium** — colour space conversion, masking, stacking images (Q6–Q9)
3. **Medium-Hard** — finding contours, drawing boxes, text overlay (Q10–Q12)
4. **Hard** — morphological ops, hue wrap-around, HSV→BGR conversion (Q13–Q15)

Hints are included at the bottom of the worksheet file.

---

## Project structure

```
OpenCV-Collab-Workshop-26/
├── color_detector.py       ← main app
├── worksheet.py            ← student exercises
├── README.md               ← this file
└── HandTracking/
    ├── 01_hand_tracking.ipynb        ← Google Colab version
    ├── 01_hand_tracking_local.ipynb  ← local webcam version
    └── requirements.txt              ← dependencies
```

---

## Hand Tracking with MediaPipe

The `HandTracking/` folder contains Jupyter notebooks for real-time hand detection, finger counting, and gesture recognition using **MediaPipe** and **OpenCV**.

### What you'll learn

- Detect hands and draw **21 landmarks** per hand
- Count raised fingers in real-time
- Recognize gestures: Thumbs Up, Peace, Rock On, Open Palm, Fist

### Files

| File | Purpose |
|---|---|
| `01_hand_tracking.ipynb` | Google Colab version (uses image-based detection) |
| `01_hand_tracking_local.ipynb` | Local version with continuous webcam video |
| `requirements.txt` | Python dependencies |

### Requirements

- Python 3.8+
- OpenCV, MediaPipe, NumPy
- Webcam with camera permissions granted (System Settings > Privacy & Security > Camera)

Install dependencies:

```bash
cd HandTracking
pip install -r requirements.txt
```

Or manually:

```bash
pip install opencv-python mediapipe numpy
```

### Running locally

1. Open `01_hand_tracking_local.ipynb` in Jupyter or VS Code
2. Run the cells in order — the first cell downloads the hand landmarker model
3. Press **Q** to quit the webcam window

### Running on Google Colab

1. Upload `01_hand_tracking.ipynb` to Google Colab
2. Run the cells in order
3. Grant camera access when prompted

### Key Concepts

**Hand landmarks**: MediaPipe detects 21 points on each hand:

```
WRIST = 0

THUMB:  CMC=1, MCP=2, IP=3, TIP=4
INDEX:  MCP=5, PIP=6, DIP=7, TIP=8
MIDDLE: MCP=9, PIP=10, DIP=11, TIP=12
RING:   MCP=13, PIP=14, DIP=15, TIP=16
PINKY:  MCP=17, PIP=18, DIP=19, TIP=20
```

**Finger counting logic**: A finger is "up" when its TIP is above (lower y-value) its PIP joint. The thumb uses x-position comparison instead.

### Supported Gestures

| Gesture | Fingers |
|---|---|
| Thumbs Up | Only thumb raised |
| Peace | Index + middle |
| Rock On | Index + pinky |
| Pointing | Only index |
| Open Palm | All 5 fingers |
| Fist | No fingers |

### Challenge

The notebooks include a challenge section where you can add your own gestures! Try implementing:
- **Call Me**: Thumb + pinky
- **Finger Gun**: Thumb + index
- **Four**: All fingers except thumb
