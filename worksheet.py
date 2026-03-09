"""
OpenCV HSV Colour Detector  —  Student Worksheet
=================================================
Fill in every blank marked  ___  to complete the program.
The blanks get progressively harder.

Run your completed file with:
    python3 worksheet.py

Hint sheet is at the very bottom (don't peek until you've tried!).
"""

import cv2
import numpy as np


# =============================================================================
# SECTION 1  —  EASY
# Basic OpenCV concepts: opening a window, reading a frame, showing an image.
# =============================================================================

# Q1.  We want to capture video from the default webcam.
#      VideoCapture takes a device index.  0 means the first (default) camera.
cap = cv2.VideoCapture(___)          # <-- fill in the camera index


# Q2.  Read one frame from the webcam.
#      cap.read() returns two things: a boolean (did it work?) and the frame.
ret, frame = cap.___()               # <-- fill in the method name


# Q3.  Show the frame in a window called "My Window".
cv2.___(  "My Window",  frame  )     # <-- fill in the function name


# Q4.  Wait for a key press.  The argument is how many milliseconds to wait.
#      Pass 0 to wait forever, or 1 to wait just 1 ms (used in loops).
cv2.waitKey(___)                     # <-- fill in the wait time for "forever"


# Q5.  Destroy all open windows when we are done.
cv2.___AllWindows()                  # <-- fill in the missing part


# Clean up the camera
cap.release()


# =============================================================================
# SECTION 2  —  MEDIUM
# Colour space conversion and masking.
# =============================================================================

# Q6.  Convert a BGR image to HSV.
#      cv2.cvtColor takes the image and a conversion code.
#      The code for BGR -> HSV is:  cv2.COLOR_BGR2___
hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2___)   # <-- fill in the target colour space


# Q7.  Define the lower bound of the colour range we want to detect.
#      We are looking for a green colour.
#      In OpenCV HSV:  Hue 0-179,  Sat 0-255,  Val 0-255
#      A rough green range is  H: 40-80,  S: 50-255,  V: 50-255
lower_green = np.array([___, 50, 50])    # <-- fill in the lower hue for green
upper_green = np.array([___, 255, 255])  # <-- fill in the upper hue for green


# Q8.  Create a binary mask.
#      cv2.inRange marks every pixel white if it falls between lower and upper,
#      and black otherwise.
mask = cv2.___(hsv, lower_green, upper_green)   # <-- fill in the function name


# Q9.  Stack three video panels side by side using NumPy.
#      np.hstack takes a list of arrays and joins them horizontally.
panel_a = np.zeros((200, 300, 3), dtype=np.uint8)  # pretend panels
panel_b = np.zeros((200, 300, 3), dtype=np.uint8)
combined = np.___([panel_a, panel_b])              # <-- fill in the NumPy function


# =============================================================================
# SECTION 3  —  MEDIUM-HARD
# Finding and drawing contours (blobs).
# =============================================================================

# Q10. Find all contours (outlines of white regions) in the mask.
#      cv2.findContours returns (contours, hierarchy).
#      Use RETR_EXTERNAL to get only outer contours,
#      and CHAIN_APPROX_SIMPLE to compress straight lines.
contours, hierarchy = cv2.___(          # <-- fill in the function name
    mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)


# Q11. Loop through each contour and draw a bounding box on the frame.
annotated = frame.copy()
for contour in contours:

    # Skip contours that are too small (probably noise)
    area = cv2.contourArea(contour)
    if area < ___:                       # <-- fill in a reasonable minimum area (try 500-1000)
        continue

    # Get the bounding rectangle: x, y = top-left corner, w = width, h = height
    x, y, w, h = cv2.___(contour)       # <-- fill in the function that returns a bounding rect

    # Draw a green rectangle.  -1 thickness fills it; 2 means border only.
    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 0), ___)  # <-- fill in thickness


# Q12. Write text onto an image.
#      Arguments: image, text, (x, y) position, font, scale, colour, thickness
cv2.putText(
    annotated,
    "Detected!",
    (10, 30),
    cv2.FONT_HERSHEY_SIMPLEX,
    ___,          # <-- fill in font scale (try 0.5 to 2.0)
    (0, 255, 0),  # green in BGR
    1,
    cv2.LINE_AA
)


# =============================================================================
# SECTION 4  —  HARD
# Morphological operations and hue wrap-around.
# =============================================================================

# Q13. After thresholding, the mask often has small noisy spots.
#      Morphological OPEN (erode then dilate) removes small white dots.
#      Morphological CLOSE (dilate then erode) fills small holes.
#
#      Create a 7x7 elliptical structuring element (the "brush" shape).
kernel = cv2.getStructuringElement(cv2.___, (7, 7))   # <-- fill in MORPH_ELLIPSE

#      Apply OPEN to remove noise
mask = cv2.morphologyEx(mask, cv2.___, kernel)         # <-- fill in MORPH_OPEN

#      Apply CLOSE to fill gaps
mask = cv2.morphologyEx(mask, cv2.___, kernel)         # <-- fill in MORPH_CLOSE


# Q14. Hue is circular — value 0 (red) and value 179 (also red) are neighbours.
#      If our target hue is 5 and tolerance is 10, the range is [-5, 15].
#      Negative hues don't exist, so we need to split into two masks:
#        mask1 = [0, 15]        (above 0)
#        mask2 = [175, 179]     (wrapping below 0 becomes 180+[-5] = 175)
#      Then combine them with bitwise OR.
#
#      Complete the wrap-around logic below:

h    = 5    # example target hue
tol  = 10   # example tolerance

lo = np.array([h - tol,  100, 100])
hi = np.array([h + tol,  255, 255])

if lo[0] < 0:
    lo2 = np.array([lo[0] + ___, lo[1], lo[2]])  # <-- how many degrees in a full hue circle? (180)
    hi2 = np.array([179,         hi[1], hi[2]])
    lo[0] = 0
    # Combine both ranges — fill in the bitwise operation that means "A OR B"
    final_mask = cv2.___(                          # <-- fill in bitwise_or
        cv2.inRange(hsv, lo,  hi),
        cv2.inRange(hsv, lo2, hi2)
    )
else:
    final_mask = cv2.inRange(hsv, lo, hi)


# Q15. BONUS — challenging!
#      The swatch strip below the colour picker is a solid rectangle filled
#      with the currently selected colour.  Complete the conversion below.
#
#      We have the selected colour as HSV: h=120, s=200, v=180.
#      We need to convert it to BGR so we can use it as a fill colour.
#
#      Hint: cv2.cvtColor needs at least a 1x1 image to work on.

h_sel, s_sel, v_sel = 120, 200, 180

hsv_pixel = np.array([[[h_sel, s_sel, v_sel]]], dtype=np.uint8)  # shape (1, 1, 3)

bgr_pixel = cv2.cvtColor(hsv_pixel, cv2.___)    # <-- fill in the conversion code

# Extract the single BGR colour as a Python list [B, G, R]
selected_bgr = bgr_pixel[0, 0].tolist()

# Fill a 50x400 rectangle with that colour
swatch = np.full((50, 400, ___), selected_bgr, dtype=np.uint8)  # <-- how many colour channels?


# =============================================================================
# HINT SHEET  (scroll down only after trying!)
# =============================================================================
#
#  Q1  → 0
#  Q2  → read
#  Q3  → imshow
#  Q4  → 0
#  Q5  → destroy
#  Q6  → HSV
#  Q7  → lower = 40,  upper = 80
#  Q8  → inRange
#  Q9  → hstack
#  Q10 → findContours
#  Q11 → 800  (or any sensible threshold),  boundingRect,  2
#  Q12 → 1.0  (or any value between 0.5–2.0)
#  Q13 → MORPH_ELLIPSE,  MORPH_OPEN,  MORPH_CLOSE
#  Q14 → 180,  bitwise_or
#  Q15 → COLOR_HSV2BGR,  3
#
