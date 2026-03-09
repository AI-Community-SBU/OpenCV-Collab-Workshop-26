"""
OpenCV HSV Colour Detector
==========================
This program opens your webcam and lets you detect a specific colour in
real time by clicking on a colour picker.

Window layout:
  ┌─────────────────────────┬─────────────────────────┐
  │   Live video feed       │   Detection mask        │
  │   (green box = match)   │   (white = match)       │
  ├─────────────────────────┴─────────────────────────┤
  │   HSV colour picker     │   Interactive sliders   │
  │   (click to choose)     │   (drag to adjust)      │
  └─────────────────────────┴─────────────────────────┘

Controls:
  - Click / drag on the colour picker  →  sets Hue and Saturation
  - Drag the "Brightness" slider       →  sets Value (how dark/light)
  - Drag the three Tolerance sliders   →  widens/narrows the colour range
  - Press Q or Esc                     →  quit
"""

import cv2
import numpy as np


# =============================================================================
# WINDOW & LAYOUT SIZES  (all values in pixels)
# =============================================================================

VIDEO_W = 640    # width of each video panel (live feed and mask side by side)
VIDEO_H = 360    # height of each video panel

PICKER_W = 640   # width of the HSV colour picker (bottom-left)
PICKER_H = 256   # height of the colour picker
SWATCH_H = 50    # height of the colour preview strip below the picker

# Total window dimensions derived from the values above
TOTAL_W = VIDEO_W * 2           # 1280  (two panels side by side)
TOP_H   = VIDEO_H               # 360   (video row height)
BOT_H   = PICKER_H + SWATCH_H  # 306   (picker + swatch)
TOTAL_H = TOP_H + BOT_H         # 666   (full window height)

# Where the picker starts inside the composite image
PICKER_X0 = 0       # picker is flush with the left edge
PICKER_Y0 = TOP_H   # picker sits directly below the video row


# =============================================================================
# APPLICATION STATE
# All values that can change while the app runs live here.
# Functions read and write this dictionary instead of using global variables.
# =============================================================================

state = {
    # Currently selected HSV colour (H=0-179, S=0-255, V=0-255)
    "h": 0,
    "s": 255,
    "v": 200,

    # How far from the selected colour we still count as a "match"
    # e.g. tol_h=10 means hues from (h-10) to (h+10) are accepted
    "tol_h": 10,
    "tol_s": 50,
    "tol_v": 50,

    # Tracks whether the user is currently dragging the colour picker
    "dragging": False,

    # Tracks which slider row (0-3) is being dragged, or None
    "slider_drag": None,
}

# The name used for the single OpenCV window
WIN = "HSV Color Detector"


# =============================================================================
# SLIDER DEFINITIONS
# Each entry describes one interactive slider in the bottom-right panel.
# Format: (state key, display label, maximum value, bar colour in BGR)
# =============================================================================

SLIDER_DEFS = [
    ("v",     "Brightness  (V)",  255, (210, 210, 210)),  # white/grey bar
    ("tol_h", "Hue Tolerance",     45, ( 80, 210, 255)),  # yellow bar
    ("tol_s", "Sat Tolerance",    120, ( 80, 255, 160)),  # green bar
    ("tol_v", "Val Tolerance",    120, (255, 190,  80)),  # blue bar
]

# Geometry of the slider panel (bottom-right quadrant)
SLIDER_X0 = PICKER_W            # left edge of the slider panel in the window
SLIDER_Y0 = TOP_H               # top edge of the slider panel in the window
SLIDER_W  = TOTAL_W - PICKER_W  # 640 pixels wide
BAR_X0_L  = 20                  # left margin inside the slider panel
BAR_X1_L  = SLIDER_W - 68      # right edge — leaves space for the value number
ROW_H     = BOT_H // len(SLIDER_DEFS)  # height of each slider row (~76 px)


# =============================================================================
# COLOUR PICKER IMAGE  (built once at startup, reused every frame)
# =============================================================================

def build_picker_image(w: int, h: int) -> np.ndarray:
    """
    Create a 2-D rectangle where:
      - x position maps to Hue       (left = 0, right = 179)
      - y position maps to Saturation (top = 255 vivid, bottom = 0 grey)

    We build this by constructing three 2-D arrays (one per HSV channel)
    then converting the whole thing from HSV to BGR in one shot.
    """
    # Create a (h, w) grid where every column has the same hue value
    hue = np.tile(
        np.linspace(0, 179, w, dtype=np.float32),  # one row of hue values
        (h, 1)                                       # repeat for every row
    ).astype(np.uint8)

    # Create a (h, w) grid where every row has the same saturation value
    sat = np.tile(
        np.linspace(255, 0, h, dtype=np.float32)[:, np.newaxis],  # one column
        (1, w)                                                      # repeat for every column
    ).astype(np.uint8)

    # Lock brightness (Value) to a constant so colours look vivid
    val = np.full((h, w), 220, dtype=np.uint8)

    # Stack the three channels into a (h, w, 3) HSV image, then convert to BGR
    hsv_image = np.stack([hue, sat, val], axis=2)
    return cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)


# Build the picker once — it never changes so we don't need to rebuild each frame
PICKER_BASE = build_picker_image(PICKER_W, PICKER_H)


# =============================================================================
# COORDINATE CONVERSION HELPERS
# =============================================================================

def pixel_to_hs(px: int, py: int):
    """
    Convert a pixel position (px, py) inside the colour picker
    into a Hue (0-179) and Saturation (0-255) value.

    We clamp px/py so clicks outside the image are still valid.
    """
    px = int(np.clip(px, 0, PICKER_W - 1))  # clamp to valid column range
    py = int(np.clip(py, 0, PICKER_H - 1))  # clamp to valid row range

    # Scale x linearly from [0, PICKER_W-1] to [0, 179]
    h = int(round(px * 179 / (PICKER_W - 1)))

    # Scale y linearly, but flip it: top = high saturation, bottom = low
    s = int(round((PICKER_H - 1 - py) * 255 / (PICKER_H - 1)))

    return h, s


def hs_to_pixel(h: int, s: int):
    """
    Convert a Hue + Saturation value back into a pixel position
    so we can draw the crosshair in the right spot.
    """
    px = int(round(h * (PICKER_W - 1) / 179))
    py = int(round((PICKER_H - 1) - s * (PICKER_H - 1) / 255))
    return px, py


# =============================================================================
# SLIDER HELPER
# =============================================================================

def update_slider_from_x(row: int, local_x: int) -> None:
    """
    Given a slider row index and an x pixel position inside the slider panel,
    calculate what value that position represents and store it in state.
    """
    key, _, max_val, _ = SLIDER_DEFS[row]
    bar_width = BAR_X1_L - BAR_X0_L

    # Map x position proportionally onto [0, max_val], clamped to that range
    new_value = int(np.clip(
        (local_x - BAR_X0_L) / bar_width * max_val,
        0, max_val
    ))
    state[key] = new_value


# =============================================================================
# MOUSE CALLBACK
# OpenCV calls this function every time the user does anything with the mouse.
# The coordinates x, y are relative to the top-left of the window.
# =============================================================================

def on_mouse(event, x, y, flags, _param):
    # --- Left button pressed down ---
    if event == cv2.EVENT_LBUTTONDOWN:

        # Check if the click is inside the colour picker area
        rx = x - PICKER_X0   # x relative to the picker's left edge
        ry = y - PICKER_Y0   # y relative to the picker's top edge
        if 0 <= rx < PICKER_W and 0 <= ry < PICKER_H:
            state["dragging"]    = True   # start picker drag
            state["slider_drag"] = None
            state["h"], state["s"] = pixel_to_hs(rx, ry)
            return  # don't check sliders

        # Check if the click is inside the slider panel
        lx = x - SLIDER_X0   # x relative to the slider panel's left edge
        ly = y - SLIDER_Y0   # y relative to the slider panel's top edge
        if 0 <= lx < SLIDER_W and 0 <= ly < BOT_H:
            row = ly // ROW_H  # which slider row did we click?
            if 0 <= row < len(SLIDER_DEFS):
                state["dragging"]    = False
                state["slider_drag"] = row
                update_slider_from_x(row, lx)

    # --- Left button released ---
    elif event == cv2.EVENT_LBUTTONUP:
        state["dragging"]    = False
        state["slider_drag"] = None

    # --- Mouse moved (only matters if we're in a drag) ---
    elif event == cv2.EVENT_MOUSEMOVE:
        if state["dragging"]:
            # Update H+S from the picker as the user drags
            rx = x - PICKER_X0
            ry = y - PICKER_Y0
            if 0 <= ry < PICKER_H:
                state["h"], state["s"] = pixel_to_hs(rx, ry)

        elif state["slider_drag"] is not None:
            # Update the active slider as the user drags
            lx = x - SLIDER_X0
            update_slider_from_x(state["slider_drag"], lx)


# =============================================================================
# RENDER: BOTTOM PANEL  (picker on left, sliders on right)
# =============================================================================

def render_bottom_panel() -> np.ndarray:
    """Build the bottom half of the window and return it as a BGR image."""

    h_sel = state["h"]
    s_sel = state["s"]
    v_sel = state["v"]
    th    = state["tol_h"]
    ts    = state["tol_s"]

    # -------------------------------------------------------------------------
    # LEFT SIDE: HSV colour picker
    # -------------------------------------------------------------------------
    picker = PICKER_BASE.copy()  # start from the pre-built gradient

    # Draw a translucent rectangle showing the current tolerance range.
    # This lets the user see which area of the picker is "in range".
    rx1 = int(max(0,   h_sel - th) * (PICKER_W - 1) / 179)
    rx2 = int(min(179, h_sel + th) * (PICKER_W - 1) / 179)
    ry1 = int((PICKER_H - 1) - min(255, s_sel + ts) * (PICKER_H - 1) / 255)
    ry2 = int((PICKER_H - 1) - max(0,   s_sel - ts) * (PICKER_H - 1) / 255)

    # To make it semi-transparent: blend a white-filled copy with the original
    tint = picker.copy()
    cv2.rectangle(tint, (rx1, ry1), (rx2, ry2), (220, 220, 220), -1)
    cv2.addWeighted(tint, 0.22, picker, 0.78, 0, picker)  # 22% tint, 78% original
    cv2.rectangle(picker, (rx1, ry1), (rx2, ry2), (230, 230, 230), 1)  # border

    # Draw a crosshair where the current H+S selection is
    cx, cy = hs_to_pixel(h_sel, s_sel)
    cv2.drawMarker(picker, (cx, cy), (0,   0,   0),   cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
    cv2.drawMarker(picker, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)

    # Label the axes so beginners know what x and y mean
    cv2.putText(picker, "Hue  0",                  (4, PICKER_H - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(picker, "179",                     (PICKER_W - 32, PICKER_H - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(picker, "Sat 255",                 (4, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(picker, "Sat 0",                   (4, PICKER_H - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(picker, "Click / drag to pick colour",
                (PICKER_W // 2 - 100, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    # Colour swatch strip — shows the exact selected colour as a solid block
    selected_bgr = cv2.cvtColor(
        np.array([[[h_sel, s_sel, v_sel]]], dtype=np.uint8),
        cv2.COLOR_HSV2BGR
    )[0, 0].tolist()

    # Choose black or white text depending on how bright the selected colour is
    lum = 0.299 * selected_bgr[2] + 0.587 * selected_bgr[1] + 0.114 * selected_bgr[0]
    text_colour = (0, 0, 0) if lum > 128 else (255, 255, 255)

    swatch = np.full((SWATCH_H, PICKER_W, 3), selected_bgr, dtype=np.uint8)
    cv2.putText(swatch,
                f"Selected colour   H: {h_sel:3d}   S: {s_sel:3d}   V: {v_sel:3d}",
                (12, SWATCH_H - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_colour, 1, cv2.LINE_AA)

    # Stack the picker image above the swatch strip
    left_col = np.vstack([picker, swatch])

    # -------------------------------------------------------------------------
    # RIGHT SIDE: Interactive sliders
    # -------------------------------------------------------------------------
    right_col = render_slider_panel(TOTAL_W - PICKER_W, BOT_H)

    # Combine left and right halves side by side
    return np.hstack([left_col, right_col])


# =============================================================================
# RENDER: INTERACTIVE SLIDER PANEL
# Each slider is drawn manually as a labelled track bar with a draggable thumb.
# =============================================================================

def render_slider_panel(w: int, h: int) -> np.ndarray:
    """Draw all four sliders into a dark panel and return it as a BGR image."""

    panel    = np.full((h, w, 3), (22, 22, 22), dtype=np.uint8)  # dark background
    bar_w    = BAR_X1_L - BAR_X0_L    # pixel width of the draggable track
    dragged  = state["slider_drag"]   # which row (if any) is being dragged

    for i, (key, name, max_val, colour) in enumerate(SLIDER_DEFS):
        current_val = state[key]
        row_top     = i * ROW_H        # y pixel where this row starts
        label_y     = row_top + 28     # y position of the text label
        track_y     = row_top + 46     # y position of the slider track
        track_h     = 18               # height of the track bar
        is_active   = (dragged == i)   # True only while the user drags this slider

        # Horizontal divider between rows
        if i > 0:
            cv2.line(panel, (0, row_top), (w, row_top), (60, 60, 60), 1)

        # Highlight the active row slightly so it stands out
        if is_active:
            cv2.rectangle(panel, (0, row_top), (w, row_top + ROW_H), (40, 40, 40), -1)

        # Slider name label — brighter when active
        name_colour = (255, 255, 255) if is_active else (200, 200, 200)
        cv2.putText(panel, name,
                    (BAR_X0_L, label_y),
                    cv2.FONT_HERSHEY_DUPLEX, 0.68, name_colour, 1, cv2.LINE_AA)

        # Draw the track groove (dark background + border)
        cv2.rectangle(panel, (BAR_X0_L, track_y), (BAR_X1_L, track_y + track_h), (50, 50, 50), -1)
        cv2.rectangle(panel, (BAR_X0_L, track_y), (BAR_X1_L, track_y + track_h), (95, 95, 95),  1)

        # Fill the left portion of the track proportionally to the current value
        fill_px = int(current_val / max(max_val, 1) * bar_w)
        if fill_px > 0:
            cv2.rectangle(panel,
                          (BAR_X0_L, track_y),
                          (BAR_X0_L + fill_px, track_y + track_h),
                          colour, -1)

        # Draggable thumb circle at the fill position
        thumb_x = BAR_X0_L + fill_px
        radius  = 13 if is_active else 10
        cv2.circle(panel, (thumb_x, track_y + track_h // 2), radius, (255, 255, 255), -1)
        cv2.circle(panel, (thumb_x, track_y + track_h // 2), radius, colour,          2)

        # Numeric value to the right of the track
        cv2.putText(panel, str(current_val),
                    (BAR_X1_L + 8, track_y + track_h - 2),
                    cv2.FONT_HERSHEY_DUPLEX, 0.65, colour, 1, cv2.LINE_AA)

    # Small usage hint at the very bottom of the panel
    cv2.putText(panel, "Click and drag any slider to adjust",
                (BAR_X0_L, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (90, 90, 90), 1, cv2.LINE_AA)

    return panel


# =============================================================================
# COLOUR DETECTION
# =============================================================================

def detect_and_annotate(frame_bgr: np.ndarray):
    """
    Given a BGR camera frame:
      1. Convert it to HSV colour space.
      2. Build a binary mask where pixels within the selected colour range are white.
      3. Clean up the mask with morphological operations.
      4. Find contours (blobs) in the mask and draw bounding boxes on the frame.

    Returns (annotated_frame, mask).
    """

    # Step 1: convert the camera frame from BGR to HSV.
    # HSV separates colour (Hue) from brightness, making colour detection
    # much more robust to changes in lighting than using BGR directly.
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Read the current target colour and tolerances from state
    h, s, v    = state["h"], state["s"], state["v"]
    th, ts, tv = state["tol_h"], state["tol_s"], state["tol_v"]

    # Step 2: build the lower and upper bounds of the colour range.
    # Any pixel whose HSV values fall between lo and hi will be white in the mask.
    lo = np.array([max(0,   h - th),  max(0,   s - ts),  max(0,   v - tv)])
    hi = np.array([min(179, h + th),  min(255, s + ts),  min(255, v + tv)])

    # Special case: hue is circular (0 and 179 are neighbours).
    # If the range wraps around 0  (e.g. lo_h = -5)  we need two masks OR'd together.
    # If the range wraps around 179 (e.g. hi_h = 182) same idea on the other side.
    if lo[0] < 0:
        # Range crosses the 0 boundary: split into [lo+180, 179] and [0, hi]
        lo2 = np.array([lo[0] + 180, lo[1], lo[2]])
        hi2 = np.array([179,         hi[1], hi[2]])
        lo[0] = 0
        mask = cv2.bitwise_or(cv2.inRange(hsv, lo, hi), cv2.inRange(hsv, lo2, hi2))
    elif hi[0] > 179:
        # Range crosses the 179 boundary: split into [lo, 179] and [0, hi-180]
        lo2 = np.array([0,           lo[1], lo[2]])
        hi2 = np.array([hi[0] - 180, hi[1], hi[2]])
        hi[0] = 179
        mask = cv2.bitwise_or(cv2.inRange(hsv, lo, hi), cv2.inRange(hsv, lo2, hi2))
    else:
        # Normal case: no wrap-around needed
        mask = cv2.inRange(hsv, lo, hi)

    # Step 3: morphological clean-up.
    # OPEN  = erode then dilate  → removes small noise specks
    # CLOSE = dilate then erode  → fills small holes inside detected regions
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # Step 4: find all separate blobs in the mask and draw a bounding box for each
    annotated   = frame_bgr.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 800:
            continue  # ignore tiny blobs — likely noise

        x, y, w, hb = cv2.boundingRect(contour)
        cv2.rectangle(annotated, (x, y), (x + w, y + hb), (0, 255, 0), 2)
        cv2.putText(annotated, f"{int(area)} px",
                    (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 0), 1, cv2.LINE_AA)

    return annotated, mask


# =============================================================================
# MAIN LOOP
# =============================================================================

def main():
    # Create a single resizable window
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, TOTAL_W, TOTAL_H)

    # Register our mouse callback so clicks/drags are forwarded to on_mouse()
    cv2.setMouseCallback(WIN, on_mouse)

    # Open the default webcam (index 0)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        return

    # Ask for a higher resolution — the camera will use the closest it supports
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("HSV Color Detector started.")
    print("  Click / drag the colour picker to choose a colour.")
    print("  Drag the sliders (bottom-right) to adjust brightness and tolerance.")
    print("  Press Q or Esc to quit.")

    while True:
        # Read one frame from the webcam
        ret, frame = cap.read()
        if not ret:
            continue  # skip if the frame couldn't be read (rare but possible)

        # Run colour detection on the raw frame
        annotated, mask = detect_and_annotate(frame)

        # Resize panels to fit our layout
        vid_panel  = cv2.resize(annotated, (VIDEO_W, VIDEO_H))
        mask_panel = cv2.cvtColor(cv2.resize(mask, (VIDEO_W, VIDEO_H)), cv2.COLOR_GRAY2BGR)

        # Add labelling banners at the top of each panel
        cv2.rectangle(vid_panel,  (0, 0), (VIDEO_W, 32), (0, 0, 0), -1)
        cv2.rectangle(mask_panel, (0, 0), (VIDEO_W, 32), (0, 0, 0), -1)
        cv2.putText(vid_panel,  "LIVE FEED  -  green boxes = detected colour",
                    (10, 22), cv2.FONT_HERSHEY_DUPLEX, 0.52, (0, 230, 0),    1, cv2.LINE_AA)
        cv2.putText(mask_panel, "DETECTION MASK  -  white = matched region",
                    (10, 22), cv2.FONT_HERSHEY_DUPLEX, 0.52, (220, 220, 220), 1, cv2.LINE_AA)

        # Assemble the full composite window:
        #   top_row    = live feed (left) + mask (right)
        #   bottom_row = colour picker (left) + sliders (right)
        top_row    = np.hstack([vid_panel, mask_panel])
        bottom_row = render_bottom_panel()
        composite  = np.vstack([top_row, bottom_row])

        # Show the assembled frame
        cv2.imshow(WIN, composite)

        # Wait 1 ms for a key press; quit on Q or Esc
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break

    # Release the camera and close the window cleanly
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
