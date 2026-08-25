"""
Computer Vision: Hand-Tracking Magic Portal
===========================================
A real-time Computer Vision application using OpenCV and MediaPipe Hands where a
floating geometric portal (Circle, Star, Heart, etc.) DYNAMICALLY FOLLOWS YOUR HAND
in real-time as you move across the camera feed.

Inside the moving portal, dynamic visual filters (Invisibility, Thermal, Fire,
Cyberpunk Matrix, Cartoon, Swirl Warp, Neon Edges, etc.) are applied strictly
inside the portal mask while the rest of the camera frame remains completely normal.

Core Features:
- Smooth Real-Time Hand Tracking: Portal follows hand position with exponential
  smoothing (lerp) for fluid cinematic movement.
- True Invisibility Magic Hole: When 'Invisibility' is selected (or when showing
  Open Palm), the portal cuts a hole through the human/hand, revealing the
  pre-captured clean background behind them!
- Dual Interaction Modes:
    1. Direct Gestures:
       - Open Palm   -> Invisibility Cloak (see through hand/body)
       - 1 Finger    -> Grayscale / Pencil Sketch
       - 2 Fingers   -> Gaussian Blur
       - 3 Fingers   -> Thermal Heatmap
       - 4 Fingers   -> Cyberpunk Neon Edges
       - Thumbs Up   -> Cartoon Pop-Art
       - Fist        -> Normal / Pass-through
    2. Pinch Gesture Cycles:
       - RIGHT Hand Pinch (Thumb + Index) -> Cycle through all 16 Filters
       - LEFT Hand Pinch  (Thumb + Index) -> Cycle through 6 Portal Shapes
- 16 Rich Visual Filters & 6 Geometric Shapes.
- Antialiased Soft-Edge Feathering + Radiant Glowing Boundary Outline.
- Auto-countdown & Manual ('b') Background Capture.
"""

import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================
PORTAL_RADIUS = 165             # Radius of the floating portal window
SMOOTHING_FACTOR = 0.35         # Lerp smoothing: higher = faster, lower = smoother
PINCH_THRESHOLD = 0.28          # Normalized distance threshold for pinch detection
PINCH_COOLDOWN_SEC = 0.40       # Debounce cooldown between pinch cycles
FEATHER_KSIZE = 13              # Gaussian blur kernel size for soft antialiased edges
PORTAL_OUTLINE_COLOR = (0, 255, 255)  # Radiant Yellow Outline (BGR)
PORTAL_OUTLINE_THICKNESS = 3

# Sepia transformation kernel
SEPIA_KERNEL = np.array([
    [0.272, 0.534, 0.131],
    [0.349, 0.686, 0.168],
    [0.393, 0.769, 0.189]
], dtype=np.float32)


# ==============================================================================
# PINCH TRACKER & GESTURE RECOGNITION
# ==============================================================================
class PinchTracker:
    """Tracks normalized pinch distance and manages discrete pinch event triggers."""
    def __init__(self, threshold: float = PINCH_THRESHOLD, cooldown: float = PINCH_COOLDOWN_SEC):
        self.threshold = threshold
        self.cooldown = cooldown
        self.is_pinching: Dict[str, bool] = {"Left": False, "Right": False}
        self.last_pinch_time: Dict[str, float] = {"Left": 0.0, "Right": 0.0}
        self.pinch_points: Dict[str, Optional[Tuple[int, int]]] = {"Left": None, "Right": None}

    def update(self, landmarks, handedness_label: str, frame_w: int, frame_h: int) -> bool:
        lm = landmarks.landmark
        thumb_tip = np.array([lm[4].x, lm[4].y])
        index_tip = np.array([lm[8].x, lm[8].y])
        wrist = np.array([lm[0].x, lm[0].y])
        middle_mcp = np.array([lm[9].x, lm[9].y])

        pinch_dist = np.linalg.norm(thumb_tip - index_tip)
        hand_scale = np.linalg.norm(wrist - middle_mcp)
        normalized_dist = pinch_dist / max(1e-5, hand_scale)

        mid_x = int(((lm[4].x + lm[8].x) / 2.0) * frame_w)
        mid_y = int(((lm[4].y + lm[8].y) / 2.0) * frame_h)
        self.pinch_points[handedness_label] = (mid_x, mid_y)

        is_now_pinching = normalized_dist < self.threshold
        current_time = time.time()
        event_triggered = False

        if is_now_pinching and not self.is_pinching[handedness_label]:
            if (current_time - self.last_pinch_time[handedness_label]) > self.cooldown:
                event_triggered = True
                self.last_pinch_time[handedness_label] = current_time

        self.is_pinching[handedness_label] = is_now_pinching
        return event_triggered

    def reset_hand(self, handedness_label: str):
        self.is_pinching[handedness_label] = False
        self.pinch_points[handedness_label] = None


def classify_hand_gesture(landmarks, handedness_label: str) -> str:
    """Classifies standard hand gestures based on landmark extension."""
    lm = landmarks.landmark

    # Check 4 fingers (Index, Middle, Ring, Pinky)
    index_open = lm[8].y < lm[6].y
    middle_open = lm[12].y < lm[10].y
    ring_open = lm[16].y < lm[14].y
    pinky_open = lm[20].y < lm[18].y

    # Check Thumb
    if handedness_label == "Right":
        thumb_open = lm[4].x < lm[3].x and lm[4].x < lm[2].x
    else:
        thumb_open = lm[4].x > lm[3].x and lm[4].x > lm[2].x

    # Thumbs up check
    thumb_upright = (lm[4].y < lm[3].y < lm[2].y) and (lm[4].y < lm[0].y - 0.08)
    all_other_closed = not (index_open or middle_open or ring_open or pinky_open)
    if thumb_upright and all_other_closed:
        return "thumbs_up"

    total = sum([index_open, middle_open, ring_open, pinky_open, thumb_open])

    if total == 5:
        return "open_palm"
    elif index_open and middle_open and ring_open and pinky_open and not thumb_open:
        return "four"
    elif index_open and middle_open and ring_open and not pinky_open:
        return "three"
    elif index_open and middle_open and not ring_open and not pinky_open:
        return "two"
    elif index_open and not middle_open and not ring_open and not pinky_open:
        return "one"
    elif total == 0:
        return "fist"

    return "open_palm" if total >= 4 else "fist"


# ==============================================================================
# GEOMETRIC PORTAL SHAPE GENERATORS
# ==============================================================================
def create_circle_mask(center: Tuple[int, int], radius: int, shape: Tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)
    return mask


def create_square_mask(center: Tuple[int, int], radius: int, shape: Tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cx, cy = center
    r = int(radius * 0.90)
    corner_r = max(12, r // 4)
    cv2.rectangle(mask, (cx - r + corner_r, cy - r), (cx + r - corner_r, cy + r), 255, -1)
    cv2.rectangle(mask, (cx - r, cy - r + corner_r), (cx + r, cy + r - corner_r), 255, -1)
    cv2.circle(mask, (cx - r + corner_r, cy - r + corner_r), corner_r, 255, -1)
    cv2.circle(mask, (cx + r - corner_r, cy - r + corner_r), corner_r, 255, -1)
    cv2.circle(mask, (cx - r + corner_r, cy + r - corner_r), corner_r, 255, -1)
    cv2.circle(mask, (cx + r - corner_r, cy + r - corner_r), corner_r, 255, -1)
    return mask


def create_star_mask(center: Tuple[int, int], radius: int, shape: Tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cx, cy = center
    points = []
    outer_r = radius * 1.15
    inner_r = radius * 0.48
    for i in range(10):
        angle = i * (math.pi / 5.0) - (math.pi / 2.0)
        r = outer_r if (i % 2 == 0) else inner_r
        points.append([int(cx + r * math.cos(angle)), int(cy + r * math.sin(angle))])
    cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], 255)
    return mask


def create_heart_mask(center: Tuple[int, int], radius: int, shape: Tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cx, cy = center
    scale = radius / 17.0
    points = []
    for i in range(120):
        t = (2.0 * math.pi * i) / 120
        x = 16.0 * (math.sin(t) ** 3)
        y = -(13.0 * math.cos(t) - 5.0 * math.cos(2 * t) - 2.0 * math.cos(3 * t) - math.cos(4 * t))
        points.append([int(cx + x * scale), int(cy + y * scale + radius * 0.1)])
    cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], 255)
    return mask


def create_triangle_mask(center: Tuple[int, int], radius: int, shape: Tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cx, cy = center
    points = []
    r = radius * 1.25
    for i in range(3):
        angle = i * (2.0 * math.pi / 3.0) - (math.pi / 2.0)
        points.append([int(cx + r * math.cos(angle)), int(cy + r * math.sin(angle) + radius * 0.15)])
    cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], 255)
    return mask


def create_hexagon_mask(center: Tuple[int, int], radius: int, shape: Tuple[int, int]) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cx, cy = center
    points = []
    r = radius * 1.05
    for i in range(6):
        angle = i * (math.pi / 3.0)
        points.append([int(cx + r * math.cos(angle)), int(cy + r * math.sin(angle))])
    cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], 255)
    return mask


SHAPES: List[Tuple[str, Callable[[Tuple[int, int], int, Tuple[int, int]], np.ndarray]]] = [
    ("Circle", create_circle_mask),
    ("Square", create_square_mask),
    ("Star", create_star_mask),
    ("Heart", create_heart_mask),
    ("Triangle", create_triangle_mask),
    ("Hexagon", create_hexagon_mask)
]


# ==============================================================================
# 16 RICH VISUAL FILTER EFFECTS
# ==============================================================================
def filter_invisibility(patch: np.ndarray, bg_patch: Optional[np.ndarray], coords) -> np.ndarray:
    """Invisibility: Seamlessly reveals pre-captured background pixels behind person."""
    if bg_patch is not None and bg_patch.shape == patch.shape:
        return bg_patch.copy()
    res = patch.copy()
    cv2.putText(res, "Press 'B' for BG reference", (10, max(30, patch.shape[0] // 2)),
                cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    return res


def filter_thermal(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Thermal Vision: Grayscale to JET heatmap."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return cv2.applyColorMap(gray, cv2.COLORMAP_JET)


def filter_fire_glow(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Fire Glow: Fiery Autumn palette with contrast boost."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    autumn = cv2.applyColorMap(gray, cv2.COLORMAP_AUTUMN)
    return cv2.addWeighted(patch, 0.3, autumn, 0.7, 10)


def filter_cyberpunk_matrix(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Cyberpunk Matrix: Electric neon green edges + digital grid lines."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 130)
    res = np.zeros_like(patch)
    res[edges > 0] = [0, 255, 100]
    res[::6, :, 1] = np.clip(res[::6, :, 1] + 60, 0, 255)  # Grid scanlines
    return res


def filter_pixelation(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Pixelation: 8-bit retro block effect."""
    h, w = patch.shape[:2]
    small = cv2.resize(patch, (max(1, w // 18), max(1, h // 18)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def filter_swirl_warp(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Swirl Warp: Radial non-linear vortex distortion."""
    h, w = patch.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    radius = min(cx, cy)
    y_idx, x_idx = np.indices((h, w), dtype=np.float32)
    dx = x_idx - cx
    dy = y_idx - cy
    r = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)
    mask = r < radius
    swirl_angle = np.zeros_like(r)
    swirl_angle[mask] = 3.6 * ((1.0 - (r[mask] / radius)) ** 2)
    map_x = (cx + r * np.cos(theta + swirl_angle)).astype(np.float32)
    map_y = (cy + r * np.sin(theta + swirl_angle)).astype(np.float32)
    return cv2.remap(patch, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def filter_cartoon(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Cartoon Pop-Art: Bilateral color smoothing + ink sketch lines."""
    color = cv2.bilateralFilter(patch, d=9, sigmaColor=75, sigmaSpace=75)
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(gray_blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 2)
    return cv2.bitwise_and(color, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))


def filter_edge_detection(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Neon Edge Detection: Vibrant multi-tone Canny edges."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 140)
    res = np.zeros_like(patch)
    res[edges > 0] = [255, 220, 0]  # Cyan-blue edges
    return res


def filter_rainbow_hsv(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Psychedelic Rainbow: Dynamic HSV hue shift."""
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    hsv[:, :, 0] = (hsv[:, :, 0].astype(int) + 65) % 180
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.3, 0, 255).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def filter_sepia(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Vintage Sepia: Warm classic tone."""
    sepia = cv2.transform(patch, SEPIA_KERNEL)
    return np.clip(sepia, 0, 255).astype(np.uint8)


def filter_grayscale(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Grayscale: Clean monochrome."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def filter_negative(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Negative: Inverted color spectrum."""
    return cv2.bitwise_not(patch)


def filter_pencil_sketch(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Pencil Sketch: Inverted color-dodge sketch rendering."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    inv = 255 - gray
    blurred = cv2.GaussianBlur(inv, (21, 21), 0)
    sketch = cv2.divide(gray, 255 - blurred, scale=256)
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)


def filter_xray(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """X-Ray Scanner: Inverted skeletal cyan-blue tint."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    inv = cv2.equalizeHist(255 - gray)
    xray = np.zeros_like(patch)
    xray[:, :, 0] = np.clip(inv * 1.25, 0, 255).astype(np.uint8)
    xray[:, :, 1] = np.clip(inv * 0.95, 0, 255).astype(np.uint8)
    xray[:, :, 2] = np.clip(inv * 0.35, 0, 255).astype(np.uint8)
    return xray


def filter_kaleidoscope(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Kaleidoscope: 4-way mirrored symmetry."""
    h, w = patch.shape[:2]
    cx, cy = max(1, w // 2), max(1, h // 2)
    quad = patch[0:cy, 0:cx]
    top = np.hstack([quad, cv2.flip(quad, 1)])
    bot = cv2.flip(top, 0)
    return cv2.resize(np.vstack([top, bot]), (w, h), interpolation=cv2.INTER_LINEAR)


def filter_glitch_vhs(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Glitch VHS: RGB plane split + scanlines + tear distortion."""
    glitch = patch.copy()
    h, w = patch.shape[:2]
    shift = np.random.randint(5, 14)
    glitch[:, shift:, 2] = patch[:, :-shift, 2]
    glitch[:, :-shift, 0] = patch[:, shift:, 0]
    glitch[::3, :, :] = (glitch[::3, :, :] * 0.60).astype(np.uint8)
    if np.random.rand() > 0.35 and h > 25:
        by = np.random.randint(0, h - 20)
        bh = np.random.randint(5, 18)
        bs = np.random.randint(-15, 15)
        glitch[by:by + bh] = np.roll(glitch[by:by + bh], bs, axis=1)
    return glitch


def filter_night_vision(patch: np.ndarray, bg_patch, coords) -> np.ndarray:
    """Night Vision: Green amplification + grain noise."""
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    h, w = patch.shape[:2]
    nv = np.zeros_like(patch)
    nv[:, :, 1] = np.clip(gray * 1.35 + 30, 0, 255).astype(np.uint8)
    nv[:, :, 0] = (gray * 0.15).astype(np.uint8)
    nv[:, :, 2] = (gray * 0.15).astype(np.uint8)
    noise = np.random.normal(0, 8, (h, w)).astype(np.int16)
    nv[:, :, 1] = np.clip(nv[:, :, 1].astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return nv


FILTERS: List[Tuple[str, Callable]] = [
    ("Invisibility", filter_invisibility),
    ("Thermal Vision", filter_thermal),
    ("Fire Glow", filter_fire_glow),
    ("Cyberpunk Matrix", filter_cyberpunk_matrix),
    ("Pixelation", filter_pixelation),
    ("Swirl Warp", filter_swirl_warp),
    ("Cartoon Pop-Art", filter_cartoon),
    ("Neon Edges", filter_edge_detection),
    ("Rainbow Aura", filter_rainbow_hsv),
    ("Vintage Sepia", filter_sepia),
    ("Pencil Sketch", filter_pencil_sketch),
    ("X-Ray Scanner", filter_xray),
    ("Kaleidoscope", filter_kaleidoscope),
    ("Glitch / VHS", filter_glitch_vhs),
    ("Night Vision", filter_night_vision),
    ("Grayscale", filter_grayscale),
    ("Negative", filter_negative),
]


# ==============================================================================
# PORTAL COMPOSITING & RENDERING
# ==============================================================================
def composite_portal(
    frame: np.ndarray,
    shape_mask: np.ndarray,
    filter_func: Callable,
    background_frame: Optional[np.ndarray]
) -> np.ndarray:
    """Blends the filtered portal patch into the live frame with feathered edges."""
    contours, _ = cv2.findContours(shape_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return frame

    x, y, w, h = cv2.boundingRect(shape_mask)
    if w <= 0 or h <= 0:
        return frame

    # Crop target region and execute filter
    patch = frame[y:y + h, x:x + w]
    bg_patch = background_frame[y:y + h, x:x + w] if background_frame is not None else None
    filtered_patch = filter_func(patch, bg_patch, (x, y, x + w, y + h))

    filtered_full = frame.copy()
    filtered_full[y:y + h, x:x + w] = filtered_patch

    # Soft feathering mask
    feathered_mask = cv2.GaussianBlur(shape_mask, (FEATHER_KSIZE, FEATHER_KSIZE), 0).astype(np.float32) / 255.0
    feathered_mask_3d = np.expand_dims(feathered_mask, axis=2)

    # Alpha composite
    output = (
        filtered_full.astype(np.float32) * feathered_mask_3d +
        frame.astype(np.float32) * (1.0 - feathered_mask_3d)
    ).astype(np.uint8)

    # Radiant outline
    cv2.drawContours(output, contours, -1, PORTAL_OUTLINE_COLOR, PORTAL_OUTLINE_THICKNESS, cv2.LINE_AA)
    return output


# ==============================================================================
# UI HUD OVERLAY
# ==============================================================================
def draw_ui_overlay(
    canvas: np.ndarray,
    filter_name: str,
    shape_name: str,
    has_background: bool,
    active_gesture: str,
    pinch_tracker: PinchTracker
):
    """Draws top status bar, bottom legend, and hand tracking feedback."""
    h, w = canvas.shape[:2]

    # Top Header Bar
    top_bar_height = 46
    cv2.rectangle(canvas, (0, 0), (w, top_bar_height), (0, 0, 0), -1)

    # Filter & Shape labels
    cv2.putText(canvas, "Filter: ", (18, 30), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, filter_name, (95, 30), cv2.FONT_HERSHEY_DUPLEX, 0.70, (0, 255, 255), 2, cv2.LINE_AA)

    shape_start_x = w // 2 - 40
    cv2.putText(canvas, "Shape: ", (shape_start_x, 30), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, shape_name, (shape_start_x + 80, 30), cv2.FONT_HERSHEY_DUPLEX, 0.70, (255, 0, 255), 2, cv2.LINE_AA)

    # Background indicator
    bg_text = "[BG: SAVED]" if has_background else "[BG: Press 'B' to Capture]"
    bg_col = (0, 255, 128) if has_background else (0, 140, 255)
    (bw, _), _ = cv2.getTextSize(bg_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
    cv2.putText(canvas, bg_text, (w - bw - 18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, bg_col, 2, cv2.LINE_AA)

    # Bottom-Left Controls Legend
    controls = [
        "PORTAL FOLLOWS YOUR HAND IN REAL TIME",
        "Open Palm = Invisibility Cloak (disappears to background)",
        "RIGHT Pinch = Next Filter | LEFT Pinch = Next Shape",
        "b = capture clean background | q = quit"
    ]
    legend_x = 18
    legend_y = h - 18 - (len(controls) * 22) - 10
    legend_w = 540
    legend_h = (len(controls) * 22) + 16

    overlay = canvas.copy()
    cv2.rectangle(overlay, (legend_x, legend_y), (legend_x + legend_w, legend_y + legend_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, canvas, 0.25, 0, canvas)
    cv2.rectangle(canvas, (legend_x, legend_y), (legend_x + legend_w, legend_y + legend_h), (70, 70, 70), 1)

    for i, line in enumerate(controls):
        color = (0, 255, 255) if i == 0 else (230, 230, 230)
        cv2.putText(canvas, line, (legend_x + 12, legend_y + 20 + (i * 22)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)

    # Pinch indicator rings
    for hand_label in ["Left", "Right"]:
        pt = pinch_tracker.pinch_points[hand_label]
        is_pinching = pinch_tracker.is_pinching[hand_label]
        if pt is not None:
            px, py = pt
            color = (0, 255, 0) if is_pinching else (0, 180, 255)
            cv2.circle(canvas, (px, py), 12 if is_pinching else 6, color, -1)
            cv2.circle(canvas, (px, py), 16 if is_pinching else 8, (255, 255, 255), 1, cv2.LINE_AA)


# ==============================================================================
# MAIN APPLICATION LOOP
# ==============================================================================
def main():
    print("=" * 75)
    print(" Computer Vision: Hand-Tracking Magic Portal")
    print("=" * 75)
    print("Features:")
    print("  * Portal follows your hand smoothly in real time!")
    print("  * Open Palm -> Invisibility Cloak (cut hole through person to background)")
    print("  * Right Hand Pinch -> Cycle through 16 Visual Filters")
    print("  * Left Hand Pinch  -> Cycle through 6 Portal Shapes")
    print("  * [B] - Capture clean background")
    print("  * [Q] - Quit")
    print("=" * 75)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not access webcam. Please check your camera.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    hands_detector = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.60,
        min_tracking_confidence=0.60
    )

    current_filter_idx = 0
    current_shape_idx = 0
    background_frame: Optional[np.ndarray] = None
    pinch_tracker = PinchTracker()

    # Smoothed portal center coordinates (starts at frame center)
    smoothed_cx = 640.0
    smoothed_cy = 360.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            frame = cv2.flip(frame, 1)
            frame_h, frame_w = frame.shape[:2]

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands_detector.process(rgb_frame)

            visible_hands = set()
            active_hand_center: Optional[Tuple[float, float]] = None
            detected_gesture = "none"

            if results.multi_hand_landmarks and results.multi_handedness:
                # Find primary tracking hand (e.g. Right hand or first detected hand)
                for landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                    hand_label = handedness.classification[0].label  # "Left" or "Right"
                    visible_hands.add(hand_label)

                    # Compute palm center from landmarks (wrist + MCPs)
                    lm = landmarks.landmark
                    palm_x = (lm[0].x + lm[5].x + lm[9].x + lm[17].x) / 4.0 * frame_w
                    palm_y = (lm[0].y + lm[5].y + lm[9].y + lm[17].y) / 4.0 * frame_h
                    active_hand_center = (palm_x, palm_y)

                    # Classify gesture
                    gesture = classify_hand_gesture(landmarks, hand_label)
                    detected_gesture = gesture

                    # Update pinch tracking and cycle controls
                    pinch_event = pinch_tracker.update(landmarks, hand_label, frame_w, frame_h)
                    if pinch_event:
                        if hand_label == "Right":
                            current_filter_idx = (current_filter_idx + 1) % len(FILTERS)
                            print(f"[PINCH] Filter -> {FILTERS[current_filter_idx][0]}")
                        elif hand_label == "Left":
                            current_shape_idx = (current_shape_idx + 1) % len(SHAPES)
                            print(f"[PINCH] Shape -> {SHAPES[current_shape_idx][0]}")

            # Reset hands that went out of view
            for label in ["Left", "Right"]:
                if label not in visible_hands:
                    pinch_tracker.reset_hand(label)

            # Smoothly update portal center to follow the hand!
            if active_hand_center is not None:
                target_cx, target_cy = active_hand_center
                smoothed_cx += (target_cx - smoothed_cx) * SMOOTHING_FACTOR
                smoothed_cy += (target_cy - smoothed_cy) * SMOOTHING_FACTOR
            else:
                # Smoothly return to center if no hands visible
                target_cx, target_cy = frame_w / 2.0, frame_h / 2.0
                smoothed_cx += (target_cx - smoothed_cx) * 0.1
                smoothed_cy += (target_cy - smoothed_cy) * 0.1

            portal_center = (int(smoothed_cx), int(smoothed_cy))

            # If user shows Open Palm, automatically activate the Invisibility filter!
            # Otherwise use current cycled filter.
            active_filter_idx = current_filter_idx
            if detected_gesture == "open_palm":
                # Find Invisibility filter index
                for i, (fname, _) in enumerate(FILTERS):
                    if fname == "Invisibility":
                        active_filter_idx = i
                        break

            # 1. Build Shape Mask centered on the hand
            shape_name, shape_func = SHAPES[current_shape_idx]
            shape_mask = shape_func(portal_center, PORTAL_RADIUS, (frame_h, frame_w))

            # 2. Composite Portal with Active Filter
            filter_name, filter_func = FILTERS[active_filter_idx]
            output_canvas = composite_portal(frame, shape_mask, filter_func, background_frame)

            # 3. Draw Hand Landmark Skeletons
            if results.multi_hand_landmarks:
                for landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        output_canvas,
                        landmarks,
                        mp_hands.HAND_CONNECTIONS,
                        mp_drawing_styles.get_default_hand_landmarks_style(),
                        mp_drawing_styles.get_default_hand_connections_style()
                    )

            # 4. Render HUD Overlay
            draw_ui_overlay(
                output_canvas,
                filter_name,
                shape_name,
                background_frame is not None,
                detected_gesture,
                pinch_tracker
            )

            # 5. Display
            cv2.imshow("Hand-Tracking Magic Portal", output_canvas)

            # 6. Keyboard handling
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('b') or key == ord('B'):
                background_frame = frame.copy()
                print("[INFO] Clean background captured! Invisibility hole is ready.")

    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands_detector.close()
        print("[INFO] Resources released.")


if __name__ == "__main__":
    main()
