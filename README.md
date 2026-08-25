# 🖐️ Hand-Tracking Magic Portal

A real-time Computer Vision application using **OpenCV** and **MediaPipe Hands** where a dynamic geometric portal (Circle, Star, Heart, etc.) **follows your hand across the screen in real time**.

Inside the moving portal, dynamic visual filters are rendered strictly inside the portal mask, while the rest of the camera frame stays normal.

---

## 🌟 Key Updates & Features

1. **Real-Time Hand-Following Portal**:
   - The portal dynamically follows your hand/palm center wherever you move on the screen with smooth exponential lerp smoothing.
   - If no hand is detected, it returns smoothly to the center of the frame.

2. **Open Palm -> Invisibility Cloak**:
   - Step out of the frame and press **`B`** to capture a clean background.
   - When you re-enter and show an **Open Palm (5 fingers)**, the portal cuts a hole right through your hand and body, revealing the room's background behind you!

3. **16 Rich Visual Filters**:
   - 🫥 **Invisibility**: Background revealing hole.
   - 🔥 **Thermal Vision**: JET infrared heat map.
   - 🌋 **Fire Glow**: Autumn high-contrast fiery glow.
   - ⚡ **Cyberpunk Matrix**: Electric neon edges + digital grid lines.
   - 👾 **Pixelation**: 8-bit retro block effect.
   - 🌀 **Swirl Warp**: Non-linear radial vortex distortion.
   - 🎨 **Cartoon Pop-Art**: Bilateral smoothing + comic ink sketch lines.
   - 💡 **Neon Edges**: Cyan-blue Canny edge detection.
   - 🌈 **Rainbow Aura**: Dynamic psychedelic HSV color cycle.
   - 📜 **Vintage Sepia**: Warm retro film tone.
   - ✏️ **Pencil Sketch**: Inverted color-dodge sketch rendering.
   - 🩻 **X-Ray Scanner**: Skeletal cool cyan inversion.
   - 🪞 **Kaleidoscope**: 4-way mirrored radial symmetry.
   - 📺 **Glitch / VHS**: RGB plane shifts, CRT scanlines & tear lines.
   - 🥽 **Night Vision**: Green amplification, grain noise & vignette.
   - 🎬 **Grayscale & Negative**: Classic monochrome and inverted color.

4. **Pinch-Controlled Shape & Filter Cycling**:
   - 🤏 **RIGHT Hand Pinch** (Thumb + Index): Cycles through all 16 filters.
   - 🤏 **LEFT Hand Pinch** (Thumb + Index): Cycles through 6 shapes (Circle, Square, Star, Heart, Triangle, Hexagon).
   - Normalized distance tracking with **0.40s debounce cooldown**.

---

## ⌨️ Controls

| Control | Action |
| :--- | :--- |
| **`B`** | **Capture Clean Background** (Step out of view first) |
| **`Q`** or **`ESC`** | **Quit Application** |
| ✋ **Open Palm Gesture** | **Instant Invisibility Cloak** (reveal background behind you) |
| 🤏 **Right Hand Pinch** | **Cycle to Next Filter** |
| 🤏 **Left Hand Pinch** | **Cycle to Next Shape** |

---

## 🚀 How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the application
python main.py
```
