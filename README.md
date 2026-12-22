# Laser Eyes
Real-time eye tracking with laser-style gaze visualization using Python, OpenCV and MediaPipe.
Real-time gaze "lasers" drawn over eyes visible on your screen, in videos or images.
A transparent click-through overlay adds golden beams, face brackets and a tracker HUD.

## Features

- Face and eye landmarks with MediaPipe Face Landmarker
- Gaze estimate from iris position, eyelid blendshapes and head pose
- Smoothed beams that follow eye movement
- Lock counter when a gaze points at another face
- `F1` area selection: analyse only the part of the screen you choose
- Local processing: frames are not saved or uploaded

## Requirements

- 64-bit Python 3.12 (3.9 to 3.12 should work)
- Windows 10 2004+ or Windows 11 for the full effect
- macOS and Linux (X11): beams only, no HUD or eye glow

## Installation

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Usage

```powershell
.venv\Scripts\python laser_eyes.py
```

On macOS / Linux use `.venv/bin/python laser_eyes.py`.

Choose `1` to start, press `ESC` to return to the menu, choose `2` to exit.
The first start downloads the face model next to the script (internet required once).
Only the primary monitor is analysed.

While monitoring, press `F1` and drag a rectangle around the faces. Only that area
is analysed (beams may extend beyond it). Press `F1` again to change it. A single
click restores the full screen; `ESC` or right click cancels the selection.
On some keyboards use `Fn` + `F1`.

macOS: allow Screen Recording, Accessibility and Input Monitoring for your terminal.
Linux: use an X11 session with compositing; Qt may need `libxcb-cursor0`.

## Settings

Edit the constants at the top of `laser_eyes.py`.

| Name | Meaning |
|---|---|
| `LASER_COLOR` | Beam colour (RGB) |
| `SHOW_HUD` | Header, brackets and zoom panels |
| `MAX_BEAM` | Maximum beam length |
| `TRACK_FPS`, `RENDER_FPS` | Lower to reduce CPU use |
| `MAX_FACES` | Maximum tracked faces |
| `POSITION_FILTER` | (steadiness, responsiveness) of the beam origin |
| `GAZE_FILTER` | (steadiness, responsiveness) of the direction |
| `YAW_GAIN`, `PITCH_GAIN`, `LOOK_GAIN` | How strongly eye movement turns the beam |
| `VERTICAL_BIAS` | Correct beams that sit too high or low |

## Limitations

- Gaze direction is a visual estimate, not real eye tracking.
- Very small faces, full profiles and hidden eyes may not be detected.
- DRM-protected video is captured as black.
- On Windows the overlay is hidden from screen capture, so screen recorders will not show it.

## License

MIT, see [LICENSE](LICENSE). MediaPipe, Qt for Python, pynput and the face model have their own licences.
