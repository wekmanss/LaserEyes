# Laser Eyes

Real-time gaze "lasers" drawn over eyes visible on your screen, in videos or images.
A transparent click-through overlay adds golden beams, face brackets and a tracker HUD.

## Features

- Face and eye landmarks with MediaPipe Face Landmarker
- Gaze estimate from iris position, eyelid blendshapes and head pose
- Smoothed beams that follow eye movement
- Lock counter when a gaze points at another face
- `F1` area selection: draw a rectangle to analyse faces only inside the selected screen area
- `ESC` cancels the current area selection without applying it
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

### Select a scanning area

While monitoring, press `F1` to choose a custom scanning area. The screen will show
a selection overlay: click and drag to draw a rectangle around the part of the video
or screen where faces should be detected. After you confirm the rectangle, face
detection runs only inside that selected area; content outside it is ignored. The
laser overlay may still extend beyond the selected rectangle.

- Press `F1` again to choose a different area.
- Press `ESC` while selecting to cancel and keep the previous scanning area.
- Right-click while selecting also cancels.
- Click without drawing a rectangle to return to full-screen scanning.
- On some keyboards, use `Fn` + `F1`.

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

## Support

BTC - bc1qejzp0ljq44tmqgcqp97v3y3dpfr7sc69xdnezu

## License

MIT, see [LICENSE](LICENSE). MediaPipe, Qt for Python, pynput and the face model have their own licences.
