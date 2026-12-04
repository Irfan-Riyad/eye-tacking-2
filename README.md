# Project 8: Real-time Eye Tracking using Hough Circles

Detects the eyes and tracks the iris/pupil **in real time** with the Hough Circle Transform,
from an uploaded video or a live webcam.

## Install

```bash
pip install -r requirements.txt
```

> If you also have `opencv-python-headless` installed, uninstall it first
> (`pip uninstall opencv-python-headless`), because two OpenCV packages conflict.

## Three ways to run it

### 1. Streamlit app: uploaded video, tracked live
```bash
streamlit run app.py
```
**📁 Video file** tab → upload → **Start real-time eye tracking**. The detection plays live
at the video's own speed. Afterwards you get the annotated video, iris x/y charts and a CSV.

### 2. Streamlit app: live webcam
Same app, **📷 Webcam** tab → **START** → allow camera access. Circles follow your eyes live,
and changes to the sidebar sliders apply immediately.

### 3. Standalone real-time window (no browser)
```bash
python live_webcam.py                  # webcam
python live_webcam.py --video my.mp4   # a video file in real time
python live_webcam.py --closeup        # close-up of one eye
```
This has trackbars for param1, param2, radius range and blur. Keys: `q` quit, `space` pause,
`s` screenshot. Use it if the browser webcam doesn't connect.

## How it works (per frame)

| Step | What happens | Code |
|---|---|---|
| 1. Locate eyes | Haar cascade finds the face, then the eyes in the upper 60% of the face. In *close-up* mode the whole frame is the eye. | `EyeTracker._detect_eye_boxes` |
| 2. Preprocess | Eye region → **grayscale** → optional CLAHE contrast boost → **median or Gaussian blur** | `preprocess()` |
| 3. Hough Circles | `cv2.HoughCircles(HOUGH_GRADIENT)` with the radius range set relative to the eye width. If nothing is found, it retries once with a looser threshold. | `find_iris()` |
| 4. Pick the iris | Each candidate circle is scored by how **dark inside** and how **bright just outside** it is (dark iris vs. white sclera) | `find_iris()` |
| 5. Track across frames | Eye identities are kept stable, the last eye region is reused for a few missed frames, and the circle position is smoothed (exponential moving average) | `EyeTracker.process()` |

The FPS counter in the corner of the video shows the live processing speed.

### Tuning tips

- **No circle found:** lower `param2`, or lower `param1` if the iris edge is faint.
- **Wrong circles (eyebrow, eyelid):** raise `param2`, narrow the radius range.
- **Jittery circle:** increase smoothing. **Circle lags behind fast eye movement:** decrease it.
- **Too slow:** lower the max processing width (640 or 480).
- **Face not detected:** face the camera in good light, about 40-60 cm away.

## Files

- `app.py`: Streamlit UI (video file + webcam)
- `live_webcam.py`: standalone real-time OpenCV window
- `eye_tracker.py`: detection and tracking logic shared by both
- `requirements.txt`
