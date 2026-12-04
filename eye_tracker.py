"""
Core logic for Project 8: Eye Tracking using Hough Circles.

Pipeline for every frame:
  1. Locate the eye region(s)
       - "face" mode: Haar cascade finds the face, then the eyes inside its upper half
       - "closeup" mode: the whole frame is treated as one eye region
  2. Preprocess the eye region: grayscale -> (optional CLAHE contrast) -> blur
  3. Hough Circle Transform on the eye region to find iris/pupil candidates
  4. Keep the darkest candidate (the iris/pupil is the darkest round thing in the eye)
  5. Track across frames: reuse eye boxes briefly when detection drops out and
     smooth the circle position with an exponential moving average
"""
from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

import cv2
import numpy as np


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    mode: str = "face"            # "face" or "closeup"
    blur: str = "median"          # "median" or "gaussian"
    blur_ksize: int = 5           # odd kernel size
    use_clahe: bool = True        # local contrast boost before blurring
    dp: float = 1.0               # inverse accumulator resolution
    param1: int = 60              # upper Canny threshold used inside HoughCircles
    param2: int = 25              # accumulator threshold (lower = more circles)
    min_r_frac: float = 0.10      # min radius as a fraction of eye-region width
    max_r_frac: float = 0.35      # max radius as a fraction of eye-region width
    min_dist_frac: float = 0.15   # min distance between circle centres (fraction of width)
    smoothing: float = 0.3        # weight on previous position (0 = no smoothing)
    hold_frames: int = 8          # frames to keep using the last eye box after a miss
    max_width: int = 960          # frames wider than this are downscaled for speed


# --------------------------------------------------------------------------- #
# Haar cascades (ship with opencv-python 4.x)
# --------------------------------------------------------------------------- #
def _load_cascade(name: str):
    base = getattr(getattr(cv2, "data", None), "haarcascades", "") or ""
    path = os.path.join(base, name)
    if not os.path.exists(path):
        return None
    c = cv2.CascadeClassifier(path)
    return None if c.empty() else c


FACE_CASCADE = _load_cascade("haarcascade_frontalface_default.xml")
EYE_CASCADE = _load_cascade("haarcascade_eye.xml")


def cascades_available() -> bool:
    return FACE_CASCADE is not None and EYE_CASCADE is not None


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #
def resize_even(frame: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    """Downscale to max_width (if needed) and force even dimensions for H.264."""
    h, w = frame.shape[:2]
    scale = min(1.0, max_width / float(w)) if max_width else 1.0
    nw, nh = int(w * scale) & ~1, int(h * scale) & ~1
    if (nw, nh) != (w, h):
        frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        scale = nw / float(w)
    return frame, scale


def preprocess(gray_roi: np.ndarray, p: Params) -> np.ndarray:
    """Grayscale ROI -> optional CLAHE -> median/Gaussian blur."""
    g = gray_roi
    if p.use_clahe:
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(g)
    k = max(1, int(p.blur_ksize)) | 1  # must be odd
    if p.blur == "median":
        g = cv2.medianBlur(g, k)
    else:
        g = cv2.GaussianBlur(g, (k, k), 0)
    return g


def find_iris(roi: np.ndarray, p: Params):
    """Run HoughCircles on a preprocessed eye ROI and return the darkest circle (x, y, r)."""
    h, w = roi.shape[:2]
    min_r = max(3, int(p.min_r_frac * w))
    max_r = max(min_r + 2, int(p.max_r_frac * w))
    circles = None
    # Try the chosen accumulator threshold first; if nothing is found, retry once
    # with a looser one so a slightly blurred/half-closed eye is not lost.
    for thr in (int(p.param2), max(5, int(p.param2 * 0.6))):
        circles = cv2.HoughCircles(
            roi,
            cv2.HOUGH_GRADIENT,
            dp=float(p.dp),
            minDist=max(1.0, p.min_dist_frac * w),
            param1=int(p.param1),
            param2=thr,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is not None:
            break
    if circles is None:
        return None, 0

    # Score each candidate: the iris/pupil is DARK inside and has a BRIGHTER ring
    # (sclera/skin) just outside it. Lower score = better.
    best, best_score = None, None
    candidates = circles[0][:15]
    for cx, cy, r in candidates:
        c = (int(round(cx)), int(round(cy)))
        inner = np.zeros_like(roi)
        cv2.circle(inner, c, max(1, int(r * 0.8)), 255, -1)
        ring = np.zeros_like(roi)
        cv2.circle(ring, c, int(r * 1.35) + 1, 255, -1)
        cv2.circle(ring, c, int(r * 1.05), 0, -1)
        if cv2.countNonZero(inner) == 0:
            continue
        inside = cv2.mean(roi, mask=inner)[0]
        outside = cv2.mean(roi, mask=ring)[0] if cv2.countNonZero(ring) else inside
        score = inside - 0.5 * (outside - inside)
        if best_score is None or score < best_score:
            best, best_score = (float(cx), float(cy), float(r)), score
    return best, len(candidates)


# --------------------------------------------------------------------------- #
# Tracker
# --------------------------------------------------------------------------- #
COLORS = [(0, 220, 0), (255, 170, 0)]  # BGR: eye 1 green, eye 2 blue-ish


class EyeTracker:
    def __init__(self, params: Params):
        self.p = params
        if self.p.mode == "face" and not cascades_available():
            self.p.mode = "closeup"
        self.n_slots = 2 if self.p.mode == "face" else 1
        self.last_box = [None] * self.n_slots
        self.miss = [0] * self.n_slots
        self.smooth = [None] * self.n_slots

    # ---- step 1: eye localisation ------------------------------------------
    def _detect_eye_boxes(self, gray):
        if self.p.mode == "closeup":
            h, w = gray.shape
            return None, [(0, 0, w, h)]

        g = cv2.equalizeHist(gray)
        faces = FACE_CASCADE.detectMultiScale(g, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces):
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            upper = g[fy: fy + int(fh * 0.6), fx: fx + fw]
            min_eye = max(12, fw // 10)
            eyes = EYE_CASCADE.detectMultiScale(upper, 1.1, 6, minSize=(min_eye, min_eye))
            offset = (fx, fy)
            face = (fx, fy, fw, fh)
        else:  # no face found: look for eyes on the whole frame (stricter)
            eyes = EYE_CASCADE.detectMultiScale(g, 1.1, 10, minSize=(24, 24))
            offset = (0, 0)
            face = None

        chosen = []
        for ex, ey, ew, eh in sorted(eyes, key=lambda e: e[2] * e[3], reverse=True):
            cx = ex + ew / 2
            if all(abs(cx - (c[0] + c[2] / 2)) > ew * 0.6 for c in chosen):
                chosen.append((ex, ey, ew, eh))
            if len(chosen) == 2:
                break
        boxes = [(offset[0] + ex, offset[1] + ey, ew, eh) for ex, ey, ew, eh in chosen]
        return face, sorted(boxes, key=lambda b: b[0])

    def _assign_slots(self, boxes):
        """Match detected boxes to the two eye slots, keeping identities stable."""
        assigned = [None] * self.n_slots
        if self.n_slots == 1:
            assigned[0] = boxes[0] if boxes else None
            return assigned
        if len(boxes) == 2:
            return [boxes[0], boxes[1]]
        if len(boxes) == 1:
            b = boxes[0]
            bc = np.array([b[0] + b[2] / 2, b[1] + b[3] / 2])
            dists = []
            for s in range(2):
                lb = self.last_box[s]
                if lb is None:
                    dists.append(np.inf)
                else:
                    dists.append(np.linalg.norm(bc - [lb[0] + lb[2] / 2, lb[1] + lb[3] / 2]))
            s = int(np.argmin(dists)) if np.isfinite(min(dists)) else 0
            assigned[s] = b
        return assigned

    # ---- full per-frame step -----------------------------------------------
    def process(self, frame: np.ndarray, frame_idx: int = 0, debug: bool = False):
        p = self.p
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        out = frame.copy()

        face, boxes = self._detect_eye_boxes(gray)
        assigned = self._assign_slots(boxes)
        if face is not None:
            fx, fy, fw, fh = face
            cv2.rectangle(out, (fx, fy), (fx + fw, fy + fh), (200, 200, 200), 1)

        records, debug_rois = [], []
        for s in range(self.n_slots):
            box = assigned[s]
            if box is not None:
                self.last_box[s], self.miss[s] = box, 0
            else:
                self.miss[s] += 1
                if self.last_box[s] is not None and self.miss[s] <= p.hold_frames:
                    box = self.last_box[s]  # keep tracking in the last known region
                else:
                    self.last_box[s], self.smooth[s] = None, None

            rec = {"eye": s + 1, "detected": False, "x": np.nan, "y": np.nan, "r": np.nan,
                   "candidates": 0, "eye_found": box is not None}
            if box is None:
                records.append(rec)
                continue

            x, y, w, h = box
            # In face mode, trim the top of the Haar box (eyebrow) before searching
            top = int(h * 0.15) if p.mode == "face" else 0
            roi_gray = gray[y + top: y + h, x: x + w]
            if roi_gray.size == 0:
                records.append(rec)
                continue

            # ---- steps 2-4: preprocess + Hough --------------------------------
            roi = preprocess(roi_gray, p)
            circle, n_cand = find_iris(roi, p)
            rec["candidates"] = n_cand

            if p.mode == "face":
                cv2.rectangle(out, (x, y), (x + w, y + h), COLORS[s], 1)

            if circle is not None:
                cx, cy, r = circle[0] + x, circle[1] + y + top, circle[2]
                # ---- step 5: temporal smoothing --------------------------------
                prev = self.smooth[s]
                if prev is not None and np.hypot(cx - prev[0], cy - prev[1]) < 0.5 * w:
                    a = p.smoothing
                    cx, cy, r = (a * prev[0] + (1 - a) * cx,
                                 a * prev[1] + (1 - a) * cy,
                                 a * prev[2] + (1 - a) * r)
                self.smooth[s] = (cx, cy, r)
                rec.update(detected=True, x=cx, y=cy, r=r)
            elif self.smooth[s] is not None and self.miss[s] == 0:
                # eye found but no circle this frame: show last position faded
                cx, cy, r = self.smooth[s]
                cv2.circle(out, (int(cx), int(cy)), int(r), (0, 0, 255), 1)

            if rec["detected"]:
                c, rr = (int(round(rec["x"])), int(round(rec["y"]))), int(round(rec["r"]))
                cv2.circle(out, c, rr, COLORS[s], 2)
                cv2.circle(out, c, 2, (0, 0, 255), 3)
                cv2.putText(out, f"Eye {s + 1}", (c[0] - rr, c[1] - rr - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS[s], 1, cv2.LINE_AA)

            if debug:
                edges = cv2.Canny(roi, max(1, p.param1 // 2), p.param1)
                vis = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
                if circle is not None:
                    cv2.circle(vis, (int(circle[0]), int(circle[1])), int(circle[2]), (0, 220, 0), 1)
                debug_rois.append({"eye": s + 1, "preprocessed": vis, "edges": edges})
            records.append(rec)

        n_ok = sum(r["detected"] for r in records)
        label = f"frame {frame_idx}   iris found: {n_ok}/{self.n_slots}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (6, 6), (16 + tw, 16 + th), (30, 30, 30), -1)
        cv2.putText(out, label, (11, 11 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return out, records, debug_rois


# --------------------------------------------------------------------------- #
# Video helpers
# --------------------------------------------------------------------------- #
def video_info(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 25.0,
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    info["duration"] = info["frames"] / info["fps"] if info["fps"] else 0
    return info


def read_frame(path: str, index: int):
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def process_video(in_path, out_path, params: Params, frame_step=1, progress_cb=None, n_previews=6,
                  frame_cb=None):
    """Run the tracker over a whole video. Returns (rows, previews, out_fps).

    frame_cb(annotated_bgr, frame_idx), if given, is called for every processed frame
    so a UI can show the tracking live while it runs.
    """
    info = video_info(in_path)
    total = max(1, info["frames"])
    preview_at = set(np.linspace(0, total - 1, n_previews).astype(int) // frame_step * frame_step)

    cap = cv2.VideoCapture(in_path)
    tracker = EyeTracker(params)
    out_fps = max(1.0, info["fps"] / frame_step)
    writer, rows, previews = None, [], []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_step:
            idx += 1
            continue
        frame, scale = resize_even(frame, params.max_width)
        annotated, recs, _ = tracker.process(frame, idx)
        for r in recs:
            rows.append({
                "frame": idx,
                "time_s": round(idx / info["fps"], 3),
                "eye": r["eye"],
                "eye_found": r["eye_found"],
                "iris_detected": r["detected"],
                # coordinates reported in ORIGINAL video pixels
                "x": r["x"] / scale if r["detected"] else np.nan,
                "y": r["y"] / scale if r["detected"] else np.nan,
                "radius": r["r"] / scale if r["detected"] else np.nan,
                "hough_candidates": r["candidates"],
            })
        if writer is None:
            h, w = annotated.shape[:2]
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (w, h))
        writer.write(annotated)
        if frame_cb:
            frame_cb(annotated, idx)
        if idx in preview_at:
            previews.append((idx, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)))
        if progress_cb:
            progress_cb(min(1.0, (idx + 1) / total), idx)
        idx += 1
    cap.release()
    if writer is not None:
        writer.release()
    return rows, previews, out_fps


def find_ffmpeg():
    try:
        import imageio_ffmpeg  # bundled ffmpeg binary, works on Windows/macOS/Linux
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def to_browser_mp4(src: str, dst: str) -> bool:
    """Re-encode OpenCV's mp4v output to H.264 so browsers can play it."""
    ff = find_ffmpeg()
    if not ff:
        return False
    cmd = [ff, "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-preset", "veryfast",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst]
    try:
        subprocess.run(cmd, check=True, timeout=600)
        return os.path.exists(dst) and os.path.getsize(dst) > 0
    except Exception:
        return False
