"""
Project 8 - Eye Tracking using Hough Circles (Streamlit app, real-time)

Run with:   streamlit run app.py
"""
import hashlib
import os
import tempfile
import threading
import time
from dataclasses import replace

import cv2
import pandas as pd
import streamlit as st

from eye_tracker import (
    EyeTracker, Params, cascades_available, process_video, read_frame,
    resize_even, to_browser_mp4, video_info,
)

try:  # live webcam support (optional dependency)
    import av
    from streamlit_webrtc import WebRtcMode, webrtc_streamer
    HAVE_WEBRTC = True
except ImportError:
    HAVE_WEBRTC = False

st.set_page_config(page_title="Eye Tracking - Hough Circles", page_icon="👁️", layout="wide")

st.title("👁️ Real-time Eye Tracking using Hough Circles")
st.caption(
    "Each frame: find the eyes → convert the eye region to grayscale → blur → "
    "**Hough Circle Transform** finds the iris/pupil → track it from frame to frame."
)

# --------------------------------------------------------------------------- #
# Sidebar: parameters (shared by the video and the webcam modes)
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("Settings")

    have_cascades = cascades_available()
    mode_label = st.radio(
        "Video type",
        ["Face video (auto-detect eyes)", "Close-up of one eye"],
        index=0 if have_cascades else 1,
        disabled=not have_cascades,
        help="Face video: a Haar cascade finds the face and eyes first. "
             "Close-up: the whole frame is treated as the eye region.",
    )
    if not have_cascades:
        st.warning("Haar cascade files not found in this OpenCV install "
                   "(install `opencv-python<5`). Using close-up mode.")
    mode = "face" if mode_label.startswith("Face") else "closeup"

    st.subheader("1 · Preprocessing")
    use_clahe = st.checkbox("Contrast boost (CLAHE)", True,
                            help="Makes the dark iris stand out from the white sclera.")
    blur = st.selectbox("Blur type", ["median", "gaussian"],
                        help="Median blur removes eyelash/specular noise while keeping edges.")
    blur_ksize = st.slider("Blur kernel size", 1, 15, 5, step=2)

    st.subheader("2 · Hough Circle Transform")
    dp = st.slider("dp (accumulator resolution)", 1.0, 3.0, 1.0, 0.1,
                   help="1 = same resolution as the image. Higher is coarser and more tolerant.")
    param1 = st.slider("param1 (Canny upper threshold)", 10, 200, 60,
                       help="Edge strength needed. Lower it if the iris edge is faint.")
    param2 = st.slider("param2 (accumulator threshold)", 5, 100, 30 if mode == "closeup" else 20,
                       help="Lower = more (possibly false) circles. Higher = stricter. "
                            "If nothing is found, the app retries once at 60% of this value.")
    r_min, r_max = st.slider("Radius range (% of eye-region width)", 2, 60, (10, 35))
    min_dist = st.slider("Min distance between centres (% of width)", 5, 100, 15,
                         help="Keep this small so the true iris is not suppressed by a "
                              "stronger wrong circle nearby.")

    st.subheader("3 · Tracking")
    smoothing = st.slider("Smoothing", 0.0, 0.95, 0.3, 0.05,
                          help="How much of the previous position to keep (0 = raw detections).")
    hold_frames = st.slider("Hold eye region for N missed frames", 0, 30, 8)
    max_width = st.select_slider("Max processing width (px)", [480, 640, 800, 960, 1280, 1920], 640,
                                 help="Smaller = faster. 640 is a good real-time setting.")

params = Params(
    mode=mode, blur=blur, blur_ksize=blur_ksize, use_clahe=use_clahe,
    dp=dp, param1=param1, param2=param2,
    min_r_frac=r_min / 100, max_r_frac=r_max / 100, min_dist_frac=min_dist / 100,
    smoothing=smoothing, hold_frames=hold_frames, max_width=max_width,
)


def draw_fps(img, fps):
    label = f"{fps:4.1f} FPS"
    h = img.shape[0]
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(img, (6, h - th - 16), (16 + tw, h - 6), (30, 30, 30), -1)
    cv2.putText(img, label, (11, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 255), 1, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------- #
# Mode 1: uploaded video, tracked live
# --------------------------------------------------------------------------- #
def video_tab():
    uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv", "webm", "m4v"])
    if uploaded is None:
        st.info("Upload a video to start. Tips: good lighting, the face looking roughly at the "
                "camera, and the eyes at least ~40 px wide work best.")
        return

    data = uploaded.getvalue()
    file_key = hashlib.md5(data).hexdigest()
    if st.session_state.get("file_key") != file_key:
        tmp_dir = tempfile.mkdtemp(prefix="eyetrack_")
        in_path = os.path.join(tmp_dir, "input" + os.path.splitext(uploaded.name)[1].lower())
        with open(in_path, "wb") as f:
            f.write(data)
        st.session_state.update(file_key=file_key, tmp_dir=tmp_dir, in_path=in_path, result=None)

    in_path = st.session_state["in_path"]
    info = video_info(in_path)
    if info["frames"] <= 0 or info["width"] <= 0:
        st.error("OpenCV could not read this video. Try converting it to .mp4 (H.264).")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Resolution", f'{info["width"]}×{info["height"]}')
    c2.metric("FPS", f'{info["fps"]:.1f}')
    c3.metric("Frames", f'{info["frames"]}')
    c4.metric("Duration", f'{info["duration"]:.1f} s')

    sub_track, sub_tune = st.tabs(["▶️ Real-time tracking", "🔧 Tune on one frame"])

    # ---- live tracking ------------------------------------------------------
    with sub_track:
        o1, o2 = st.columns(2)
        realtime = o1.checkbox("Play at the video's real speed", True,
                               help="Off = process as fast as your computer can.")
        frame_step = o2.number_input("Process every Nth frame", 1, 10, 1,
                                     help="Raise this if tracking can't keep up with real time.")

        if st.button("▶️ Start real-time eye tracking", type="primary"):
            tmp_dir = st.session_state["tmp_dir"]
            raw_path = os.path.join(tmp_dir, "tracked_raw.mp4")
            web_path = os.path.join(tmp_dir, "tracked.mp4")

            live_view = st.empty()
            status = st.empty()
            t0 = time.perf_counter()
            state = {"last": t0, "fps": 0.0}

            def on_frame(img, i):
                now = time.perf_counter()
                dt = now - state["last"]
                state["last"] = now
                if dt > 0:
                    inst = 1.0 / dt
                    state["fps"] = inst if not state["fps"] else 0.9 * state["fps"] + 0.1 * inst
                if realtime:  # wait so the video plays at its own speed
                    wait = (t0 + i / info["fps"]) - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                shown = draw_fps(img.copy(), state["fps"])
                live_view.image(cv2.cvtColor(shown, cv2.COLOR_BGR2RGB), output_format="JPEG",
                                caption="Live tracking")
                status.caption(f"Frame {i + 1}/{info['frames']} · {i / info['fps']:.1f}s")

            rows, previews, _ = process_video(in_path, raw_path, params, int(frame_step),
                                              frame_cb=on_frame)
            status.caption("Finished. Encoding the annotated video...")
            playable = to_browser_mp4(raw_path, web_path)
            live_view.empty()
            status.empty()
            st.session_state["result"] = {
                "rows": rows, "previews": previews,
                "video": web_path if playable else raw_path, "playable": playable,
            }

        show_results(st.session_state.get("result"))

    # ---- single-frame tuning -------------------------------------------------
    with sub_tune:
        st.write("Pick a frame and adjust the sidebar settings until the iris is circled "
                 "correctly, then run real-time tracking.")
        idx = st.slider("Frame", 0, max(0, info["frames"] - 1),
                        min(info["frames"] - 1, info["frames"] // 3))
        frame = read_frame(in_path, idx)
        if frame is None:
            st.warning("Could not read that frame.")
            return
        frame, _ = resize_even(frame, params.max_width)
        tracker = EyeTracker(replace(params, smoothing=0.0))
        annotated, recs, rois = tracker.process(frame, idx, debug=True)

        left, right = st.columns([3, 2])
        left.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption="Detection on this frame")
        with right:
            if not rois:
                st.warning("No eye region found on this frame. Try another frame, or switch to "
                           "**Close-up of one eye** if the video is a close-up.")
            for d in rois:
                st.markdown(f"**Eye {d['eye']}**: what the Hough transform sees")
                a, b = st.columns(2)
                a.image(cv2.cvtColor(d["preprocessed"], cv2.COLOR_BGR2RGB),
                        caption="Grayscale + blur (green = chosen circle)")
                b.image(d["edges"], caption=f"Canny edges (param1={params.param1})")
            for r in recs:
                if r["detected"]:
                    st.success(f"Eye {r['eye']}: iris at ({r['x']:.0f}, {r['y']:.0f}), "
                               f"r = {r['r']:.0f}px ({r['candidates']} candidate circles)")
                elif r["eye_found"]:
                    st.error(f"Eye {r['eye']}: eye found but no circle. Lower param2, "
                             "adjust the radius range, or lower param1.")


def show_results(res):
    if not res:
        st.write("Press **Start real-time eye tracking** to watch the detection live. When it "
                 "finishes you get the annotated video, position charts and a CSV of iris "
                 "coordinates.")
        return
    df = pd.DataFrame(res["rows"])
    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Frames processed", df["frame"].nunique() if len(df) else 0)
    m2.metric("Eye region found", f'{100 * df["eye_found"].mean():.0f}%' if len(df) else "-")
    m3.metric("Iris detected", f'{100 * df["iris_detected"].mean():.0f}%' if len(df) else "-")
    m4.metric("Mean iris radius",
              f'{df["radius"].mean():.1f} px' if len(df) and df["radius"].notna().any() else "-")

    v, side = st.columns([3, 2])
    with v:
        with open(res["video"], "rb") as f:
            video_bytes = f.read()
        if res["playable"]:
            st.video(video_bytes)
        else:
            st.warning("ffmpeg not found, so the video can't play in the browser. "
                       "Download it below, or `pip install imageio-ffmpeg`.")
        st.download_button("⬇️ Download tracked video", video_bytes,
                           file_name="eye_tracking_output.mp4", mime="video/mp4")
        st.download_button("⬇️ Download tracking data (CSV)", df.to_csv(index=False).encode(),
                           file_name="eye_tracking_data.csv", mime="text/csv")
    with side:
        if len(df) and df["iris_detected"].any():
            det = df[df["iris_detected"]]
            st.markdown("**Iris position over time** (original video pixels)")
            st.caption("Horizontal (x)")
            st.line_chart(det.pivot_table(index="time_s", columns="eye", values="x")
                          .add_prefix("Eye "), height=180)
            st.caption("Vertical (y)")
            st.line_chart(det.pivot_table(index="time_s", columns="eye", values="y")
                          .add_prefix("Eye "), height=180)
        else:
            st.error("No iris detected. Use the **Tune on one frame** tab to adjust settings.")

    if res["previews"]:
        st.markdown("**Sample frames**")
        cols = st.columns(len(res["previews"]))
        for col, (i, img) in zip(cols, res["previews"]):
            col.image(img, caption=f"frame {i}")


# --------------------------------------------------------------------------- #
# Mode 2: live webcam
# --------------------------------------------------------------------------- #
class LiveEyeTracker:
    """Runs in streamlit-webrtc's worker thread; settings are pushed in from the UI thread."""

    def __init__(self):
        self.lock = threading.Lock()
        self.params, self.tracker = None, None
        self.mirror = True
        self.n, self.fps, self._last = 0, 0.0, None

    def configure(self, p: Params, mirror: bool):
        with self.lock:
            if p != self.params:
                self.params = replace(p)
                self.tracker = EyeTracker(replace(p))
            self.mirror = mirror

    def callback(self, frame):
        img = frame.to_ndarray(format="bgr24")
        with self.lock:
            if self.mirror:
                img = cv2.flip(img, 1)
            img, _ = resize_even(img, self.params.max_width)
            out, _, _ = self.tracker.process(img, self.n)
            self.n += 1
            now = time.perf_counter()
            if self._last is not None and now > self._last:
                inst = 1.0 / (now - self._last)
                self.fps = inst if not self.fps else 0.9 * self.fps + 0.1 * inst
            self._last = now
            fps = self.fps
        return av.VideoFrame.from_ndarray(draw_fps(out, fps), format="bgr24")


def webcam_tab():
    if not HAVE_WEBRTC:
        st.warning("Webcam mode needs one extra package:")
        st.code("pip install streamlit-webrtc av", language="bash")
        st.write("Or run the standalone real-time window instead: `python live_webcam.py`")
        return

    st.write("Press **START** and allow camera access. The iris is detected with Hough circles "
             "on every frame, live. Sidebar changes apply immediately.")
    mirror = st.checkbox("Mirror image", True)

    if "live_tracker" not in st.session_state:
        st.session_state["live_tracker"] = LiveEyeTracker()
    live = st.session_state["live_tracker"]
    live.configure(params, mirror)

    webrtc_streamer(
        key="eye-tracking-live",
        mode=WebRtcMode.SENDRECV,
        video_frame_callback=live.callback,
        media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}},
                                  "audio": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        async_processing=True,
    )
    st.caption("Tips: face the camera in good light, about 40-60 cm away. If the circle misses "
               "the iris, lower **param2** or adjust the **radius range**. The yellow number "
               "in the corner is the live processing speed.")


tab_video, tab_cam = st.tabs(["📁 Video file (real-time)", "📷 Webcam (live)"])
with tab_cam:
    webcam_tab()
with tab_video:
    video_tab()
