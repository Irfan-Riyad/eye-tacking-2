"""
Real-time eye tracking in an OpenCV window (no browser needed).

    python live_webcam.py                  # webcam 0
    python live_webcam.py --camera 1       # another webcam
    python live_webcam.py --video eye.mp4  # a video file, played in real time
    python live_webcam.py --closeup        # the video is a close-up of one eye

Keys:  q / Esc = quit    space = pause    s = save a screenshot
Trackbars let you tune the Hough parameters while it runs.
"""
import argparse
import time

import cv2

from eye_tracker import EyeTracker, Params, cascades_available, resize_even

WIN = "Eye Tracking - Hough Circles (q to quit)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--video", help="path to a video file (default: webcam)")
    ap.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    ap.add_argument("--closeup", action="store_true", help="video is a close-up of one eye")
    ap.add_argument("--width", type=int, default=640, help="processing width (default 640)")
    ap.add_argument("--no-mirror", action="store_true", help="don't mirror the webcam image")
    args = ap.parse_args()

    mode = "closeup" if args.closeup or not cascades_available() else "face"
    if mode == "closeup" and not args.closeup:
        print("Haar cascades not found (install opencv-python 4.x). Using close-up mode.")
    params = Params(mode=mode, max_width=args.width, param2=30 if mode == "closeup" else 20)
    tracker = EyeTracker(params)

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {'video ' + args.video if args.video else 'camera'}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    mirror = not args.video and not args.no_mirror

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    noop = lambda _v: None
    cv2.createTrackbar("param1 Canny", WIN, params.param1, 200, noop)
    cv2.createTrackbar("param2 accum", WIN, params.param2, 100, noop)
    cv2.createTrackbar("min r %", WIN, int(params.min_r_frac * 100), 60, noop)
    cv2.createTrackbar("max r %", WIN, int(params.max_r_frac * 100), 60, noop)
    cv2.createTrackbar("blur k", WIN, params.blur_ksize, 15, noop)

    n, fps, last, paused, out = 0, 0.0, time.perf_counter(), False, None
    while True:
        if not paused:
            t_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            frame, _ = resize_even(frame, params.max_width)

            # live parameter updates from the trackbars
            p = tracker.p
            p.param1 = max(1, cv2.getTrackbarPos("param1 Canny", WIN))
            p.param2 = max(1, cv2.getTrackbarPos("param2 accum", WIN))
            p.min_r_frac = max(1, cv2.getTrackbarPos("min r %", WIN)) / 100
            p.max_r_frac = max(p.min_r_frac * 100 + 1, cv2.getTrackbarPos("max r %", WIN)) / 100
            p.blur_ksize = max(1, cv2.getTrackbarPos("blur k", WIN)) | 1

            out, recs, _ = tracker.process(frame, n)
            n += 1
            now = time.perf_counter()
            inst = 1.0 / max(1e-6, now - last)
            fps = inst if not fps else 0.9 * fps + 0.1 * inst
            last = now
            cv2.putText(out, f"{fps:4.1f} FPS", (10, out.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(WIN, out)
            # play video files at their own speed, webcams as fast as frames arrive
            spent_ms = (time.perf_counter() - t_start) * 1000
            delay = max(1, int(1000 / src_fps - spent_ms)) if args.video else 1
        else:
            delay = 30

        key = cv2.waitKey(delay) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused
        if key == ord("s") and out is not None:
            name = f"eye_screenshot_{int(time.time())}.png"
            cv2.imwrite(name, out)
            print("saved", name)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
