"""Real-time hand gesture recognition with a small slideshow as demo application.

    python app.py                       # uses models/final_model.joblib
    python app.py --images my_photos/   # slideshow of your own images

Keys: b = (re)capture the empty-ROI background, q = quit.
Use the same segmentation parameters as during data collection.

Gesture -> command:
    fist -> pause, one_finger -> select, two_fingers -> next,
    open_hand -> play (autoplay), thumbs_up -> validate
"""
import argparse
import glob
import os
import time
from collections import Counter, deque

import cv2
import joblib
import numpy as np

from features import extract_features
from preprocessing import (FONT, HandSegmenter, add_segmentation_args,
                           draw_contour_on_roi, extract_roi, get_roi_box,
                           open_camera, params_from_args, read_frame)

COMMAND_NAMES = {
    "fist": "PAUSE",
    "one_finger": "SELECT",
    "two_fingers": "NEXT",
    "open_hand": "PLAY",
    "thumbs_up": "VALIDATE",
}
SLIDE_W, SLIDE_H = 480, 320


class Stabilizer:
    """Majority vote over the last `size` predictions (>= `min_votes` must agree)."""

    def __init__(self, size=5, min_votes=3):
        self.history = deque(maxlen=size)
        self.min_votes = min_votes

    def reset(self):
        self.history.clear()

    def update(self, prediction):
        self.history.append(prediction)
        if len(self.history) < self.history.maxlen:
            return None                       # wait for a full history
        label, votes = Counter(self.history).most_common(1)[0]
        return label if votes >= self.min_votes else None


class Viewer:
    """Tiny slideshow driven by the recognized gestures."""

    def __init__(self, image_dir=None, autoplay_seconds=2.0):
        self.slides = self._load_slides(image_dir)
        self.index = 0
        self.playing = False
        self.selected, self.validated = set(), set()
        self.last_command = "-"
        self.autoplay_seconds = autoplay_seconds
        self.last_advance = time.time()

    @staticmethod
    def _load_slides(image_dir):
        slides = []
        if image_dir:
            paths = sorted(p for ext in ("*.jpg", "*.jpeg", "*.png")
                           for p in glob.glob(os.path.join(image_dir, ext)))
            for p in paths:
                img = cv2.imread(p)
                if img is None:
                    continue
                scale = min(SLIDE_W / img.shape[1], SLIDE_H / img.shape[0])
                img = cv2.resize(img, None, fx=scale, fy=scale)
                canvas = np.zeros((SLIDE_H, SLIDE_W, 3), np.uint8)
                y, x = (SLIDE_H - img.shape[0]) // 2, (SLIDE_W - img.shape[1]) // 2
                canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
                slides.append(canvas)
        if not slides:                         # placeholder slides
            colors = [(120, 60, 60), (60, 120, 60), (60, 60, 120), (120, 120, 60), (60, 120, 120)]
            for i, c in enumerate(colors):
                canvas = np.full((SLIDE_H, SLIDE_W, 3), c, np.uint8)
                cv2.putText(canvas, f"Slide {i + 1}", (150, 180), FONT, 1.6, (255, 255, 255), 3)
                slides.append(canvas)
        return slides

    def _advance(self):
        self.index = (self.index + 1) % len(self.slides)
        self.last_advance = time.time()

    def apply(self, gesture):
        """Execute the command bound to `gesture`."""
        self.last_command = COMMAND_NAMES[gesture]
        if gesture == "fist":
            self.playing = False
        elif gesture == "one_finger":
            self.selected ^= {self.index}
        elif gesture == "two_fingers":
            self._advance()
        elif gesture == "open_hand":
            self.playing = True
            self.last_advance = time.time()
        elif gesture == "thumbs_up":
            self.validated.add(self.index)

    def tick(self):
        if self.playing and time.time() - self.last_advance >= self.autoplay_seconds:
            self._advance()

    def render(self):
        canvas = self.slides[self.index].copy()
        if self.index in self.selected:
            cv2.rectangle(canvas, (0, 0), (SLIDE_W - 1, SLIDE_H - 1), (0, 255, 255), 6)
        if self.index in self.validated:
            cv2.putText(canvas, "VALIDATED", (10, 40), FONT, 1.0, (0, 255, 0), 3)
        bar = np.zeros((40, SLIDE_W, 3), np.uint8)
        status = (f"{'PLAY' if self.playing else 'PAUSE'} | {self.index + 1}/{len(self.slides)} "
                  f"| last: {self.last_command}")
        cv2.putText(bar, status, (10, 27), FONT, 0.6, (255, 255, 255), 1)
        return np.vstack([canvas, bar])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.join("models", "final_model.joblib"))
    ap.add_argument("--images", default=None, help="folder of images for the slideshow")
    add_segmentation_args(ap)
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    model, feature_type = bundle["model"], bundle["feature_type"]
    print(f"Model {bundle['name']} ({feature_type} + {bundle['classifier']})")

    seg = HandSegmenter(**params_from_args(args))
    stabilizer = Stabilizer(size=5, min_votes=3)
    viewer = Viewer(args.images)
    cap = open_camera(args.camera, lock_exposure=args.lock_exposure)
    last_confirmed = None                      # command re-armed when the hand disappears
    fps, t_prev = 0.0, time.time()

    try:
        while True:
            frame = read_frame(cap)
            if frame is None:
                print("Frame acquisition failed")
                break
            box = get_roi_box(frame.shape)
            roi = extract_roi(frame, box)

            label_text, color, res = "Calibrate: press b (empty ROI)", (0, 0, 255), None
            if seg.calibrated:
                res = seg.segment(roi)
                if not res["hand_present"]:
                    stabilizer.reset()
                    last_confirmed = None      # re-arm commands
                    label_text, color = "Aucune main", (200, 200, 200)
                else:
                    features = extract_features(res["normalized"], feature_type)
                    prediction = model.predict(features.reshape(1, -1))[0]
                    confirmed = stabilizer.update(prediction)
                    if confirmed is None:
                        label_text, color = f"... ({prediction})", (0, 255, 255)
                    else:
                        label_text, color = f"Geste: {confirmed}", (0, 255, 0)
                        if confirmed != last_confirmed:      # fire once per new gesture
                            viewer.apply(confirmed)
                            last_confirmed = confirmed
            viewer.tick()

            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
            t_prev = now

            display = frame.copy()
            x1, y1, x2, y2 = box
            cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)
            cv2.putText(display, label_text, (10, 28), FONT, 0.8, color, 2)
            cv2.putText(display, f"FPS: {fps:.1f}", (10, 58), FONT, 0.6, (255, 255, 0), 2)
            cv2.imshow("Webcam", display)
            if res is not None:
                cv2.imshow("ROI + contour", draw_contour_on_roi(res))
                cv2.imshow("Masque", res["mask_clean"])
                if res["normalized"] is not None:
                    cv2.imshow("Silhouette", cv2.resize(res["normalized"], (192, 192),
                                                         interpolation=cv2.INTER_NEAREST))
            cv2.imshow("Viewer", viewer.render())

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                seg.calibrate(roi)
                stabilizer.reset()
                last_confirmed = None
                print("Background captured")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
