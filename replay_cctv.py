"""Replay the same decoded frames with the checkout in the current directory."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2

sys.path.insert(0, str(Path.cwd()))
from app_demo import (
    AlertState, FireColorSegmenter, FireSmokeFusionEngine, SmokeWaveletDetector,
    TemporalFFTFlickerAnalyzer, VideoPreprocessor,
)


def replay(path, folder):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or not 0 < fps <= 120 or n <= 0:
        raise ValueError(f"Invalid clip or metadata: {path}")
    pre = VideoPreprocessor()
    color = FireColorSegmenter()
    fft = TemporalFFTFlickerAnalyzer(nasa_microgravity_mode=False)
    if hasattr(fft, "configure_fps"):
        fft.configure_fps(fps)
    smoke = SmokeWaveletDetector()
    fusion = FireSmokeFusionEngine(snapshot_dir=folder)
    alarms = []
    try:
        for i in range(1, n + 1):
            ok, raw = cap.read()
            if not ok:
                raise ValueError(f"Decode failure at {path}:{i}")
            p = pre.process_frame(raw, frame_idx=i)
            regions = color.segment_detailed(
                bgr=p.bgr, hsv=p.hsv, ycrcb=p.ycrcb, motion_mask=p.motion_mask
            ).candidates
            tracks = fft.update(regions, fps=fps)
            haze = smoke.detect(i_gray=p.gray, b_gray=p.background_gray, hsv=p.hsv,
                                motion_mask=p.motion_mask, candidate_rois=regions)
            d = fusion.process_frame(p.bgr, i, regions, tracks, haze, fps=fps)
            if d.state == AlertState.ALARM:
                alarms.append(i)
    finally:
        cap.release()
    return n, alarms


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pedestrians", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    clips = Path("data/uploaded_videos/1_co_chay_khoi")
    counts = dict(tp=0, fp=0, tn=0, fn=0)
    with TemporaryDirectory() as folder:
        for path, start, stop, expected in [
            (clips / "camera.mp4", 161, 765, 765),
            (clips / "khói.mp4", 41, 271, 323),
            (args.pedestrians, None, 795, 795),
        ]:
            n, alarms = replay(path, folder)
            if n != expected:
                raise ValueError(f"Unexpected length for {path}")
            active = set(alarms)
            for i in range(1, stop + 1):
                truth = start is not None and i >= start
                counts[("t" if (i in active) == truth else "f") + ("p" if i in active else "n")] += 1
            print(path.name, "first", next(iter(alarms), None), "alarm frames", len(alarms))
    print(json.dumps(counts))
