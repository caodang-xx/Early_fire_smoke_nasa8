"""Public, synthetic-only demonstration. No user uploads or history access."""
from tempfile import TemporaryDirectory

import cv2
import streamlit as st

from run_benchmark import (
    FireColorSegmenter, FireSmokeFusionEngine, SmokeWaveletDetector,
    TemporalFFTFlickerAnalyzer, VideoPreprocessor, generate_benchmark_scenario_stream,
)

st.set_page_config(page_title="NASA #8 | Khói và lửa", page_icon="🔥")
st.title("Phát hiện khói và lửa qua camera")
st.caption("NASA #8 · Demo nghiên cứu với cảnh mô phỏng ở 30 FPS. Không dùng làm thiết bị báo cháy.")
choices = {"Lửa bập bùng": "normal_1g_fire", "Khói lan rộng": "spreading_smoke",
           "Áo đỏ và đèn nhấp nháy": "hard_negative", "Lửa trong vi trọng lực": "nasa_microgravity"}
mode = choices[st.selectbox("Chọn cảnh", list(choices))]
st.write("Khung đỏ đánh dấu vùng lửa, khung xanh đánh dấu khói. Hệ thống tích lũy bằng chứng qua nhiều khung hình trước khi báo động.")
if st.button("Chạy mô phỏng", type="primary"):
    stream, _, _ = generate_benchmark_scenario_stream(mode, total_frames=150, fps=30)
    pre = VideoPreprocessor()
    color = FireColorSegmenter()
    fft = TemporalFFTFlickerAnalyzer(nasa_microgravity_mode=mode == "nasa_microgravity")
    smoke = SmokeWaveletDetector()
    view, status = st.empty(), st.empty()
    first = None
    with TemporaryDirectory() as folder:
        fusion = FireSmokeFusionEngine(snapshot_dir=folder)
        for i, bgr, _ in stream:
            frame = pre.process(bgr, frame_idx=i)
            regions = color.segment(frame).candidate_rois
            tracks = fft.update(regions, fps=30)
            haze = smoke.detect(frame, candidate_rois=regions)
            d = fusion.process_frame(frame.bgr, i, regions, tracks, haze, fps=30)
            if d.is_new_alarm and first is None:
                first = (i - 1) / 30
            if i % 4 == 0 or i == 150 or d.is_new_alarm:
                canvas = frame.bgr.copy()
                for track in d.active_fire_rois:
                    x, y, w, h = track.bbox
                    cv2.rectangle(canvas, (x,y), (x+w,y+h), (30,30,240), 2)
                for box in d.active_smoke_rois:
                    cv2.rectangle(canvas, (box.x,box.y), (box.x+box.w,box.y+box.h), (220,170,0), 2)
                view.image(canvas, channels="BGR", use_container_width=True)
                status.write(f"Frame {i}/150 · {d.state.value} · Lửa {d.fire_score:.2f} · Khói {d.smoke_score:.2f}")
    st.info("Không có báo động trong đoạn mô phỏng." if first is None else f"Báo động đầu tiên tại giây {first:.2f} của clip.")
