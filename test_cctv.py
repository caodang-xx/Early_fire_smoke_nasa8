import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from src.evaluator import FireSmokeEvaluator, VideoGroundTruth
from src.fire_flicker_fft import TemporalFFTFlickerAnalyzer
from src.fusion_and_alert import AlertState, FireSmokeFusionEngine


class CCTVTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.engine = FireSmokeFusionEngine(snapshot_dir=tmp.name)
        self.evaluator = FireSmokeEvaluator(tmp.name)

    def test_missing_track_cannot_vote(self):
        stale = SimpleNamespace(disappeared_frames=1, last_fft=SimpleNamespace(is_flickering=True))
        for i in range(30):
            d = self.engine.update(i, tracked_fire_rois=[stale])
            self.assertFalse(d.fire_verified or d.active_fire_rois or d.is_new_alarm)

    def test_timestamp_and_fps(self):
        d = self.engine.update(30, fps=15, timestamp_sec=1.92)
        self.assertEqual(d.timestamp_sec, 1.92)
        self.assertEqual(self.engine.update(30, fps=15).timestamp_sec, 2.0)

    def test_duplicate_regions(self):
        c = SimpleNamespace(color_ratio=0.5, motion_ratio=0.0)
        single = self.engine.update(1, fire_candidates=[c]).fire_score
        self.assertAlmostEqual(single, self.engine.w_fire_color / 2)
        self.assertEqual(single, self.engine.update(2, fire_candidates=[c] * 4).fire_score)

    def test_frequency_band_is_subset(self):
        t = TemporalFFTFlickerAnalyzer(window_size=64, freq_high_hz=16)
        t.configure_fps(15)
        self.assertEqual(t.window_size, 64)
        t.configure_fps(60)
        self.assertEqual(t.window_size, 128)
        t.configure_fps(30)
        self.assertEqual(t.window_size, 64)
        for fps in (10, 15, 25, 30, 60):
            signal = 100 + 10 * np.sin(np.arange(64) * 2 * np.pi * 0.47)
            self.assertTrue(0 <= t.compute_fft_metrics(signal, fps).fer_score <= 1)

    def test_early_false_alarm_and_event_end(self):
        gt = VideoGroundTruth("clip", True, False, 3, 6, fps=10)
        pred = [(i, i in (1, 5, 7)) for i in range(1, 9)]
        m = self.evaluator.evaluate_uploaded_video("clip", pred, gt)
        self.assertEqual((m.true_positives, m.false_positives, m.false_negatives), (1, 2, 3))
        self.assertAlmostEqual(m.time_to_detect_sec, 0.2)
        with self.assertRaises(ValueError):
            self.evaluator.evaluate_uploaded_video("clip", pred[:2], gt)

    def test_negative_events_not_frames(self):
        gt = VideoGroundTruth("clip", False, False, fps=10)
        pred = list(enumerate([True, True, False, True], 1))
        m = self.evaluator.evaluate_uploaded_video("clip", pred, gt)
        self.assertEqual((m.false_alarm_count, m.false_positives), (2, 3))
        self.assertIsNone(m.time_to_detect_sec)

    def test_dropout_requires_active_alarm_region_and_recent_evidence(self):
        candidate = SimpleNamespace(color_ratio=0.5, motion_ratio=0.0)
        self.engine.current_state = AlertState.ALARM
        self.engine._last_verified_frame = 10
        for frame in range(11, 31):
            decision = self.engine.update(frame, fps=10, fire_candidates=[candidate])
            self.assertEqual(decision.state, AlertState.ALARM)
        self.assertNotEqual(self.engine.update(31, fps=10, fire_candidates=[candidate]).state, AlertState.ALARM)
        self.engine._last_verified_frame = 32
        self.assertNotEqual(self.engine.update(33, fire_candidates=[candidate]).state, AlertState.ALARM)
        self.engine.current_state = AlertState.ALARM
        self.assertNotEqual(self.engine.update(34).state, AlertState.ALARM)
        self.engine.reset()
        self.assertIsNone(self.engine._last_verified_frame)
