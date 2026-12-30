"""
Module 2: Temporal FFT Flame Flicker Verification & NASA #8 Microgravity Analysis
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Implements temporal frequency domain analysis to verify buoyancy-driven flame flicker:
1. Multi-ROI Centroid + Area-Consistent Tracker maintaining history buffer (W=64 frames).
2. Linear detrending + Hanning window + 1D Real FFT (rfft) to evaluate Flicker Energy Ratio (FER),
   Spectral Peak Concentration, and Peak Prominence in the buoyancy band [2 Hz, 10 Hz].
3. Rejects static/slow-moving false positives, track step-jumps, white-noise jitter, and
   rapidly translating rigid objects (red clothing, steady LED lights).
4. NASA #8 Microgravity Comparison Mode:
   - Contrasts 1g Earth flames (buoyancy convection vortex shedding at 2-10 Hz, low circularity)
   - with 0g Microgravity flames (molecular diffusion, quiescent spherical flame, flat FFT spectrum).
"""

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import yaml

from src.fire_color_segmenter import FireCandidateROI


@dataclass
class FFTMetrics:
    """Spectral analysis metrics for a single tracked ROI."""

    is_flickering: bool
    fer_score: float
    dominant_freq_hz: float
    signal_std_norm: float
    buffer_fill_ratio: float
    freqs: np.ndarray = field(default_factory=lambda: np.array([]))
    power_spectrum: np.ndarray = field(default_factory=lambda: np.array([]))
    peak_concentration: float = 0.0
    peak_prominence: float = 0.0


@dataclass
class NASAMicrogravityComparison:
    """Scientific comparison between 1g terrestrial buoyancy and 0g microgravity combustion."""

    is_earth_1g_flame: bool
    is_nasa_0g_flame: bool
    circularity: float
    fer_score: float
    dominant_freq_hz: float
    physics_explanation: str
    spectral_profile: Dict[str, float]


@dataclass
class TrackedFireROI:
    """State tracking for a continuous fire candidate ROI across frames."""

    track_id: int
    centroid: Tuple[float, float]
    bbox: Tuple[int, int, int, int]
    area: float
    mean_v: float
    circularity: float
    disappeared_frames: int = 0
    was_verified: bool = False
    consecutive_hits: int = 0
    signal_buffer: deque = field(default_factory=lambda: deque(maxlen=64))
    area_buffer: deque = field(default_factory=lambda: deque(maxlen=64))
    intensity_buffer: deque = field(default_factory=lambda: deque(maxlen=64))
    centroid_buffer: deque = field(default_factory=lambda: deque(maxlen=64))
    last_fft: Optional[FFTMetrics] = None
    nasa_comparison: Optional[NASAMicrogravityComparison] = None
    is_secondary_reflection: bool = False
    _raw_flicker_streak: int = 0
    _grace_misses: int = 0


class TemporalFFTFlickerAnalyzer:
    """Tracks candidate fire regions across time and verifies flicker via 1D-FFT in [2, 10] Hz."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[Union[str, Path]] = None,
        window_size: Optional[int] = None,
        freq_low_hz: Optional[float] = None,
        freq_high_hz: Optional[float] = None,
        fer_threshold: Optional[float] = None,
        min_signal_std: Optional[float] = None,
        nasa_microgravity_mode: bool = False,
        max_disappeared: int = 20,
        max_tracking_dist: float = 55.0,
        min_peak_concentration: Optional[float] = None,
        min_peak_prominence: Optional[float] = None,
    ) -> None:
        """Initialize temporal analyzer with sliding window and frequency thresholds."""
        cfg_fft: Dict[str, Any] = {}
        if config is not None:
            cfg_fft = config.get("fire_fft", {})
        elif config_path is not None:
            with open(config_path, "r", encoding="utf-8") as f:
                raw_cfg = yaml.safe_load(f)
                cfg_fft = raw_cfg.get("fire_fft", {}) if raw_cfg else {}
        else:
            default_config_file = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
            if default_config_file.exists():
                with open(default_config_file, "r", encoding="utf-8") as f:
                    raw_cfg = yaml.safe_load(f)
                    cfg_fft = raw_cfg.get("fire_fft", {}) if raw_cfg else {}

        self.window_size: int = int(window_size if window_size is not None else cfg_fft.get("window_size", 64))
        self._reference_window = self.window_size
        self.freq_low_hz: float = float(freq_low_hz if freq_low_hz is not None else cfg_fft.get("freq_low_hz", 2.0))
        self.freq_high_hz: float = float(freq_high_hz if freq_high_hz is not None else cfg_fft.get("freq_high_hz", 10.0))
        self.fer_threshold: float = float(fer_threshold if fer_threshold is not None else cfg_fft.get("fer_threshold", 0.42))
        self.min_signal_std: float = float(min_signal_std if min_signal_std is not None else cfg_fft.get("min_signal_std", 0.05))
        self.min_peak_concentration: float = float(
            min_peak_concentration if min_peak_concentration is not None else cfg_fft.get("min_peak_concentration", 0.42)
        )
        self.min_peak_prominence: float = float(
            min_peak_prominence if min_peak_prominence is not None else cfg_fft.get("min_peak_prominence", 3.2)
        )
        self.nasa_microgravity_mode: bool = bool(
            nasa_microgravity_mode or cfg_fft.get("nasa_microgravity_mode", False)
        )

        self.max_disappeared: int = max_disappeared
        self.max_tracking_dist: float = max_tracking_dist

        # Tracker state
        self.next_track_id: int = 1
        self.tracked_rois: Dict[int, TrackedFireROI] = {}

    def reset(self) -> None:
        """Clear all active tracks and reset ID counter."""
        self.tracked_rois.clear()
        self.next_track_id = 1

    def compute_circularity(self, contour: np.ndarray, area: float) -> float:
        """
        Compute contour circularity: 4 * pi * Area / (Perimeter^2).
        Spherical diffusion flames (0g) approach ~1.0; turbulent convective 1g flames are < 0.6.
        """
        if contour is None or len(contour) < 5 or area <= 0:
            return 0.0
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            return 0.0
        return float(min(1.0, (4.0 * np.pi * area) / (perimeter * perimeter)))

    @staticmethod
    def _linear_detrend(sig: np.ndarray) -> np.ndarray:
        """Remove DC offset and linear growth/shrink trend to prevent ramp leakage in FFT."""
        n = len(sig)
        if n < 3:
            return sig - float(np.mean(sig))
        x = np.arange(n, dtype=np.float64)
        x_mean = 0.5 * (n - 1)
        dx = x - x_mean
        denom = float(np.dot(dx, dx))
        if denom <= 1e-12:
            return sig - float(np.mean(sig))
        y_mean = float(np.mean(sig))
        slope = float(np.dot(dx, sig - y_mean)) / denom
        return sig - (y_mean + slope * dx)

    def compute_fft_metrics(
        self,
        signal: Union[List[float], np.ndarray, deque],
        fps: float = 30.0,
    ) -> FFTMetrics:
        """
        Perform 1D-FFT spectral decomposition on temporal ROI oscillation signal.
        Combines Flicker Energy Ratio (FER) with spectral peak concentration & prominence
        to reject slow drift (< 2 Hz) AND broadband white-noise / jitter artifacts.
        """
        sig = np.asarray(signal, dtype=np.float64)
        n = len(sig)

        if n < 8:
            return FFTMetrics(
                is_flickering=False,
                fer_score=0.0,
                dominant_freq_hz=0.0,
                signal_std_norm=0.0,
                buffer_fill_ratio=float(n / self.window_size),
                freqs=np.array([]),
                power_spectrum=np.array([]),
            )

        mean_val = float(np.mean(sig))

        # 1. Linear Detrending (removes DC + monotonic growth/drift from moving objects)
        detrended = self._linear_detrend(sig)
        detrended_std = float(np.std(detrended))
        norm_std = detrended_std / (abs(mean_val) + 1e-6)

        # 2. Hanning Windowing (mitigate spectral leakage / edge discontinuities)
        window = np.hanning(n)
        windowed = detrended * window

        # 3. 1D Real FFT and Power Spectrum Calculation
        fft_vals = np.fft.rfft(windowed)
        freqs = np.fft.rfftfreq(n, d=1.0 / max(fps, 1.0))
        power_spectrum = np.abs(fft_vals) ** 2

        # 4. Flicker Energy Ratio (FER) in [freq_low_hz, freq_high_hz]
        total_ac_mask = (freqs >= 0.5) & (freqs <= min(12.0, (fps / 2.0) - 0.5))

        band_mask = total_ac_mask & (freqs >= self.freq_low_hz) & (freqs <= self.freq_high_hz)
        band_power = float(np.sum(power_spectrum[band_mask])) if np.any(band_mask) else 0.0
        total_ac_power = float(np.sum(power_spectrum[total_ac_mask])) if np.any(total_ac_mask) else 0.0

        fer_score = float(band_power / (total_ac_power + 1e-9))

        # 5. Dominant Frequency & Spectral Peak Quality within AC band
        peak_concentration = 0.0
        peak_prominence = 0.0
        if np.any(total_ac_mask):
            ac_indices = np.where(total_ac_mask)[0]
            ac_powers = power_spectrum[ac_indices]
            dom_idx = ac_indices[int(np.argmax(ac_powers))]
            dominant_freq = float(freqs[dom_idx])

            peak_power = float(power_spectrum[dom_idx])
            median_ac = float(np.median(ac_powers))
            peak_prominence = float(peak_power / (median_ac + 1e-9))

            local_mask = total_ac_mask & (np.abs(freqs - dominant_freq) <= 1.8)
            local_power = float(np.sum(power_spectrum[local_mask]))
            peak_concentration = float(local_power / (total_ac_power + 1e-9))
        else:
            dominant_freq = 0.0

        # Dominant frequency must lie in convective buoyancy band [freq_low_hz, freq_high_hz + 1.5]
        in_flicker_band = self.freq_low_hz <= dominant_freq <= (self.freq_high_hz + 1.5)

        # Amplitude plausibility: >= min_signal_std and <= 0.80 (rejects violent segmentation jumps)
        valid_amplitude = (norm_std >= self.min_signal_std) and (norm_std <= 0.80)

        # Spectral periodicity check: rejects flat broadband noise whose FER alone can reach ~0.69
        has_spectral_peak = (
            (peak_concentration >= self.min_peak_concentration)
            and (peak_prominence >= self.min_peak_prominence)
        )

        # Require at least 22 frames (~0.73s @ 30fps) so >= 1.5 cycles of buoyancy oscillation fit
        min_active_samples = min(22, self.window_size)
        is_flickering = (
            (n >= min_active_samples)
            and in_flicker_band
            and (fer_score >= self.fer_threshold)
            and valid_amplitude
            and has_spectral_peak
        )

        return FFTMetrics(
            is_flickering=is_flickering,
            fer_score=fer_score,
            dominant_freq_hz=dominant_freq,
            signal_std_norm=norm_std,
            buffer_fill_ratio=min(1.0, float(n / self.window_size)),
            freqs=freqs,
            power_spectrum=power_spectrum,
            peak_concentration=peak_concentration,
            peak_prominence=peak_prominence,
        )

    def evaluate_nasa_microgravity(
        self,
        fft_metrics: FFTMetrics,
        circularity: float,
    ) -> NASAMicrogravityComparison:
        """
        Evaluate physical combustion regime: 1g Buoyant Convection vs 0g Microgravity Diffusion.
        """
        fer = fft_metrics.fer_score
        norm_std = fft_metrics.signal_std_norm
        has_flicker = fft_metrics.is_flickering or (
            fer >= self.fer_threshold
            and norm_std >= self.min_signal_std
            and fft_metrics.peak_prominence >= self.min_peak_prominence
        )

        is_earth_1g = has_flicker and (circularity < 0.65)
        is_nasa_0g = (not has_flicker or fer < self.fer_threshold) and (circularity >= 0.70)

        if is_earth_1g:
            explanation = (
                f"1g Terrestrial Flame: Buoyancy-driven convection active. "
                f"Flicker peak at {fft_metrics.dominant_freq_hz:.1f} Hz (FER={fer:.2f}), "
                f"elongated dynamic teardrop geometry (circularity={circularity:.2f})."
            )
        elif is_nasa_0g:
            explanation = (
                f"0g NASA Microgravity Candidate: Molecular diffusion dominant. "
                f"Absence of buoyant vortex shedding (FER={fer:.2f} < {self.fer_threshold}), "
                f"high spherical symmetry (circularity={circularity:.2f} >= 0.70)."
            )
        else:
            explanation = (
                f"Transitional / Ambiguous Flame Regime: FER={fer:.2f}, "
                f"circularity={circularity:.2f}."
            )

        spectral_profile = {
            "buoyancy_band_power": float(
                np.sum(fft_metrics.power_spectrum[(fft_metrics.freqs >= self.freq_low_hz) & (fft_metrics.freqs <= self.freq_high_hz)])
            ) if len(fft_metrics.freqs) > 0 else 0.0,
            "fer_ratio": fer,
            "circularity": circularity,
            "dominant_freq_hz": fft_metrics.dominant_freq_hz,
        }

        return NASAMicrogravityComparison(
            is_earth_1g_flame=is_earth_1g,
            is_nasa_0g_flame=is_nasa_0g,
            circularity=circularity,
            fer_score=fer,
            dominant_freq_hz=fft_metrics.dominant_freq_hz,
            physics_explanation=explanation,
            spectral_profile=spectral_profile,
        )

    @staticmethod
    def _bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        ix1 = max(x1, x2)
        iy1 = max(y1, y2)
        ix2 = min(x1 + w1, x2 + w2)
        iy2 = min(y1 + h1, y2 + h2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = float((ix2 - ix1) * (iy2 - iy1))
        union = float(w1 * h1 + w2 * h2 - inter)
        return inter / max(union, 1.0)

    def configure_fps(self, fps: float) -> None:
        """Keep the reference sample count at low FPS to avoid noisy short FFTs."""
        if self.tracked_rois or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Expected a fresh tracker and positive FPS")
        self.window_size = max(self._reference_window, round(self._reference_window * fps / 30.0))

    def update(
        self,
        candidates: Optional[List[FireCandidateROI]] = None,
        fps: float = 30.0,
        fire_candidates: Optional[List[FireCandidateROI]] = None,
        frame_idx: Optional[int] = None,
        gray_frame: Optional[np.ndarray] = None,
        motion_mask: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> List[TrackedFireROI]:
        """
        Match detected candidates with active tracked ROIs, update history buffers, and compute FFT.
        """
        if candidates is None and fire_candidates is not None:
            candidates = fire_candidates
        if candidates is None:
            candidates = []

        active_track_ids = list(self.tracked_rois.keys())

        if len(active_track_ids) == 0:
            for cand in candidates:
                self._register_new_track(cand)
            return list(self.tracked_rois.values())

        if len(candidates) == 0:
            for t_id in active_track_ids:
                track = self.tracked_rois[t_id]
                track.disappeared_frames += 1
                if track.disappeared_frames > 1 and track.last_fft is not None:
                    track.last_fft.is_flickering = False
                    track._raw_flicker_streak = 0
                if track.disappeared_frames > self.max_disappeared:
                    del self.tracked_rois[t_id]
            return list(self.tracked_rois.values())

        active_tracks = [self.tracked_rois[t_id] for t_id in active_track_ids]
        track_centroids = np.array([t.centroid for t in active_tracks], dtype=np.float32)
        cand_centroids = np.array([c.centroid for c in candidates], dtype=np.float32)

        diff = track_centroids[:, np.newaxis, :] - cand_centroids[np.newaxis, :, :]
        dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))

        matched_tracks = set()
        matched_candidates = set()
        sorted_indices = np.dstack(np.unravel_index(np.argsort(dist_matrix.ravel()), dist_matrix.shape))[0]

        for r_idx, c_idx in sorted_indices:
            if r_idx in matched_tracks or c_idx in matched_candidates:
                continue
            dist_val = float(dist_matrix[r_idx, c_idx])
            if dist_val > self.max_tracking_dist:
                break

            t_cur = active_tracks[r_idx]
            c_cur = candidates[c_idx]
            c_bbox = (c_cur.x, c_cur.y, c_cur.w, c_cur.h)
            iou = self._bbox_iou(t_cur.bbox, c_bbox)
            area_ratio = max(t_cur.area, c_cur.area) / max(1.0, min(t_cur.area, c_cur.area))

            # Guard against mismatching across unrelated blobs that happen to be nearby
            if area_ratio > 3.5 and iou < 0.10:
                continue

            matched_tracks.add(r_idx)
            matched_candidates.add(c_idx)

            # Reset temporal buffers if a single-frame merge/split caused a massive >3x discontinuity
            if area_ratio > 3.0 and len(t_cur.signal_buffer) >= 4:
                t_cur.signal_buffer.clear()
                t_cur.area_buffer.clear()
                t_cur.intensity_buffer.clear()
                t_cur.centroid_buffer.clear()
                t_cur._raw_flicker_streak = 0
                t_cur.was_verified = False

            t_cur.centroid = c_cur.centroid
            t_cur.bbox = c_bbox
            t_cur.area = c_cur.area
            t_cur.mean_v = c_cur.mean_v
            t_cur.disappeared_frames = 0
            t_cur.circularity = self.compute_circularity(c_cur.contour, c_cur.area)

            signal_feature = float(c_cur.area * (c_cur.mean_v / 255.0))
            t_cur.signal_buffer.append(signal_feature)
            t_cur.area_buffer.append(float(c_cur.area))
            t_cur.intensity_buffer.append(float(c_cur.mean_v))
            t_cur.centroid_buffer.append(c_cur.centroid)

            fft_res = self.compute_fft_metrics(t_cur.signal_buffer, fps=fps)

            # Rigid-translation rejection: e.g., a person in red shirt walking smoothly across view
            # or an un-flickering LED carried at speed without genuine luminance modulation.
            is_rigid_translating = False
            if len(t_cur.centroid_buffer) >= 16 and len(t_cur.intensity_buffer) >= 16:
                c0 = t_cur.centroid_buffer[0]
                c1 = t_cur.centroid_buffer[-1]
                net_disp = float(np.hypot(c1[0] - c0[0], c1[1] - c0[1]))
                int_arr = np.asarray(t_cur.intensity_buffer, dtype=np.float64)
                int_std_norm = float(np.std(self._linear_detrend(int_arr))) / (float(np.mean(int_arr)) + 1e-6)
                if net_disp > 55.0 and int_std_norm < 0.03:
                    is_rigid_translating = True

            if is_rigid_translating:
                fft_res.is_flickering = False

            t_cur.last_fft = fft_res

            # Require 2 consecutive raw FFT flicker hits to avoid 1-frame transient glitches
            if fft_res.is_flickering:
                t_cur._raw_flicker_streak += 1
                t_cur._grace_misses = 0
                if t_cur._raw_flicker_streak >= 2:
                    t_cur.was_verified = True
                    t_cur.consecutive_hits += 1
                else:
                    fft_res.is_flickering = False
            else:
                t_cur._raw_flicker_streak = 0
                if t_cur.was_verified and not is_rigid_translating and (len(t_cur.signal_buffer) >= 22):
                    in_band = self.freq_low_hz <= fft_res.dominant_freq_hz <= (self.freq_high_hz + 1.5)
                    near_thresh = (
                        in_band
                        and (fft_res.signal_std_norm >= self.min_signal_std * 0.85)
                        and (fft_res.fer_score >= self.fer_threshold * 0.85)
                        and (fft_res.peak_concentration >= self.min_peak_concentration * 0.85)
                    )
                    if near_thresh and t_cur._grace_misses < 3:
                        t_cur._grace_misses += 1
                        t_cur.last_fft.is_flickering = True
                    else:
                        t_cur.was_verified = False
                        t_cur._grace_misses = 0

            # Compute NASA microgravity comparison if enabled or buffer half-full
            if self.nasa_microgravity_mode or fft_res.buffer_fill_ratio >= 0.5:
                nasa_comp = self.evaluate_nasa_microgravity(fft_res, t_cur.circularity)
                t_cur.nasa_comparison = nasa_comp
                if (
                    self.nasa_microgravity_mode
                    and nasa_comp.is_nasa_0g_flame
                    and (len(t_cur.signal_buffer) >= min(12, self.window_size))
                ):
                    t_cur.last_fft.is_flickering = True
                    t_cur.was_verified = True

        # Increment disappeared counter for unmatched active tracks
        for r_idx, track in enumerate(active_tracks):
            if r_idx not in matched_tracks:
                track.disappeared_frames += 1
                if track.disappeared_frames > 1 and track.last_fft is not None:
                    track.last_fft.is_flickering = False
                    track._raw_flicker_streak = 0
                if track.disappeared_frames > self.max_disappeared:
                    if track.track_id in self.tracked_rois:
                        del self.tracked_rois[track.track_id]

        # Register new tracks for unmatched candidates
        for c_idx, cand in enumerate(candidates):
            if c_idx not in matched_candidates:
                self._register_new_track(cand)

        # 1. Track deduplication: merge/prune near-identical tracks (< 32px separation)
        active_list = list(self.tracked_rois.values())
        to_delete = set()
        for i in range(len(active_list)):
            if active_list[i].track_id in to_delete:
                continue
            for j in range(i + 1, len(active_list)):
                if active_list[j].track_id in to_delete:
                    continue
                t1 = active_list[i]
                t2 = active_list[j]
                dist = float(np.hypot(t1.centroid[0] - t2.centroid[0], t1.centroid[1] - t2.centroid[1]))
                if dist < 32.0:
                    if t1.mean_v >= t2.mean_v:
                        to_delete.add(t2.track_id)
                    else:
                        to_delete.add(t1.track_id)
                        break
        for tid in to_delete:
            if tid in self.tracked_rois:
                del self.tracked_rois[tid]

        # 2. Multi-track secondary reflection suppression
        all_tracks = list(self.tracked_rois.values())
        for t in all_tracks:
            t.is_secondary_reflection = False

        verified_tracks = [t for t in all_tracks if t.last_fft is not None and t.last_fft.is_flickering]
        if len(verified_tracks) > 1:
            sorted_by_v = sorted(verified_tracks, key=lambda t: t.mean_v, reverse=True)
            core_emitter = sorted_by_v[0]
            if core_emitter.mean_v >= 180.0:
                dcx, dcy = core_emitter.centroid
                for t in sorted_by_v[1:]:
                    dist = float(np.hypot(t.centroid[0] - dcx, t.centroid[1] - dcy))
                    if dist < 120.0 and t.mean_v < (core_emitter.mean_v * 0.96):
                        t.is_secondary_reflection = True

        return list(self.tracked_rois.values())

    def _register_new_track(self, cand: FireCandidateROI) -> TrackedFireROI:
        """Register a new track for an unmatched fire candidate."""
        new_track = TrackedFireROI(
            track_id=self.next_track_id,
            centroid=cand.centroid,
            bbox=(cand.x, cand.y, cand.w, cand.h),
            area=cand.area,
            mean_v=cand.mean_v,
            circularity=self.compute_circularity(cand.contour, cand.area),
            signal_buffer=deque(maxlen=self.window_size),
            area_buffer=deque(maxlen=self.window_size),
            intensity_buffer=deque(maxlen=self.window_size),
            centroid_buffer=deque(maxlen=self.window_size),
        )
        self.next_track_id += 1

        signal_feature = float(cand.area * (cand.mean_v / 255.0))
        new_track.signal_buffer.append(signal_feature)
        new_track.area_buffer.append(float(cand.area))
        new_track.intensity_buffer.append(float(cand.mean_v))
        new_track.centroid_buffer.append(cand.centroid)

        self.tracked_rois[new_track.track_id] = new_track
        return new_track
