"""
Module 1: Fire Color Segmentation (YCbCr + HSV Rule-Set & Spatio-Temporal Gating)
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Implements pixel-level fire segmentation using vectorized OpenCV SIMD operations & LUTs:
1. YCbCr Chrominance Separation:
   - Y(x,y) > Cb(x,y), Cr(x,y) > Cb(x,y)
   - Y(x,y) >= Y_mean, Cr(x,y) >= Cr_mean, Cb(x,y) <= Cb_mean
   - (Cr(x,y) - Cb(x,y)) >= tau_CrCb
2. HSV Radiant Flame Spectrum with Saturation-Brightness Coupling (Chen's law) & Skin/Wood Rejection:
   - Hue in [H_min1, H_max1] U [H_min2, H_max2] (Red, Orange, Yellow)
   - Radiance-coupled saturation via 1D LUT on V -> cv2.compare(S, min_s_map, cv2.CMP_GE)
   - White-hot cores (V >= 242, R >= 238) strictly constrained to be connected to a chromatic flame mantle
3. Spatio-Temporal Motion & Short-Term Luminance Activity Gating:
   - Combines MOG2 motion mask with short-term luminance flicker diff |Y_t - Y_{t-3}| so a
     steady-position flickering flame that MOG2 absorbed still passes, while static wooden frames,
     walls, floor tiles, and sunset skies are strictly rejected.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, NamedTuple, Optional, Tuple, Union

import cv2
import numpy as np
import yaml


class FireCandidateROI(NamedTuple):
    """Candidate Fire Region of Interest representation."""

    x: int
    y: int
    w: int
    h: int
    area: float
    mean_v: float
    centroid: Tuple[float, float]
    contour: np.ndarray
    motion_ratio: float = 0.0
    color_ratio: float = 0.0


@dataclass
class FireSegmentationResult:
    """Encapsulates raw and combined masks alongside extracted candidates."""

    candidate_mask: np.ndarray          # Final binary mask intersected with motion/flicker (H, W)
    color_mask: np.ndarray              # Pure color segmentation mask (H, W)
    ycbcr_mask: np.ndarray              # YCbCr rule mask (H, W)
    hsv_mask: np.ndarray                # HSV rule mask (H, W)
    candidates: List[FireCandidateROI]  # Filtered candidate ROIs with area >= min_roi_area

    @property
    def candidate_rois(self) -> List[FireCandidateROI]:
        """Alias for candidates."""
        return self.candidates


class FireColorSegmenter:
    """Rule-based fire color segmenter combining YCbCr chrominance, HSV radiance, and motion/flicker gating."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[Union[str, Path]] = None,
        ycbcr_cr_cb_diff: Optional[float] = None,
        hsv_h_min1: Optional[int] = None,
        hsv_h_max1: Optional[int] = None,
        hsv_h_min2: Optional[int] = None,
        hsv_h_max2: Optional[int] = None,
        hsv_s_min: Optional[int] = None,
        hsv_v_min: Optional[int] = None,
        min_roi_area: Optional[float] = None,
    ) -> None:
        """Initialize segmentation thresholds and precompute 1D OpenCV LUTs for high-FPS execution."""
        cfg_color: Dict[str, Any] = {}
        if config is not None:
            cfg_color = config.get("fire_color", {})
        elif config_path is not None:
            with open(config_path, "r", encoding="utf-8") as f:
                raw_cfg = yaml.safe_load(f)
                cfg_color = raw_cfg.get("fire_color", {}) if raw_cfg else {}
        else:
            default_config_file = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
            if default_config_file.exists():
                with open(default_config_file, "r", encoding="utf-8") as f:
                    raw_cfg = yaml.safe_load(f)
                    cfg_color = raw_cfg.get("fire_color", {}) if raw_cfg else {}

        self.ycbcr_cr_cb_diff: float = float(
            ycbcr_cr_cb_diff if ycbcr_cr_cb_diff is not None else cfg_color.get("ycbcr_cr_cb_diff", 40.0)
        )
        self.hsv_h_min1: int = int(hsv_h_min1 if hsv_h_min1 is not None else cfg_color.get("hsv_h_min1", 0))
        self.hsv_h_max1: int = int(hsv_h_max1 if hsv_h_max1 is not None else cfg_color.get("hsv_h_max1", 25))
        self.hsv_h_min2: int = int(hsv_h_min2 if hsv_h_min2 is not None else cfg_color.get("hsv_h_min2", 170))
        self.hsv_h_max2: int = int(hsv_h_max2 if hsv_h_max2 is not None else cfg_color.get("hsv_h_max2", 179))
        self.hsv_s_min: int = int(hsv_s_min if hsv_s_min is not None else cfg_color.get("hsv_s_min", 55))
        self.hsv_v_min: int = int(hsv_v_min if hsv_v_min is not None else cfg_color.get("hsv_v_min", 180))
        self.min_roi_area: float = float(
            min_roi_area if min_roi_area is not None else cfg_color.get("min_roi_area", 80.0)
        )

        # Structuring elements for morphological cleanup and motion dilation
        self.kernel_open: np.ndarray = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.kernel_close: np.ndarray = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        self.kernel_dilate_motion: np.ndarray = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        self.kernel_core_halo: np.ndarray = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

        # Precomputed 1D LUTs for OpenCV C++ SIMD evaluation without float32/int16 conversions
        h_idx = np.arange(256)
        self._hue_lut: np.ndarray = np.where(
            ((h_idx >= self.hsv_h_min1) & (h_idx <= min(25, self.hsv_h_max1)))
            | ((h_idx >= max(170, self.hsv_h_min2)) & (h_idx <= self.hsv_h_max2)),
            np.uint8(255),
            np.uint8(0),
        )
        self._core_hue_lut: np.ndarray = np.where(
            (h_idx <= 26) | (h_idx >= 170),
            np.uint8(255),
            np.uint8(0),
        )
        v_f = np.arange(256, dtype=np.float32)
        min_s_req = np.ceil(np.maximum(np.float32(self.hsv_s_min), np.float32(225.0) - np.float32(0.70) * v_f))
        self._min_s_for_v_lut: np.ndarray = np.clip(min_s_req, 0, 255).astype(np.uint8)

        # Short rolling luminance buffer for stationary-location flame flicker activity detection
        self._y_hist: Deque[np.ndarray] = deque(maxlen=4)
        self._hist_shape: Optional[Tuple[int, int]] = None

    def reset(self) -> None:
        """Reset temporal luminance history between streams."""
        self._y_hist.clear()
        self._hist_shape = None

    @staticmethod
    def _ge_scalar_mask(ch: np.ndarray, val: float) -> np.ndarray:
        """Exact uint8 mask for ch >= val using cv2.threshold."""
        t = int(np.ceil(val))
        if t <= 0:
            return np.full(ch.shape, 255, dtype=np.uint8)
        if t > 255:
            return np.zeros(ch.shape, dtype=np.uint8)
        return cv2.threshold(ch, t - 1, 255, cv2.THRESH_BINARY)[1]

    @staticmethod
    def _le_scalar_mask(ch: np.ndarray, val: float) -> np.ndarray:
        """Exact uint8 mask for ch <= val using cv2.threshold."""
        t = int(np.floor(val))
        if t < 0:
            return np.zeros(ch.shape, dtype=np.uint8)
        if t >= 255:
            return np.full(ch.shape, 255, dtype=np.uint8)
        return cv2.threshold(ch, t, 255, cv2.THRESH_BINARY_INV)[1]

    def segment(
        self,
        bgr: Any,
        hsv: Optional[np.ndarray] = None,
        ycrcb: Optional[np.ndarray] = None,
        motion_mask: Optional[np.ndarray] = None,
    ) -> Any:
        """Segment fire candidate pixels. Supports passing a single PreprocessedFrame or separate arrays."""
        if hasattr(bgr, "bgr") and hasattr(bgr, "hsv"):
            prep = bgr
            return self.segment_detailed(prep.bgr, prep.hsv, prep.ycrcb, prep.motion_mask)
        full_res = self.segment_detailed(bgr, hsv, ycrcb, motion_mask)
        return full_res.candidate_mask, full_res.candidates

    def segment_detailed(
        self,
        bgr: np.ndarray,
        hsv: np.ndarray,
        ycrcb: np.ndarray,
        motion_mask: Optional[np.ndarray],
    ) -> FireSegmentationResult:
        """Detailed segmentation returning all intermediate diagnostic masks and filtered ROIs."""
        B_u8, G_u8, R_u8 = cv2.split(bgr)
        H, S, V = cv2.split(hsv)
        Y_u8, Cr_u8, Cb_u8 = cv2.split(ycrcb)

        # Maintain rolling luminance history unconditionally across frames
        h_img, w_img = Y_u8.shape[:2]
        if self._hist_shape != (h_img, w_img):
            self._y_hist.clear()
            self._hist_shape = (h_img, w_img)

        flicker_diff_mask: Optional[np.ndarray] = None
        if len(self._y_hist) >= 2:
            diff_y = cv2.absdiff(Y_u8, self._y_hist[0])
            _, flicker_raw = cv2.threshold(diff_y, 19, 255, cv2.THRESH_BINARY)
            flicker_diff_mask = cv2.dilate(flicker_raw, self.kernel_close, iterations=1)
        self._y_hist.append(Y_u8)

        # ======================================================================
        # 1. Chromatic Flame Rules (SIMD uint8 OpenCV ops + 1D LUTs)
        # ======================================================================
        cond_hue = cv2.LUT(H, self._hue_lut)
        min_s_map = cv2.LUT(V, self._min_s_for_v_lut)
        cond_sat = cv2.compare(S, min_s_map, cv2.CMP_GE)
        _, cond_val = cv2.threshold(V, max(0, self.hsv_v_min - 1), 255, cv2.THRESH_BINARY)

        # Thermal RGB separation: R - G >= 15, R - B >= 35, and skin/wood rejection
        _, cond_rg = cv2.threshold(cv2.subtract(R_u8, G_u8), 14, 255, cv2.THRESH_BINARY)
        _, cond_rb = cv2.threshold(cv2.subtract(R_u8, B_u8), 34, 255, cv2.THRESH_BINARY)
        _, cond_gb = cv2.threshold(cv2.subtract(G_u8, B_u8), 23, 255, cv2.THRESH_BINARY)
        _, cond_s140 = cv2.threshold(S, 139, 255, cv2.THRESH_BINARY)
        _, cond_v242 = cv2.threshold(V, 241, 255, cv2.THRESH_BINARY)

        not_skin_wood = cv2.bitwise_or(cond_gb, cv2.bitwise_or(cond_s140, cond_v242))

        hsv_chromatic = cond_hue
        cv2.bitwise_and(hsv_chromatic, cond_sat, hsv_chromatic)
        cv2.bitwise_and(hsv_chromatic, cond_val, hsv_chromatic)
        cv2.bitwise_and(hsv_chromatic, cond_rg, hsv_chromatic)
        cv2.bitwise_and(hsv_chromatic, cond_rb, hsv_chromatic)
        cv2.bitwise_and(hsv_chromatic, not_skin_wood, hsv_chromatic)

        # ======================================================================
        # 2. YCbCr Chrominance Separation Rules
        # ======================================================================
        Y_mean, Cr_mean, Cb_mean, _ = cv2.mean(ycrcb)
        ycbcr_chromatic = cv2.compare(Y_u8, Cb_u8, cv2.CMP_GT)
        cv2.bitwise_and(ycbcr_chromatic, cv2.compare(Cr_u8, Cb_u8, cv2.CMP_GT), ycbcr_chromatic)
        cv2.bitwise_and(ycbcr_chromatic, self._ge_scalar_mask(Y_u8, Y_mean), ycbcr_chromatic)
        cv2.bitwise_and(ycbcr_chromatic, self._ge_scalar_mask(Cr_u8, Cr_mean), ycbcr_chromatic)
        cv2.bitwise_and(ycbcr_chromatic, self._le_scalar_mask(Cb_u8, Cb_mean), ycbcr_chromatic)

        tau = int(np.ceil(self.ycbcr_cr_cb_diff))
        if tau > 255:
            ycbcr_chromatic.fill(0)
        elif tau > 0:
            _, cond_crcb = cv2.threshold(cv2.subtract(Cr_u8, Cb_u8), tau - 1, 255, cv2.THRESH_BINARY)
            cv2.bitwise_and(ycbcr_chromatic, cond_crcb, ycbcr_chromatic)

        chromatic_fire = cv2.bitwise_and(hsv_chromatic, ycbcr_chromatic)

        # ======================================================================
        # 3. Constrained White-Hot Flame Core
        # ======================================================================
        has_chromatic = cv2.countNonZero(chromatic_fire) > 0
        if has_chromatic and cv2.countNonZero(cond_v242) > 0:
            _, cond_r238 = cv2.threshold(R_u8, 237, 255, cv2.THRESH_BINARY)
            _, cond_rb12 = cv2.threshold(cv2.subtract(R_u8, B_u8), 11, 255, cv2.THRESH_BINARY)
            raw_white_hot = cv2.bitwise_and(cond_v242, cond_r238)
            cv2.bitwise_and(raw_white_hot, cv2.compare(R_u8, G_u8, cv2.CMP_GE), raw_white_hot)
            cv2.bitwise_and(raw_white_hot, cv2.compare(G_u8, B_u8, cv2.CMP_GE), raw_white_hot)
            cv2.bitwise_and(raw_white_hot, cond_rb12, raw_white_hot)
            cv2.bitwise_and(raw_white_hot, cv2.LUT(H, self._core_hue_lut), raw_white_hot)

            mantle_halo = cv2.dilate(chromatic_fire, self.kernel_core_halo, iterations=1)
            attached_core = cv2.bitwise_and(raw_white_hot, mantle_halo)

            mask_hsv = cv2.bitwise_or(hsv_chromatic, attached_core)
            mask_ycbcr = cv2.bitwise_or(ycbcr_chromatic, attached_core)
            color_mask_raw = cv2.bitwise_or(chromatic_fire, attached_core)
        else:
            mask_hsv = hsv_chromatic
            mask_ycbcr = ycbcr_chromatic
            color_mask_raw = chromatic_fire

        if cv2.countNonZero(color_mask_raw) == 0:
            empty = np.zeros((h_img, w_img), dtype=np.uint8)
            return FireSegmentationResult(
                candidate_mask=empty,
                color_mask=empty.copy(),
                ycbcr_mask=mask_ycbcr,
                hsv_mask=mask_hsv,
                candidates=[],
            )

        color_mask = cv2.morphologyEx(color_mask_raw, cv2.MORPH_OPEN, self.kernel_open)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, self.kernel_close)

        # ======================================================================
        # 4. Spatio-Temporal Motion & Short-Term Luminance Activity Gating
        # ======================================================================
        if motion_mask is not None and motion_mask.size > 0:
            dilated_motion = cv2.dilate(motion_mask, self.kernel_dilate_motion, iterations=2)
            active_motion = (
                cv2.bitwise_or(dilated_motion, flicker_diff_mask)
                if flicker_diff_mask is not None
                else dilated_motion
            )

            overlap_fast = cv2.bitwise_and(color_mask, active_motion)
            if cv2.countNonZero(overlap_fast) < 12:
                return FireSegmentationResult(
                    candidate_mask=np.zeros_like(color_mask),
                    color_mask=color_mask,
                    ycbcr_mask=mask_ycbcr,
                    hsv_mask=mask_hsv,
                    candidates=[],
                )

            num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(color_mask, connectivity=8)
            candidate_mask = np.zeros_like(color_mask)
            active_bool = active_motion > 0
            min_comp_px = max(12, int(self.min_roi_area * 0.5))
            for lid in range(1, num_lbl):
                area_px = int(stats[lid, cv2.CC_STAT_AREA])
                if area_px < min_comp_px:
                    continue
                bx = int(stats[lid, cv2.CC_STAT_LEFT])
                by = int(stats[lid, cv2.CC_STAT_TOP])
                bw = int(stats[lid, cv2.CC_STAT_WIDTH])
                bh = int(stats[lid, cv2.CC_STAT_HEIGHT])
                comp_sub = lbl_map[by : by + bh, bx : bx + bw] == lid
                act_sub = active_bool[by : by + bh, bx : bx + bw]
                overlap_px = int(np.count_nonzero(comp_sub & act_sub))
                if overlap_px >= 12 and (overlap_px / float(area_px)) >= 0.12:
                    candidate_mask[by : by + bh, bx : bx + bw][comp_sub] = 255
        else:
            candidate_mask = color_mask.copy()

        candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_CLOSE, self.kernel_close)

        # ======================================================================
        # 5. Connected Component Analysis & ROI Candidate Extraction
        # ======================================================================
        contours, _ = cv2.findContours(candidate_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Under a scene-wide amber cast, hue alone also selects lit background.
        warm_pixels = cv2.countNonZero(cv2.inRange(hsv, (0, 60, 60), (30, 255, 255)))
        warm_scene = warm_pixels > 0.65 * V.size
        raw_candidates: List[FireCandidateROI] = []
        pixel_radiance: List[float] = []

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < self.min_roi_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            roi_mask = candidate_mask[y : y + h, x : x + w] > 0
            roi_v = V[y : y + h, x : x + w]
            roi_s = S[y : y + h, x : x + w]

            if np.any(roi_mask):
                v_masked = roi_v[roi_mask]
                s_masked = roi_s[roi_mask]
                mean_v = float(np.mean(v_masked))
                v_p95 = float(np.percentile(v_masked, 95))
                s_p90 = float(np.percentile(s_masked, 90))
            else:
                mean_v = float(np.mean(roi_v)) if roi_v.size > 0 else 0.0
                v_p95 = mean_v
                s_p90 = 0.0

            if warm_scene:
                # Require a local bright, less saturated core in this ambiguous scene.
                core_px = np.count_nonzero(roi_mask & (roi_v >= 240) & (roi_s <= 130))
                if core_px < max(4, area * 0.01):
                    continue
            if v_p95 < 205.0 and s_p90 < 130.0:
                continue

            moments = cv2.moments(cnt)
            if moments["m00"] > 1e-5:
                cx = float(moments["m10"] / moments["m00"])
                cy = float(moments["m01"] / moments["m00"])
            else:
                cx = float(x + w / 2.0)
                cy = float(y + h / 2.0)

            raw_candidates.append(
                FireCandidateROI(
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    area=area,
                    mean_v=mean_v,
                    centroid=(cx, cy),
                    contour=cnt,
                )
            )
            pixel_radiance.append(v_p95 + 0.35 * s_p90)

        candidates = self._merge_and_filter_candidates(raw_candidates, pixel_radiance)
        for idx, roi in enumerate(candidates):
            box = np.s_[roi.y:roi.y + roi.h, roi.x:roi.x + roi.w]
            colored = color_mask[box] > 0
            moving = 0.0
            if motion_mask is not None and motion_mask.size:
                moving = np.count_nonzero(colored & (motion_mask[box] > 0)) / max(1, colored.sum())
            candidates[idx] = roi._replace(motion_ratio=float(moving), color_ratio=float(colored.mean()))
        candidates.sort(key=lambda c: c.area, reverse=True)

        return FireSegmentationResult(
            candidate_mask=candidate_mask,
            color_mask=color_mask,
            ycbcr_mask=mask_ycbcr,
            hsv_mask=mask_hsv,
            candidates=candidates,
        )

    def _merge_and_filter_candidates(
        self,
        candidates: List[FireCandidateROI],
        radiance_scores: Optional[List[float]] = None,
    ) -> List[FireCandidateROI]:
        """Merge adjacent flame fragments and suppress secondary reflection halos on skin/walls/casings."""
        if len(candidates) <= 1:
            return candidates

        if radiance_scores is None or len(radiance_scores) != len(candidates):
            radiance_scores = [c.mean_v for c in candidates]

        merged: List[FireCandidateROI] = []
        merged_rad: List[float] = []
        used = [False] * len(candidates)

        for i in range(len(candidates)):
            if used[i]:
                continue
            cur = candidates[i]
            x1, y1, x2, y2 = cur.x, cur.y, cur.x + cur.w, cur.y + cur.h
            total_area = cur.area
            weighted_v = cur.mean_v * cur.area
            max_rad = radiance_scores[i]
            all_contours = [cur.contour]

            for j in range(i + 1, len(candidates)):
                if used[j]:
                    continue
                other = candidates[j]
                ox1, oy1, ox2, oy2 = other.x, other.y, other.x + other.w, other.y + other.h

                dx = max(0, max(x1, ox1) - min(x2, ox2))
                dy = max(0, max(y1, oy1) - min(y2, oy2))

                if dx <= 16 and dy <= 16:
                    used[j] = True
                    x1 = min(x1, ox1)
                    y1 = min(y1, oy1)
                    x2 = max(x2, ox2)
                    y2 = max(y2, oy2)
                    total_area += other.area
                    weighted_v += other.mean_v * other.area
                    max_rad = max(max_rad, radiance_scores[j])
                    all_contours.append(other.contour)

            w_merged = x2 - x1
            h_merged = y2 - y1
            mean_v_merged = weighted_v / max(total_area, 1e-5)
            combined_cnt = np.vstack(all_contours) if len(all_contours) > 1 else cur.contour
            cx = float(x1 + w_merged / 2.0)
            cy = float(y1 + h_merged / 2.0)

            merged.append(
                FireCandidateROI(
                    x=x1,
                    y=y1,
                    w=w_merged,
                    h=h_merged,
                    area=total_area,
                    mean_v=mean_v_merged,
                    centroid=(cx, cy),
                    contour=combined_cnt,
                )
            )
            merged_rad.append(max_rad)

        if len(merged) > 1:
            order = sorted(range(len(merged)), key=lambda k: merged_rad[k], reverse=True)
            dom_idx = order[0]
            dominant = merged[dom_idx]
            if dominant.mean_v >= 180.0:
                dcx, dcy = dominant.centroid
                dom_rad = merged_rad[dom_idx]
                filtered: List[FireCandidateROI] = [dominant]
                for k in order[1:]:
                    c = merged[k]
                    dist = float(np.hypot(c.centroid[0] - dcx, c.centroid[1] - dcy))
                    if dist < 120.0 and merged_rad[k] < (dom_rad * 0.90) and c.mean_v < (dominant.mean_v * 0.96):
                        continue
                    filtered.append(c)
                return filtered

        return merged
