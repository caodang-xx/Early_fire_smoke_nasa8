"""
Module 3: Smoke Detection via 2D Wavelet Energy Decay & Local Contrast Drop
Project: Early Fire and Smoke Detection from Security Cameras (NASA #8 Context)

Physical model
--------------
Semi-transparent smoke is an alpha layer on top of the background:

    I = a * B + (1 - a) * S        (B: background, S: smoke colour, a: transmittance)

It removes background detail (high-frequency energy and contrast drop) but it does NOT
create new sharp edges, and unlike a shadow it lowers the *normalised* contrast
(std / mean). Those three facts drive the checks below.

Known limitation: for DARK smoke (S ~ 0) the normalised contrast std/mean does not change,
so NCDR ~ 0 and it looks like a shadow; together with `hsv_v_min` such smoke is mostly
not detected by this module.

Pipeline
--------
1. Candidate pixels: low saturation, mid brightness, inside the (dilated) motion mask,
   with detected fire regions excluded.
2. Per 32x32 block (vectorised, Haar by default):
     WEDR  = 1 - E_high(I) / E_high(B)               wavelet energy decay
     CDR   = 1 - std(I) / std(B)                     contrast drop
     NCDR  = 1 - (std/mean)(I) / (std/mean)(B)       contrast drop after removing a
                                                     pure brightness gain (shadow, auto-exposure)
3. Per-block temporal confirmation (leaky hit counter) to suppress single-frame noise.
4. Connected components of confirmed blocks -> candidate smoke ROIs.
5. ROI filters:
     - static ghost: a stopped object / stale-background ghost does not churn like smoke
       (compared on lightly blurred frames `turbulence_lag` frames apart).
     - solid boundary: sharp step edges measured on the FOREGROUND layer |I - B|, not on
       I itself (otherwise background texture behind the smoke looks like a "sharp edge").
"""

import warnings
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# Data containers (field order kept compatible with the previous version;
# new fields were only appended and have defaults)
# ----------------------------------------------------------------------------
@dataclass
class SmokeBlockMetric:
    """Diagnostic data for an individual spatial block."""

    row: int
    col: int
    x: int
    y: int
    wedr: float
    cdr: float
    e_high_current: float
    e_high_background: float
    std_current: float
    std_background: float
    candidate_ratio: float
    is_smoke: bool
    ncdr: float = 0.0


@dataclass
class SmokeROI:
    """Clustered Region of Interest containing verified smoke blocks."""

    x: int
    y: int
    w: int
    h: int
    area: float
    num_blocks: int
    mean_wedr: float
    mean_cdr: float
    centroid: Tuple[float, float]


@dataclass
class SmokeDetectionResult:
    """Encapsulates output masks, clustered ROIs, and aggregate metrics."""

    has_smoke: bool
    smoke_rois: List[SmokeROI]
    smoke_mask: np.ndarray
    smoke_cand_pixel_mask: np.ndarray
    avg_wedr: float
    avg_cdr: float
    verified_blocks_count: int
    block_metrics: List[SmokeBlockMetric] = field(default_factory=list)
    # Counters for diagnosing why smoke was (not) reported on this frame.
    debug: Dict[str, int] = field(default_factory=dict)


# ----------------------------------------------------------------------------
# Configuration helpers
# ----------------------------------------------------------------------------
# Every key understood in the `smoke_wavelet` section. Used to (a) recognise a section that was
# passed directly instead of the full config and (b) warn about typos instead of ignoring them.
_SMOKE_CFG_KEYS = frozenset(
    {
        "block_size",
        "wavelet_name",
        "hsv_s_max",
        "hsv_v_min",
        "hsv_v_max",
        "wedr_threshold",
        "wedr_max",
        "cdr_threshold",
        "min_smoke_blocks",
        "block_candidate_coverage",
        "min_bg_detail_energy",
        "min_bg_detail_per_px",
        "filter_solid_objects",
        "max_boundary_sharpness",
        "max_boundary_canny_ratio",
        "ncdr_threshold",
        "exclude_fire_regions",
        "fire_exclusion_margin",
        "block_min_hits",
        "turbulence_lag",
        "static_blur_sigma",
        "static_mean_diff",
        "max_edge_sharpness_ratio",
        "solid_edge_fraction",
        "solid_reject_hold",
        "contrast_highpass_sigma",
    }
)


def _extract_smoke_section(raw: Any) -> Dict[str, Any]:
    """
    Pull the smoke settings out of `raw`.

    Accepts either the full config (`{"smoke_wavelet": {...}, ...}`) or the section itself
    (`{"block_size": 32, ...}`). A `smoke_wavelet: null` entry is treated as an empty section.
    Unknown keys (usually typos) trigger a warning instead of being silently ignored.
    """
    if not isinstance(raw, dict):
        return {}

    if "smoke_wavelet" in raw:
        section = raw.get("smoke_wavelet") or {}
    elif any(k in _SMOKE_CFG_KEYS for k in raw):
        section = raw  # the section was passed directly
    else:
        return {}

    if not isinstance(section, dict):
        return {}

    unknown = sorted(str(k) for k in section if k not in _SMOKE_CFG_KEYS)
    if unknown:
        warnings.warn(
            f"Unknown smoke_wavelet config key(s) ignored: {', '.join(unknown)}",
            stacklevel=3,
        )
    return dict(section)


def _load_smoke_cfg(
    config: Optional[Dict[str, Any]],
    config_path: Optional[Union[str, Path]],
) -> Dict[str, Any]:
    """
    Return the smoke settings from a dict or a YAML file (empty dict if there are none).

    - `config` given: used as is (full config or just the `smoke_wavelet` section).
    - `config_path` given: the file MUST exist, otherwise FileNotFoundError.
    - neither given: try `<package>/../config/config.yaml`; a missing default file means
      "use built-in defaults".
    """
    if config is not None:
        return _extract_smoke_section(config)

    if config_path is not None:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Smoke config file not found: {path}")
    else:
        path = Path(__file__).resolve().parent.parent / "config" / "config.yaml"
        if not path.is_file():
            return {}

    import yaml  # imported lazily: only needed when a config file really exists

    with open(path, "r", encoding="utf-8") as f:
        raw_cfg = yaml.safe_load(f)
    return _extract_smoke_section(raw_cfg)


def _pick(value: Any, cfg: Dict[str, Any], key: str, default: Any) -> Any:
    """Explicit argument > config file > built-in default. A YAML `null` counts as "not set"."""
    if value is not None:
        return value
    cfg_value = cfg.get(key)
    return default if cfg_value is None else cfg_value


class SmokeWaveletDetector:
    """Detects smoke via 2D-DWT high-frequency energy decay and local contrast drop."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        config_path: Optional[Union[str, Path]] = None,
        block_size: Optional[int] = None,
        wavelet_name: Optional[str] = None,
        hsv_s_max: Optional[int] = None,
        hsv_v_min: Optional[int] = None,
        hsv_v_max: Optional[int] = None,
        wedr_threshold: Optional[float] = None,
        wedr_max: Optional[float] = None,
        cdr_threshold: Optional[float] = None,
        min_smoke_blocks: Optional[int] = None,
        block_candidate_coverage: Optional[float] = None,
        min_bg_detail_energy: Optional[float] = None,
        filter_solid_objects: Optional[bool] = None,
        max_boundary_sharpness: Optional[float] = None,
        max_boundary_canny_ratio: Optional[float] = None,
        # ---- new parameters (all optional, appended so old call sites keep working) ----
        ncdr_threshold: Optional[float] = None,
        exclude_fire_regions: Optional[bool] = None,
        fire_exclusion_margin: Optional[int] = None,
        block_min_hits: Optional[int] = None,
        turbulence_lag: Optional[int] = None,
        static_blur_sigma: Optional[float] = None,
        static_mean_diff: Optional[float] = None,
        max_edge_sharpness_ratio: Optional[float] = None,
        solid_edge_fraction: Optional[float] = None,
        solid_reject_hold: Optional[int] = None,
        contrast_highpass_sigma: Optional[float] = None,
        min_bg_detail_per_px: Optional[float] = None,
    ) -> None:
        cfg = _load_smoke_cfg(config, config_path)

        self.block_size: int = int(_pick(block_size, cfg, "block_size", 32))
        self.wavelet_name: str = str(_pick(wavelet_name, cfg, "wavelet_name", "haar"))
        self.hsv_s_max: int = int(_pick(hsv_s_max, cfg, "hsv_s_max", 65))
        self.hsv_v_min: int = int(_pick(hsv_v_min, cfg, "hsv_v_min", 55))
        self.hsv_v_max: int = int(_pick(hsv_v_max, cfg, "hsv_v_max", 242))
        self.wedr_threshold: float = float(_pick(wedr_threshold, cfg, "wedr_threshold", 0.25))
        # WEDR = 1 - E_cur / E_bg can never exceed 1.0, so 1.0 means "no upper cap". An upper cap
        # rejects DENSE smoke (WEDR -> ~1), the most dangerous case. Solid occluders are handled
        # by the boundary filter instead. Set < 1.0 only if you really want to cap it.
        self.wedr_max: float = float(_pick(wedr_max, cfg, "wedr_max", 1.0))
        self.cdr_threshold: float = float(_pick(cdr_threshold, cfg, "cdr_threshold", 0.18))
        self.min_smoke_blocks: int = int(_pick(min_smoke_blocks, cfg, "min_smoke_blocks", 3))
        self.block_candidate_coverage: float = float(
            _pick(block_candidate_coverage, cfg, "block_candidate_coverage", 0.20)
        )

        # Minimum background detail a block needs, otherwise there is nothing for smoke to hide.
        # E_high is a SUM over the block, so its noise floor scales with block area: i.i.d. sensor
        # noise of std sigma gives ~0.75 * sigma^2 per pixel (~770 * sigma^2 for a 32x32 block).
        # Hence the threshold is expressed per pixel (independent of block_size) and the old
        # absolute per-block value is kept as an extra lower bound for backward compatibility.
        # The old default of 10.0 per block was far below the noise floor and filtered nothing.
        self.min_bg_detail_energy: float = float(
            _pick(min_bg_detail_energy, cfg, "min_bg_detail_energy", 10.0)
        )
        self.min_bg_detail_per_px: float = float(
            _pick(min_bg_detail_per_px, cfg, "min_bg_detail_per_px", 1.0)
        )
        self._min_bg_energy: float = max(
            self.min_bg_detail_energy, self.min_bg_detail_per_px * float(self.block_size ** 2)
        )

        self.filter_solid_objects: bool = bool(
            _pick(filter_solid_objects, cfg, "filter_solid_objects", True)
        )
        self.max_boundary_sharpness: float = float(
            _pick(max_boundary_sharpness, cfg, "max_boundary_sharpness", 75.0)
        )
        self.max_boundary_canny_ratio: float = float(
            _pick(max_boundary_canny_ratio, cfg, "max_boundary_canny_ratio", 0.10)
        )

        # New: normalised contrast drop (rejects shadows / exposure changes).
        self.ncdr_threshold: float = float(_pick(ncdr_threshold, cfg, "ncdr_threshold", 0.10))
        # New: keep flame glare out of the smoke mask.
        self.exclude_fire_regions: bool = bool(
            _pick(exclude_fire_regions, cfg, "exclude_fire_regions", True)
        )
        self.fire_exclusion_margin: int = int(
            _pick(fire_exclusion_margin, cfg, "fire_exclusion_margin", 8)
        )
        # New: a block must be verified on `block_min_hits` frames (leaky counter).
        self.block_min_hits: int = max(1, int(_pick(block_min_hits, cfg, "block_min_hits", 3)))
        # New: static-ghost check (compares blurred frames `turbulence_lag` frames apart).
        # Lag 12 (~0.4 s @ 30 fps) separates slow smoke from a stopped object ~3.5x; lag 6 only ~1.7x.
        self.turbulence_lag: int = max(1, int(_pick(turbulence_lag, cfg, "turbulence_lag", 12)))
        self.static_blur_sigma: float = float(
            _pick(static_blur_sigma, cfg, "static_blur_sigma", 2.0)
        )
        self.static_mean_diff: float = float(
            _pick(static_mean_diff, cfg, "static_mean_diff", 0.35)
        )
        # New: contrast-independent edge test (gradient / local foreground amplitude).
        self.max_edge_sharpness_ratio: float = float(
            _pick(max_edge_sharpness_ratio, cfg, "max_edge_sharpness_ratio", 1.9)
        )
        self.solid_edge_fraction: float = float(
            _pick(solid_edge_fraction, cfg, "solid_edge_fraction", 0.28)
        )
        # New: once a region is judged solid, keep rejecting it for this many frames.
        self.solid_reject_hold: int = max(0, int(_pick(solid_reject_hold, cfg, "solid_reject_hold", 8)))
        # New: contrast (CDR/NCDR) is measured on I - GaussianBlur(I). A plain block std is dominated
        # by the smoke's own density gradient across the block, which hides the texture loss at
        # plume edges. 0 disables (plain std, previous behaviour).
        self.contrast_hp_sigma: float = float(
            _pick(contrast_highpass_sigma, cfg, "contrast_highpass_sigma", 3.0)
        )

        self._fast_haar: bool = self.wavelet_name.lower() == "haar" and self.block_size % 2 == 0
        self._hit_cap: int = self.block_min_hits + 3
        self._solid_ttl: Optional[np.ndarray] = None
        self._block_hits: Optional[np.ndarray] = None
        # Blurred grayscale history for the static-ghost test, stored as uint8 (4x smaller than
        # float32: ~27 MB instead of ~108 MB per 1080p stream at the default lag of 12).
        self._blur_hist: Deque[np.ndarray] = deque(maxlen=self.turbulence_lag + 1)
        self._state_shape: Optional[Tuple[int, int]] = None
        self.prev_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Reset temporal state between video streams."""
        self.prev_gray = None
        self._block_hits = None
        self._solid_ttl = None
        self._blur_hist.clear()
        self._state_shape = None

    # ------------------------------------------------------------------
    # Wavelet energy
    # ------------------------------------------------------------------
    @staticmethod
    def _haar_cells(x: np.ndarray) -> np.ndarray:
        """Per 2x2 cell detail energy of the orthonormal Haar 2D-DWT: |LH|^2+|HL|^2+|HH|^2."""
        a = x[0::2, 0::2]
        b = x[0::2, 1::2]
        c = x[1::2, 0::2]
        d = x[1::2, 1::2]
        lh = a + b - c - d
        hl = a - b + c - d
        hh = a - b - c + d
        return (lh * lh + hl * hl + hh * hh) * 0.25

    def compute_wavelet_high_energy(self, gray_block: np.ndarray) -> float:
        """E_high = sum(|LH|^2 + |HL|^2 + |HH|^2) of one block."""
        block_f = gray_block.astype(np.float32)
        if self._fast_haar and block_f.shape[0] % 2 == 0 and block_f.shape[1] % 2 == 0:
            return float(self._haar_cells(block_f).sum(dtype=np.float64))
        import pywt  # only needed for non-Haar wavelets

        _LL, (LH, HL, HH) = pywt.dwt2(block_f, self.wavelet_name)
        return float(np.sum(LH ** 2 + HL ** 2 + HH ** 2))

    def _high_energy_map(
        self, gray_f: np.ndarray, rows: int, cols: int, only: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """E_high for every block at once (Haar fast path) -> (rows, cols) float64."""
        bs = self.block_size
        crop = gray_f[: rows * bs, : cols * bs]
        if self._fast_haar:
            half = bs // 2
            cells = self._haar_cells(crop)
            return cells.reshape(rows, half, cols, half).sum(axis=(1, 3), dtype=np.float64)
        out = np.zeros((rows, cols), dtype=np.float64)
        for r in range(rows):
            for c in range(cols):
                if only is None or only[r, c]:
                    out[r, c] = self.compute_wavelet_high_energy(
                        crop[r * bs : (r + 1) * bs, c * bs : (c + 1) * bs]
                    )
        return out

    def _blocks(self, arr: np.ndarray, rows: int, cols: int) -> np.ndarray:
        bs = self.block_size
        return arr[: rows * bs, : cols * bs].reshape(rows, bs, cols, bs)

    # ------------------------------------------------------------------
    # Candidate pixels
    # ------------------------------------------------------------------
    def detect_candidate_pixels(
        self,
        hsv: np.ndarray,
        motion_mask: Optional[np.ndarray],
        fire_rois: Optional[Any] = None,
    ) -> np.ndarray:
        """
        Low saturation + moderate brightness inside the dilated motion mask,
        minus (dilated) fire regions. Returns a uint8 mask (0 / 255).
        """
        S = hsv[:, :, 1]
        V = hsv[:, :, 2]

        if motion_mask is not None and motion_mask.size > 0:
            dilated_motion = cv2.dilate(
                motion_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1
            )
            cond_motion = dilated_motion > 0
        else:
            cond_motion = np.ones(S.shape, dtype=bool)

        cond_sat = S <= self.hsv_s_max
        cond_val = (V >= self.hsv_v_min) & (V <= self.hsv_v_max)
        smoke_pixels = cond_motion & cond_sat & cond_val

        if fire_rois:
            H, W = S.shape[:2]
            m = self.fire_exclusion_margin
            for roi in fire_rois:
                try:
                    x, y, w, h = int(roi.x), int(roi.y), int(roi.w), int(roi.h)
                except AttributeError:
                    continue
                smoke_pixels[max(0, y - m) : min(H, y + h + m), max(0, x - m) : min(W, x + w + m)] = False

        return smoke_pixels.astype(np.uint8) * 255

    # ------------------------------------------------------------------
    # ROI filters
    # ------------------------------------------------------------------
    def _is_static_ghost(self, region_px: np.ndarray) -> bool:
        """
        Smoke keeps churning; a stopped object (or a ghost left by a stale background) does not.
        Frames are blurred first so sensor noise does not look like motion. With too little
        history the region is given the benefit of the doubt.
        """
        if len(self._blur_hist) < self.turbulence_lag + 1:
            return False
        cur = self._blur_hist[-1]
        old = self._blur_hist[0]
        sel = region_px > 0
        if not sel.any():
            return False
        # History is uint8: widen before subtracting to avoid wrap-around.
        diff = np.abs(cur[sel].astype(np.int16) - old[sel].astype(np.int16))
        return float(diff.mean()) < self.static_mean_diff

    def _has_solid_boundary(
        self,
        diff_u8: np.ndarray,
        motion_mask: Optional[np.ndarray],
        region_px: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        diff_signed: Optional[np.ndarray] = None,
        i_blur: Optional[np.ndarray] = None,
        b_blur: Optional[np.ndarray] = None,
        cand_mask: Optional[np.ndarray] = None,
        mc_labels: Optional[np.ndarray] = None,
        mc_stats: Optional[np.ndarray] = None,
        fire_excl_mask: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Solid moving objects (people, doors, curtains, vehicles) leave sharp step edges in the
        foreground layer |I - B| (or introduce sharp new edges inside I not present in B);
        smoke leaves a soft ramp. Checks the full outer boundary of overlapping motion-mask
        components (so large solid objects whose interior blocks confirm cannot hide their outer
        silhouette), while excluding collinearly attenuated static background edges.
        """
        if motion_mask is None or motion_mask.size == 0:
            return False
        H, W = diff_u8.shape[:2]

        if mc_labels is not None and mc_stats is not None:
            overlap_ids = [int(i) for i in np.unique(mc_labels[region_px > 0]) if i > 0]
            if not overlap_ids:
                return False
            x1 = min([max(0, x - 4)] + [max(0, int(mc_stats[i, cv2.CC_STAT_LEFT]) - 4) for i in overlap_ids])
            y1 = min([max(0, y - 4)] + [max(0, int(mc_stats[i, cv2.CC_STAT_TOP]) - 4) for i in overlap_ids])
            x2 = max(
                [min(W, x + w + 4)]
                + [min(W, int(mc_stats[i, cv2.CC_STAT_LEFT] + mc_stats[i, cv2.CC_STAT_WIDTH]) + 4) for i in overlap_ids]
            )
            y2 = max(
                [min(H, y + h + 4)]
                + [min(H, int(mc_stats[i, cv2.CC_STAT_TOP] + mc_stats[i, cv2.CC_STAT_HEIGHT]) + 4) for i in overlap_ids]
            )
            obj_mask = np.isin(mc_labels[y1:y2, x1:x2], overlap_ids).astype(np.uint8) * 255
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            roi_bound = cv2.subtract(cv2.dilate(obj_mask, k), cv2.erode(obj_mask, k))
            if fire_excl_mask is not None:
                roi_bound[fire_excl_mask[y1:y2, x1:x2]] = 0
            if x1 == 0:
                roi_bound[:, :4] = 0
            if y1 == 0:
                roi_bound[:4, :] = 0
            if x2 == W:
                roi_bound[:, -4:] = 0
            if y2 == H:
                roi_bound[-4:, :] = 0
            edge_pixels = roi_bound > 0
        else:
            x1, y1 = max(0, x - 16), max(0, y - 16)
            x2, y2 = min(W, x + w + 16), min(H, y + h + 16)
            roi_motion = motion_mask[y1:y2, x1:x2]
            if np.count_nonzero(roi_motion) < 25:
                return False
            closed_motion = cv2.morphologyEx(
                roi_motion, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            )
            ext_contours, _ = cv2.findContours(closed_motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled_motion = np.zeros_like(roi_motion)
            cv2.drawContours(filled_motion, ext_contours, -1, 255, -1)
            k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            roi_bound = cv2.subtract(cv2.dilate(filled_motion, k), cv2.erode(filled_motion, k))
            if x1 == 0:
                roi_bound[:, :4] = 0
            if y1 == 0:
                roi_bound[:4, :] = 0
            if x2 == W:
                roi_bound[:, -4:] = 0
            if y2 == H:
                roi_bound[-4:, :] = 0
            near = cv2.dilate(
                region_px[y1:y2, x1:x2], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
            )
            edge_pixels = (roi_bound > 0) & (near > 0)

        if int(np.count_nonzero(edge_pixels)) < 15:
            return False

        roi_d = diff_u8[y1:y2, x1:x2]
        grad_src = diff_signed[y1:y2, x1:x2] if diff_signed is not None else roi_d
        gx = cv2.Sobel(grad_src, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(grad_src, cv2.CV_32F, 0, 1, ksize=3)
        gmag = cv2.magnitude(gx, gy)
        canny = cv2.Canny(roi_d, 40, 120)

        fg_edge_pixels = edge_pixels
        if i_blur is not None and b_blur is not None:
            roi_i = i_blur[y1:y2, x1:x2]
            roi_b = b_blur[y1:y2, x1:x2]
            gxi = cv2.Sobel(roi_i, cv2.CV_32F, 1, 0, ksize=3)
            gyi = cv2.Sobel(roi_i, cv2.CV_32F, 0, 1, ksize=3)
            gxb = cv2.Sobel(roi_b, cv2.CV_32F, 1, 0, ksize=3)
            gyb = cv2.Sobel(roi_b, cv2.CV_32F, 0, 1, ksize=3)
            gi = cv2.magnitude(gxi, gyi)
            gb = cv2.magnitude(gxb, gyb)

            # Check internal new sharp edges created inside the region (e.g. clothing seams, car details)
            reg_sub = region_px[y1:y2, x1:x2] > 0
            if np.any(reg_sub):
                new_sharp = (gi[reg_sub] > 55.0) & (gi[reg_sub] > 1.5 * gb[reg_sub] + 15.0)
                if float(np.mean(new_sharp)) > 0.04:
                    return True

            cos_sim = (gxi * gxb + gyi * gyb) / (gi * gb + 1e-6)
            collinear_bg = (gi > 8.0) & (gb > 1.35 * gi) & (cos_sim > 0.90)
            masked_edges = edge_pixels & ~collinear_bg
            if int(np.count_nonzero(masked_edges)) >= 15:
                fg_edge_pixels = masked_edges

        n_edge = int(np.count_nonzero(fg_edge_pixels))
        b_gmag = gmag[fg_edge_pixels]
        p90 = float(np.percentile(b_gmag, 90))
        mean_g = float(np.mean(b_gmag))
        canny_ratio = float(np.count_nonzero(canny[fg_edge_pixels]) / n_edge)

        # (a) absolute test (original thresholds, measured on foreground difference)
        absolute = (p90 > self.max_boundary_sharpness and canny_ratio > self.max_boundary_canny_ratio) or (
            mean_g > 35.0 and canny_ratio > self.max_boundary_canny_ratio
        )

        # (b) relative test: an absolute gradient threshold misses low-contrast objects
        # (e.g. a grey shirt in front of a grey wall). Dividing by the local foreground
        # amplitude measures edge WIDTH instead: ~1-2 px for solids, many px for smoke.
        amp = cv2.dilate(roi_d, np.ones((11, 11), np.uint8)).astype(np.float32)
        ratio = b_gmag / np.maximum(amp[fg_edge_pixels], 22.0)
        relative = float(np.mean(ratio > self.max_edge_sharpness_ratio)) > self.solid_edge_fraction

        return bool(absolute or relative)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def detect(
        self,
        i_gray: Any,
        b_gray: Optional[np.ndarray] = None,
        hsv: Optional[np.ndarray] = None,
        motion_mask: Optional[np.ndarray] = None,
        candidate_rois: Optional[Any] = None,
        **kwargs: Any,
    ) -> SmokeDetectionResult:
        """
        Run the smoke pipeline on one frame.

        Accepts either a PreprocessedFrame (has .gray / .background_gray / .hsv / .motion_mask)
        or the raw arrays. `candidate_rois` are the FIRE candidate ROIs (objects with x, y, w, h);
        their area is excluded from the smoke candidates.
        """
        if hasattr(i_gray, "gray"):
            prep = i_gray
            return self.detect(
                i_gray=prep.gray,
                b_gray=prep.background_gray,
                hsv=prep.hsv,
                motion_mask=prep.motion_mask,
                candidate_rois=candidate_rois,
            )
        if b_gray is None or hsv is None:
            raise ValueError("detect() needs b_gray and hsv when called with raw arrays.")

        h, w = i_gray.shape[:2]
        bs = self.block_size
        rows, cols = h // bs, w // bs
        block_area = float(bs * bs)

        mm: Optional[np.ndarray] = None
        if motion_mask is not None and motion_mask.size > 0:
            mm = motion_mask if motion_mask.dtype == np.uint8 else (motion_mask > 0).astype(np.uint8) * 255

        if rows == 0 or cols == 0:
            return SmokeDetectionResult(
                False, [], np.zeros((h, w), np.uint8), np.zeros((h, w), np.uint8), 0.0, 0.0, 0, [], {}
            )

        # Reset temporal state if the stream geometry changed
        if self._state_shape != (h, w) or self._block_hits is None or self._solid_ttl is None:
            self._block_hits = np.zeros((rows, cols), dtype=np.int32)
            self._solid_ttl = np.zeros((rows, cols), dtype=np.int32)
            self._blur_hist.clear()
            self._state_shape = (h, w)

        gray_f = i_gray.astype(np.float32)
        bg_f = b_gray.astype(np.float32)

        # 1. Candidate pixels (colour + motion, fire excluded)
        fire_rois = candidate_rois if self.exclude_fire_regions else None
        smoke_cand_mask = self.detect_candidate_pixels(hsv, mm, fire_rois)
        cand_view = self._blocks((smoke_cand_mask > 0).astype(np.float32), rows, cols)
        coverage = cand_view.mean(axis=(1, 3))
        cand_blocks = coverage >= self.block_candidate_coverage

        # 2. Block statistics (vectorised)
        zeros = np.zeros((rows, cols), dtype=np.float32)
        wedr, cdr, ncdr = zeros.copy(), zeros.copy(), zeros.copy()
        e_cur = np.zeros((rows, cols), dtype=np.float64)
        e_bg = np.zeros((rows, cols), dtype=np.float64)
        std_c, std_b = zeros.copy(), zeros.copy()
        valid = np.zeros((rows, cols), dtype=bool)
        raw_verified = np.zeros((rows, cols), dtype=bool)

        if cand_blocks.any():
            e_cur = self._high_energy_map(gray_f, rows, cols, only=cand_blocks)
            e_bg = self._high_energy_map(bg_f, rows, cols, only=cand_blocks)
            if self.contrast_hp_sigma > 0:
                cur_c = gray_f - cv2.GaussianBlur(gray_f, (0, 0), self.contrast_hp_sigma)
                bg_c = bg_f - cv2.GaussianBlur(bg_f, (0, 0), self.contrast_hp_sigma)
            else:
                cur_c, bg_c = gray_f, bg_f
            mean_c = self._blocks(gray_f, rows, cols).mean(axis=(1, 3))
            mean_b = self._blocks(bg_f, rows, cols).mean(axis=(1, 3))
            std_c = self._blocks(cur_c, rows, cols).std(axis=(1, 3))
            std_b = self._blocks(bg_c, rows, cols).std(axis=(1, 3))

            # Skip blocks whose background has no texture to be obscured
            # (threshold is above the sensor-noise floor, see __init__)
            valid = cand_blocks & (e_bg >= self._min_bg_energy)

            wedr = (1.0 - e_cur / (e_bg + 1e-6)).astype(np.float32)
            cdr = (1.0 - std_c / (std_b + 1e-6)).astype(np.float32)
            cv_c = std_c / (mean_c + 1.0)
            cv_b = std_b / (mean_b + 1.0)
            ncdr = (1.0 - cv_c / (cv_b + 1e-6)).astype(np.float32)

            raw_verified = (
                valid
                & (wedr >= self.wedr_threshold)
                & (wedr <= self.wedr_max)
                & (cdr >= self.cdr_threshold)
                & (ncdr >= self.ncdr_threshold)
            )

        # 3. Leaky per-block hit counter -> confirmed blocks
        assert self._block_hits is not None
        self._block_hits = np.where(
            raw_verified,
            np.minimum(self._block_hits + 1, self._hit_cap),
            np.maximum(self._block_hits - 1, 0),
        ).astype(np.int32)
        assert self._solid_ttl is not None
        held_as_solid = self._solid_ttl > 0
        confirmed = raw_verified & (self._block_hits >= self.block_min_hits) & ~held_as_solid
        self._solid_ttl = np.maximum(self._solid_ttl - 1, 0)

        if self.filter_solid_objects:
            # Blur in float32, then round and store as uint8 (see _blur_hist note in __init__).
            blurred = cv2.GaussianBlur(gray_f, (0, 0), self.static_blur_sigma)
            self._blur_hist.append(cv2.convertScaleAbs(blurred))

        debug: Dict[str, int] = {
            "candidate_blocks": int(cand_blocks.sum()),
            "valid_blocks": int(valid.sum()),
            "raw_verified_blocks": int(raw_verified.sum()),
            "confirmed_blocks": int(confirmed.sum()),
            "rejected_small": 0,
            "rejected_static": 0,
            "rejected_solid": 0,
        }

        # 4. Group confirmed blocks into ROIs and apply the ROI filters
        block_grid = confirmed.astype(np.uint8) * 255
        smoke_rois: List[SmokeROI] = []
        diff_u8: Optional[np.ndarray] = None
        diff_signed: Optional[np.ndarray] = None
        i_blur: Optional[np.ndarray] = None
        b_blur: Optional[np.ndarray] = None
        mc_labels: Optional[np.ndarray] = None
        mc_stats: Optional[np.ndarray] = None
        fire_excl_mask: Optional[np.ndarray] = None

        if confirmed.any():
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                block_grid, connectivity=8
            )
            for label_id in range(1, num_labels):
                comp = labels == label_id
                num_blocks = int(stats[label_id, cv2.CC_STAT_AREA])

                if num_blocks < self.min_smoke_blocks:
                    block_grid[comp] = 0
                    debug["rejected_small"] += 1
                    continue

                grid_x = int(stats[label_id, cv2.CC_STAT_LEFT])
                grid_y = int(stats[label_id, cv2.CC_STAT_TOP])
                grid_w = int(stats[label_id, cv2.CC_STAT_WIDTH])
                grid_h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
                roi_x, roi_y = grid_x * bs, grid_y * bs
                roi_w, roi_h = grid_w * bs, grid_h * bs

                if self.filter_solid_objects:
                    region_px = np.zeros((h, w), dtype=np.uint8)
                    region_px[: rows * bs, : cols * bs] = np.kron(
                        comp.astype(np.uint8), np.ones((bs, bs), dtype=np.uint8)
                    )

                    if self._is_static_ghost(region_px):
                        block_grid[comp] = 0
                        debug["rejected_static"] += 1
                        continue

                    if diff_u8 is None:
                        i_blur = cv2.GaussianBlur(gray_f, (0, 0), 1.0)
                        b_blur = cv2.GaussianBlur(bg_f, (0, 0), 1.0)
                        diff_signed = i_blur - b_blur
                        diff_u8 = cv2.convertScaleAbs(diff_signed)
                        if mm is not None:
                            mm_eval = mm.copy()
                            if fire_rois:
                                fire_excl_mask = np.zeros((h, w), dtype=bool)
                                m_f = self.fire_exclusion_margin
                                for f_roi in fire_rois:
                                    try:
                                        fx, fy, fw, fh = int(f_roi.x), int(f_roi.y), int(f_roi.w), int(f_roi.h)
                                    except AttributeError:
                                        continue
                                    y_a, y_b = max(0, fy - m_f), min(h, fy + fh + m_f)
                                    x_a, x_b = max(0, fx - m_f), min(w, fx + fw + m_f)
                                    mm_eval[y_a:y_b, x_a:x_b] = 0
                                    fire_excl_mask[y_a:y_b, x_a:x_b] = True
                            closed_mm = cv2.morphologyEx(
                                mm_eval,
                                cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                            )
                            ext_cnts, _ = cv2.findContours(
                                closed_mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                            )
                            filled_mm = np.zeros_like(mm_eval)
                            cv2.drawContours(filled_mm, ext_cnts, -1, 255, -1)
                            _, mc_labels, mc_stats, _ = cv2.connectedComponentsWithStats(
                                filled_mm, connectivity=8
                            )
                    if self._has_solid_boundary(
                        diff_u8,
                        mm,
                        region_px,
                        roi_x,
                        roi_y,
                        roi_w,
                        roi_h,
                        diff_signed=diff_signed,
                        i_blur=i_blur,
                        b_blur=b_blur,
                        cand_mask=smoke_cand_mask,
                        mc_labels=mc_labels,
                        mc_stats=mc_stats,
                        fire_excl_mask=fire_excl_mask,
                    ):
                        block_grid[comp] = 0
                        self._solid_ttl[comp] = self.solid_reject_hold
                        debug["rejected_solid"] += 1
                        continue

                cx = float(centroids[label_id][0] * bs + bs / 2.0)
                cy = float(centroids[label_id][1] * bs + bs / 2.0)
                smoke_rois.append(
                    SmokeROI(
                        x=roi_x,
                        y=roi_y,
                        w=roi_w,
                        h=roi_h,
                        area=float(num_blocks * block_area),
                        num_blocks=num_blocks,
                        mean_wedr=float(wedr[comp].mean()),
                        mean_cdr=float(cdr[comp].mean()),
                        centroid=(cx, cy),
                    )
                )

        smoke_rois.sort(key=lambda r: r.area, reverse=True)

        # 5. Final masks / metrics (only blocks that survived every filter)
        final_blocks = block_grid > 0
        verified_mask = np.zeros((h, w), dtype=np.uint8)
        if final_blocks.any():
            verified_mask[: rows * bs, : cols * bs] = np.kron(
                final_blocks.astype(np.uint8) * 255, np.ones((bs, bs), dtype=np.uint8)
            )

        block_metrics: List[SmokeBlockMetric] = []
        for r, c in np.argwhere(valid):
            block_metrics.append(
                SmokeBlockMetric(
                    row=int(r),
                    col=int(c),
                    x=int(c * bs),
                    y=int(r * bs),
                    wedr=float(wedr[r, c]),
                    cdr=float(cdr[r, c]),
                    e_high_current=float(e_cur[r, c]),
                    e_high_background=float(e_bg[r, c]),
                    std_current=float(std_c[r, c]),
                    std_background=float(std_b[r, c]),
                    candidate_ratio=float(coverage[r, c]),
                    is_smoke=bool(final_blocks[r, c]),
                    ncdr=float(ncdr[r, c]),
                )
            )

        if smoke_rois:
            avg_wedr = float(np.mean([r.mean_wedr for r in smoke_rois]))
            avg_cdr = float(np.mean([r.mean_cdr for r in smoke_rois]))
        else:
            avg_wedr = 0.0
            avg_cdr = 0.0

        self.prev_gray = i_gray.copy()

        return SmokeDetectionResult(
            has_smoke=len(smoke_rois) > 0,
            smoke_rois=smoke_rois,
            smoke_mask=verified_mask,
            smoke_cand_pixel_mask=smoke_cand_mask,
            avg_wedr=avg_wedr,
            avg_cdr=avg_cdr,
            verified_blocks_count=int(final_blocks.sum()),
            block_metrics=block_metrics,
            debug=debug,
        )
