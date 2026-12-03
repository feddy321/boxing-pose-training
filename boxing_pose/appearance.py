"""Compare helmet and jersey colors using reliable COCO-17 landmarks."""

from __future__ import annotations

import cv2
import numpy as np


Appearance = tuple[np.ndarray | None, np.ndarray | None]
_MIN_JOINT_SCORE = 0.5
_HUE_BINS = 12
_SATURATION_BINS = 3
_NEUTRAL_BINS = 4


def _color_histogram(
    frame: np.ndarray, center: np.ndarray, half_size: tuple[float, float], box: np.ndarray
) -> np.ndarray | None:
    half_width, half_height = half_size
    height, width = frame.shape[:2]
    x1, y1 = np.ceil(np.maximum(center - half_size, np.maximum(box[:2], [0, 0]))).astype(int)
    x2, y2 = np.ceil(np.minimum(center + half_size, np.minimum(box[2:], [width, height]))).astype(int)
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    if (x2 - x1) * (y2 - y1) < 0.55 * (4 * half_width * half_height):
        return None

    # Elliptical weighting avoids most background pixels around the landmark.
    x = (np.arange(x1, x2) - center[0]) / half_width
    y = (np.arange(y1, y2) - center[1]) / half_height
    weights = np.maximum(0, 1 - y[:, None] ** 2 - x[None, :] ** 2)
    if weights.sum() <= 0:
        return None

    hsv = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2HSV).astype(np.int32)
    hue, saturation, value = hsv.transpose(2, 0, 1)
    # Red straddles the end of OpenCV's circular hue range. Put both
    # ends in the same bin. Dark and gray pixels use brightness instead.
    hue_bin = ((hue + 180 // (2 * _HUE_BINS)) * _HUE_BINS // 180) % _HUE_BINS
    saturation_bin = saturation * _SATURATION_BINS // 256
    color_bin = hue_bin * _SATURATION_BINS + saturation_bin
    neutral_bin = _HUE_BINS * _SATURATION_BINS + value * _NEUTRAL_BINS // 256
    bins = np.where((saturation >= 45) & (value >= 45), color_bin, neutral_bin)
    histogram = np.bincount(
        bins.ravel(), weights=weights.ravel(), minlength=_HUE_BINS * _SATURATION_BINS + _NEUTRAL_BINS
    )
    return np.sqrt(histogram / histogram.sum())


def extract_appearance(
    frame: np.ndarray, keypoints: np.ndarray, scores: np.ndarray, box: np.ndarray
) -> Appearance:
    """Return the head and torso descriptors, with None for uncertain crops."""
    box = np.asarray(box)
    if not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
        return None, None
    height = box[3] - box[1]
    visible = (scores >= _MIN_JOINT_SCORE) & np.isfinite(keypoints).all(axis=1)
    visible &= ((keypoints >= box[:2]) & (keypoints <= box[2:])).all(axis=1)

    head = None
    face_points = keypoints[:5][visible[:5]]
    if len(face_points) >= 2 and np.ptp(face_points, axis=0).max() <= 0.20 * height:
        # Shift the center above the facial points to sample the headguard.
        center = np.median(face_points, axis=0) - [0, 0.034 * height]
        head = _color_histogram(frame, center, (0.072 * height, 0.057 * height), box)

    torso = None
    if visible[[5, 6, 11, 12]].all():
        shoulders = keypoints[[5, 6]].mean(axis=0)
        hips = keypoints[[11, 12]].mean(axis=0)
        torso_height = hips[1] - shoulders[1]
        if torso_height >= 0.10 * height:
            center = shoulders + 0.40 * (hips - shoulders)
            shoulder_width = abs(keypoints[5, 0] - keypoints[6, 0])
            half_width = np.clip(0.4 * shoulder_width, 0.038 * height, 0.092 * height)
            torso = _color_histogram(frame, center, (half_width, 0.24 * torso_height), box)
    return head, torso


def appearance_distance(first: Appearance, second: Appearance) -> float | None:
    """Weighted Hellinger distance for the regions present in both detections."""
    total, weight = 0.0, 0.0
    for a, b, part_weight in zip(first, second, (0.60, 0.40)):
        if a is not None and b is not None:
            total += part_weight * np.linalg.norm(a - b) / np.sqrt(2)
            weight += part_weight
    return float(np.clip(total / weight, 0.0, 1.0)) if weight else None
