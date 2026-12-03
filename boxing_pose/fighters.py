"""Resolve the identities of two selected fighters in recorded video."""

from dataclasses import dataclass

import numpy as np

from .appearance import Appearance, appearance_distance, extract_appearance


_MAX_APPEARANCE_DISTANCE = 0.47
_IDENTITY_MARGIN = 0.10
_CANDIDATE_MARGIN = 0.06
_OVERLAP_IOU = 0.35
_MAX_BRIDGE_SECONDS = 0.45
_BRIDGE_DISTANCE = 0.32  # Displacement in widths/heights of the expected box.


@dataclass
class FighterFrame:
    keypoints: np.ndarray
    scores: np.ndarray
    boxes: np.ndarray
    appearance_costs: np.ndarray
    allowed: np.ndarray | None = None


def prepare_fighter_frame(
    image: np.ndarray,
    keypoints: np.ndarray,
    scores: np.ndarray,
    boxes: np.ndarray,
    references: tuple[list[Appearance], list[Appearance]],
    ring: np.ndarray | None = None,
) -> FighterFrame:
    boxes = np.asarray(boxes, dtype=np.float32)
    valid_boxes = np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    allowed = valid_boxes & (scores >= 0.3).any(axis=1)
    costs = np.full((2, len(boxes)), np.inf, dtype=np.float32)
    if ring is not None:
        import cv2

        for index in np.flatnonzero(allowed & (scores[:, 15:17] >= 0.45).all(axis=1)):
            # Use two confident ankles. When the feet are obscured, let
            # appearance and temporal continuity decide.
            if all(cv2.pointPolygonTest(ring, tuple(map(float, foot)), True) < -8
                   for foot in keypoints[index, 15:17]):
                allowed[index] = False

    for index in np.flatnonzero(allowed):
        appearance = extract_appearance(image, keypoints[index], scores[index], boxes[index])
        for fighter, samples in enumerate(references):
            distances = [appearance_distance(appearance, sample) for sample in samples]
            costs[fighter, index] = min((d for d in distances if d is not None), default=np.inf)
    return FighterFrame(keypoints, scores, boxes, costs, allowed)


def _overlapping(boxes: np.ndarray) -> np.ndarray:
    sizes = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    corners = np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    corners -= np.maximum(boxes[:, None, :2], boxes[None, :, :2])
    intersections = np.maximum(corners, 0).prod(axis=-1)
    unions = sizes[:, None] + sizes[None, :] - intersections
    overlap = intersections > _OVERLAP_IOU * unions
    np.fill_diagonal(overlap, False)
    return overlap.any(axis=1)


def _clear_choice(costs: np.ndarray, margin: float) -> int:
    candidates = np.flatnonzero(np.isfinite(costs))
    if not len(candidates):
        return -1
    ranked = candidates[np.argsort(costs[candidates])]
    if len(ranked) > 1 and costs[ranked[1]] - costs[ranked[0]] < margin:
        return -1
    return int(ranked[0])


def assign_fighters(
    frames: list[FighterFrame], anchors: dict[int, tuple[int, int]], fps: float
) -> list[dict[int, tuple[np.ndarray, np.ndarray]]]:
    """Assign IDs 0 and 1 with fixed references and short, two-sided gap recovery."""
    assignments = np.full((len(frames), 2), -1, dtype=int)
    reference_sizes = np.array([
        [frames[index].boxes[pick, 3] - frames[index].boxes[pick, 1] for pick in picks]
        for index, picks in anchors.items() if index < len(frames)
    ])
    min_height, max_height = np.zeros(2), np.full(2, np.inf)
    if reference_sizes.size:
        # Screen out much smaller spectators. References from different
        # distances give a wider range for the boxers' apparent size.
        min_height = 0.63 * reference_sizes.min(axis=0)
        max_height = 1.65 * reference_sizes.max(axis=0)
    for frame_index, frame in enumerate(frames):
        if frame_index in anchors:
            assignments[frame_index] = anchors[frame_index]
            continue
        costs = frame.appearance_costs
        overlaps = _overlapping(frame.boxes)
        heights = frame.boxes[:, 3] - frame.boxes[:, 1]
        visible = (frame.scores >= 0.3).any(axis=1)
        for fighter in range(2):
            own, rival = costs[fighter], costs[1 - fighter]
            margin = _IDENTITY_MARGIN + 0.05 * overlaps
            eligible = (
                visible & np.isfinite(rival)
                & (own <= _MAX_APPEARANCE_DISTANCE)
                & (own + margin < rival)
            )
            eligible &= (heights >= min_height[fighter]) & (heights <= max_height[fighter])
            if frame.allowed is not None:
                eligible &= frame.allowed
            assignments[frame_index, fighter] = _clear_choice(
                np.where(eligible, own, np.inf), _CANDIDATE_MARGIN
            )

    # A confident observation on each side can recover a short gap. It
    # predicts where to look for a detection and never supplies pose data.
    max_gap = round(_MAX_BRIDGE_SECONDS * fps)
    expected = np.full((len(frames), 2, 4), np.nan, dtype=np.float32)
    for fighter in range(2):
        seen = np.flatnonzero(assignments[:, fighter] >= 0)
        for left, right in zip(seen, seen[1:]):
            if not 1 < right - left <= max_gap + 1:
                continue
            start = frames[left].boxes[assignments[left, fighter]]
            end = frames[right].boxes[assignments[right, fighter]]
            fractions = (np.arange(left + 1, right) - left) / (right - left)
            expected[left + 1:right, fighter] = start + fractions[:, None] * (end - start)

    for frame_index in np.flatnonzero(np.isfinite(expected).any(axis=(1, 2))):
        frame = frames[frame_index]
        if not len(frame.boxes):
            continue
        current = assignments[frame_index]
        candidates = np.full((2, len(frame.boxes)), np.inf)
        allowed = (frame.scores >= 0.3).any(axis=1) & ~_overlapping(frame.boxes)
        if frame.allowed is not None:
            allowed &= frame.allowed
        centers = (frame.boxes[:, :2] + frame.boxes[:, 2:]) / 2
        heights = frame.boxes[:, 3] - frame.boxes[:, 1]
        for fighter in range(2):
            box = expected[frame_index, fighter]
            if not np.isfinite(box).all():
                continue
            own, rival = frame.appearance_costs[fighter], frame.appearance_costs[1 - fighter]
            favors_rival = (rival <= _MAX_APPEARANCE_DISTANCE) & (rival + _IDENTITY_MARGIN < own)
            size = box[2:] - box[:2]
            distance = np.linalg.norm((centers - (box[:2] + box[2:]) / 2) / size, axis=1)
            comparable_height = (heights >= 0.63 * size[1]) & (heights <= 1.65 * size[1])
            candidates[fighter] = np.where(
                allowed & ~favors_rival & comparable_height & (distance <= _BRIDGE_DISTANCE),
                distance, np.inf
            )
        candidates[:, current[current >= 0]] = np.inf
        shared = np.isfinite(candidates).all(axis=0)
        for fighter in range(2):
            if current[fighter] < 0:
                current[fighter] = _clear_choice(np.where(shared, np.inf, candidates[fighter]), 0.12)

    return [
        {
            fighter: (frame.keypoints[index], frame.scores[index])
            for fighter, index in enumerate(assigned)
            if index >= 0 and (frame.scores[index] >= 0.3).any()
        }
        for frame, assigned in zip(frames, assignments)
    ]
