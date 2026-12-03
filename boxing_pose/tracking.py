"""Track person detections across video frames using boxes and pose landmarks.

This is a prototype, not a re-identification model. Long occlusions, identical
overlapping poses, camera cuts, and abrupt motion can still switch identities.
The tracker never returns a predicted pose as an observed detection.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


_TORSO = np.array([5, 6, 11, 12])  # COCO: shoulders and hips.
_MAX_BOX_DISTANCE = 1.0  # Center displacement in box-width/height units.
_POSE_WEIGHT = 0.25


@dataclass
class _Track:
    keypoints: np.ndarray
    scores: np.ndarray
    velocity: np.ndarray
    box: np.ndarray | None = None
    box_velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    missing: int = 0
    observations: int = 1


class PoseTracker:
    """Assign persistent, increasing integer IDs to COCO-17 detections.

    ``update`` must be called once per processed frame, including empty frames.
    ``max_missing`` counts calls without an observation, not wall-clock time.
    With detector boxes, center distance gates each match, and pose distance
    gives nearby matches a bounded adjustment. Without a box for either
    observation, ``max_distance`` gates matches in torso-size units.

    Non-finite coordinates or scores are treated as invisible joints and
    returned as coordinates [0, 0] with score 0. A box can keep an ID active
    when no joint is confident. Only frames with confident joints export a
    pose. Input arrays are never modified.
    """

    def __init__(
        self,
        max_missing: int = 15,
        min_score: float = 0.3,
        max_distance: float = 2.0,
    ) -> None:
        if not isinstance(max_missing, (int, np.integer)) or max_missing < 0:
            raise ValueError("max_missing must be a non-negative integer")
        if not np.isfinite(min_score) or not 0 <= min_score <= 1:
            raise ValueError("min_score must be between 0 and 1")
        if not np.isfinite(max_distance) or max_distance <= 0:
            raise ValueError("max_distance must be finite and positive")
        self.max_missing = int(max_missing)
        self.min_score = float(min_score)
        self.max_distance = float(max_distance)
        self._tracks: dict[int, _Track] = {}
        self._next_id = 0

    def _visible(self, scores: np.ndarray) -> np.ndarray:
        return (scores >= self.min_score) & (scores > 0)

    def _common(self, first: np.ndarray, second: np.ndarray) -> np.ndarray:
        common = self._visible(first) & self._visible(second)
        torso = _TORSO[common[_TORSO]]
        return torso if len(torso) else np.flatnonzero(common)

    def _scale(self, keypoints: np.ndarray, scores: np.ndarray) -> float:
        visible = self._visible(scores)
        joints = _TORSO[visible[_TORSO]]
        if len(joints) < 2:
            joints = np.flatnonzero(visible)
        if len(joints) < 2:
            # A single joint cannot provide a body scale.
            return 1.0
        points = keypoints[joints]
        distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
        return max(float(distances.max()), 1e-6)

    def _pose_distance(
        self, track: _Track, keypoints: np.ndarray, scores: np.ndarray, min_joints: int = 1
    ) -> float:
        joints = self._common(track.scores, scores)
        if len(joints) < min_joints:
            return np.inf
        prediction = track.keypoints[joints] + track.velocity * (track.missing + 1)
        displacement = keypoints[joints] - prediction
        scale = max(
            self._scale(track.keypoints, track.scores),
            self._scale(keypoints, scores),
        )
        center_distance = np.linalg.norm(displacement.mean(axis=0)) / scale
        pose_distance = np.linalg.norm(displacement, axis=1).mean() / scale
        return float(0.7 * center_distance + 0.3 * pose_distance)

    @staticmethod
    def _box_center(box: np.ndarray) -> np.ndarray:
        return (box[:2] + box[2:]) / 2

    def _match_distance(
        self, track: _Track, keypoints: np.ndarray, scores: np.ndarray,
        box: np.ndarray | None,
    ) -> float:
        if track.box is None or box is None:
            pose_distance = self._pose_distance(track, keypoints, scores)
            return pose_distance / self.max_distance if pose_distance <= self.max_distance else np.inf

        # Use the mean width and height of the two boxes so the same pixel
        # displacement means less for a larger person in the image.
        size = ((track.box[2:] - track.box[:2]) + (box[2:] - box[:2])) / 2
        offset = (self._box_center(box) - self._box_center(track.box)) / size
        # Limit extrapolation so jitter in a detector box cannot move the
        # predicted center arbitrarily far during a dropout.
        horizon = min(track.missing + 1, 3)
        movement = np.clip(track.box_velocity * horizon / size, -0.5, 0.5)
        box_distance = 0.25 * np.linalg.norm(offset) + 0.75 * np.linalg.norm(offset - movement)
        if box_distance > _MAX_BOX_DISTANCE:
            return np.inf

        pose_distance = self._pose_distance(track, keypoints, scores, min_joints=2)
        # A missing joint comparison gets a neutral cost. Even an unreliable
        # pose can only adjust the score by a fraction of a box's width/height.
        pose_cost = min(pose_distance / self.max_distance, 1.0) if np.isfinite(pose_distance) else 0.5
        return float(box_distance + _POSE_WEIGHT * pose_cost)

    @staticmethod
    def _validate_boxes(boxes: np.ndarray | None, count: int) -> list[np.ndarray | None]:
        if boxes is None:
            return [None] * count
        boxes = np.asarray(boxes, dtype=np.float64)
        if count == 0 and boxes.shape == (0,):
            boxes = boxes.reshape(0, 4)
        if boxes.shape != (count, 4):
            raise ValueError("boxes must have shape (N, 4), one [x1, y1, x2, y2] box per pose")
        valid = np.isfinite(boxes).all(axis=1) & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        return [box.copy() if usable else None for box, usable in zip(boxes, valid)]

    @staticmethod
    def _validate(
        keypoints: np.ndarray, scores: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        try:
            keypoints = np.array(keypoints, dtype=np.float64, copy=True)
            scores = np.array(scores, dtype=np.float64, copy=True)
        except (ValueError, TypeError) as exc:
            raise ValueError("keypoints and scores must be numeric arrays") from exc
        if keypoints.ndim != 3 or keypoints.shape[1:] != (17, 2):
            raise ValueError("keypoints must have shape (N, 17, 2)")
        if scores.shape != keypoints.shape[:2]:
            raise ValueError("scores must have shape (N, 17)")
        invalid = ~np.isfinite(keypoints).all(axis=-1) | ~np.isfinite(scores)
        keypoints[invalid] = 0.0
        scores[invalid] = 0.0
        np.clip(scores, 0.0, 1.0, out=scores)
        return keypoints, scores

    def update(
        self, keypoints: np.ndarray, scores: np.ndarray, boxes: np.ndarray | None = None
    ) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Return only this frame's observed poses, keyed by persistent ID.

        Empty input has shape ``(0, 17, 2)`` and scores ``(0, 17)``. Invalid
        shapes raise ``ValueError`` without aging or otherwise changing tracks.
        If supplied, ``boxes`` has one [x1, y1, x2, y2] row per detection.
        Returned arrays are copies: callers cannot mutate tracker state.
        """
        keypoints, scores = self._validate(keypoints, scores)
        validated_boxes = self._validate_boxes(boxes, len(keypoints))
        detections = [
            (points, confidence, box, has_pose)
            for points, confidence, box, has_pose in zip(
                keypoints, scores, validated_boxes, self._visible(scores).any(axis=1)
            )
            if has_pose or box is not None
        ]
        track_ids = list(self._tracks)
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        observed: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        if track_ids and detections:
            distances = np.array(
                [
                    [self._match_distance(self._tracks[tid], kp, sc, box)
                     for kp, sc, box, _ in detections]
                    for tid in track_ids
                ]
            )
            feasible = np.isfinite(distances)
            # A rejected edge costs more than every possible feasible edge
            # together, so global assignment first maximizes valid matches.
            max_cost = max(1.0, _MAX_BOX_DISTANCE + _POSE_WEIGHT)
            penalty = (len(track_ids) + len(detections) + 1) * (max_cost + 1)
            rows, columns = linear_sum_assignment(np.where(feasible, distances, penalty))
            for row, column in zip(rows, columns):
                if not feasible[row, column]:
                    continue
                tid = track_ids[row]
                track = self._tracks[tid]
                kp, sc, box, has_pose = detections[column]
                elapsed = track.missing + 1
                joints = self._common(track.scores, sc)
                if len(joints):
                    velocity = (kp[joints] - track.keypoints[joints]).mean(axis=0) / elapsed
                    if track.observations > 1:
                        velocity = 0.75 * velocity + 0.25 * track.velocity
                    track.velocity = velocity
                else:
                    track.velocity.fill(0)

                if track.box is not None and box is not None:
                    track.box_velocity = (self._box_center(box) - self._box_center(track.box)) / elapsed
                else:
                    track.box_velocity.fill(0)

                track.keypoints = kp.copy()
                track.scores = sc.copy()
                track.box = box
                track.missing = 0
                track.observations += 1
                matched_tracks.add(tid)
                matched_detections.add(int(column))
                if has_pose:
                    observed[tid] = (kp.copy(), sc.copy())

        for tid in track_ids:
            if tid in matched_tracks:
                continue
            self._tracks[tid].missing += 1
            if self._tracks[tid].missing > self.max_missing:
                del self._tracks[tid]

        for index, (kp, sc, box, has_pose) in enumerate(detections):
            if index in matched_detections:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _Track(kp.copy(), sc.copy(), np.zeros(2), box)
            if has_pose:
                observed[tid] = (kp.copy(), sc.copy())

        return dict(sorted(observed.items()))
