"""Shared, causal pose features for training and contact inference.

The features describe a *directed* attacker/defender pair. A pose alone is not
evidence of contact; labels must come from a reviewed recording.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

FEATURE_VERSION = "upperbody-pair-v2"
CONFIDENCE_THRESHOLD = 0.25
# Keep COCO indices 0..12: face, shoulders, elbows, wrists and hips.
UPPER_BODY_JOINTS = np.arange(13)
SHOULDER_INDICES = np.array([5, 6])
ELBOW_INDICES = np.array([7, 8])
WRIST_INDICES = np.array([9, 10])
TARGET_INDICES = np.array([0, 1, 2, 3, 4, 5, 6, 11, 12])
# Per joint/person: xy, confidence, visibility, xy velocity.
# Per wrist/target pair: xy offset, distance, validity.
FEATURE_DIM = 2 * len(UPPER_BODY_JOINTS) * 6 + len(WRIST_INDICES) * len(TARGET_INDICES) * 4


def _arrays(archive: Mapping) -> tuple[np.ndarray, ...]:
    try:
        keypoints = np.asarray(archive["keypoints"])
        scores = np.asarray(archive["scores"])
        timestamps = np.asarray(archive["timestamps"], dtype=np.float64)
        track_ids = np.asarray(archive["track_ids"])
    except KeyError as exc:
        raise ValueError(f"Archive de poses incomplète : {exc}") from exc
    if keypoints.ndim != 4 or keypoints.shape[2:] != (17, 2):
        raise ValueError("keypoints doit avoir la forme (T, N, 17, 2).")
    if scores.shape != keypoints.shape[:3]:
        raise ValueError("scores doit avoir la forme (T, N, 17).")
    if timestamps.shape != (len(keypoints),) or len(timestamps) < 2:
        raise ValueError("Au moins deux images horodatées sont nécessaires.")
    if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Les horodatages doivent être finis et strictement croissants.")
    if track_ids.shape != (keypoints.shape[1],) or not np.issubdtype(track_ids.dtype, np.integer):
        raise ValueError("track_ids doit contenir un entier par piste.")
    if len(np.unique(track_ids)) != len(track_ids):
        raise ValueError("Les identifiants des pistes doivent être uniques.")
    return keypoints, scores, timestamps, track_ids


def load_pose_archive(path: str | Path) -> dict[str, np.ndarray]:
    """Read the non-pickle version-1 NPZ interchange format."""
    with np.load(path, allow_pickle=False) as data:
        required = {"keypoints", "scores", "timestamps", "track_ids", "fps", "frame_size", "schema_version"}
        if not required.issubset(data.files):
            raise ValueError(f"Champs manquants dans {path} : {sorted(required - set(data.files))}")
        archive = {name: np.array(data[name], copy=True) for name in required}
    version = archive["schema_version"]
    if version.shape != () or not np.issubdtype(version.dtype, np.integer) or int(version) != 1:
        raise ValueError("Version d’archive de poses non prise en charge.")
    keypoints, scores, _, _ = _arrays(archive)
    if not np.isfinite(keypoints).all() or not np.isfinite(scores).all():
        raise ValueError("Les poses doivent être finies ; utiliser un score nul pour les points absents.")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("Les scores de pose doivent être compris entre 0 et 1.")
    fps, size = archive["fps"], archive["frame_size"]
    if fps.shape != () or not np.isfinite(fps) or float(fps) <= 0:
        raise ValueError("La cadence fps doit être un nombre positif.")
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("frame_size doit contenir une largeur et une hauteur positives.")
    return archive


def sample_window(
    archive: Mapping,
    attacker_id: int,
    defender_id: int,
    time_s: float,
    window_size: int = 32,
    sample_fps: float = 30.0,
) -> np.ndarray:
    """Return float32 ``[window_size, FEATURE_DIM]`` ending at ``time_s``.

    Samples use the nearest available timestamp, always at or before time_s.
    No future frames are used. Invalid joints have zero coordinates, confidence,
    and visibility. A ValueError indicates unknown tracks, a truncated window,
    sparse timestamps, or insufficient observations (not a negative contact).

    Layout: pair coordinates 52, confidences 26, masks 26, velocities 52,
    attacker wrist/defender target offsets 36, distances 18, validity 18.
    Coordinates share the defender shoulder center and the average shoulder
    width. Targets are the nose, eyes, ears, shoulders and hips; they are pose
    proxies. Missing face points are masked and do not invalidate the window.
    """
    if not isinstance(window_size, (int, np.integer)) or window_size < 2:
        raise ValueError("window_size doit être un entier d’au moins 2.")
    if not np.isfinite(sample_fps) or sample_fps <= 0 or not np.isfinite(time_s):
        raise ValueError("La cadence et l’instant doivent être finis, avec une cadence positive.")
    if attacker_id == defender_id:
        raise ValueError("L’attaquant et le défenseur doivent être distincts.")
    keypoints, scores, timestamps, track_ids = _arrays(archive)
    slots = []
    for track_id in (attacker_id, defender_id):
        found = np.flatnonzero(track_ids == track_id)
        if not len(found):
            raise ValueError(f"Piste inconnue : {track_id}")
        slots.append(int(found[0]))
    requested = float(time_s) - np.arange(window_size - 1, -1, -1, dtype=np.float64) / sample_fps
    if requested[0] < timestamps[0] - 1e-7 or requested[-1] > timestamps[-1] + 1e-7:
        raise ValueError("La fenêtre demandée dépasse la période enregistrée.")
    # Trim first: nearest-neighbor resampling must not peek past the decision.
    end = int(np.searchsorted(timestamps, float(time_s) + 1e-9, side="right"))
    available = timestamps[:end]
    if len(available) < 2:
        raise ValueError("Pas assez d’images antérieures à cet instant.")
    right = np.minimum(np.searchsorted(available, requested), len(available) - 1)
    left = np.maximum(right - 1, 0)
    nearest = np.where(abs(available[left] - requested) <= abs(available[right] - requested), left, right)
    if np.any(abs(available[nearest] - requested) > 1.1 / sample_fps):
        raise ValueError("Horodatages trop espacés pour cette cadence d’analyse.")
    if len(np.unique(nearest)) < max(2, int(np.ceil(window_size * 0.45))):
        raise ValueError("Pas assez d’images distinctes pour évaluer le mouvement.")

    points = keypoints[nearest][:, slots][:, :, UPPER_BODY_JOINTS].astype(np.float32)
    confidence = scores[nearest][:, slots][:, :, UPPER_BODY_JOINTS].astype(np.float32)
    if not np.isfinite(points).all() or not np.isfinite(confidence).all():
        raise ValueError("La fenêtre contient des coordonnées ou scores non finis.")
    if np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("Les scores de pose doivent être compris entre 0 et 1.")
    visible = confidence >= CONFIDENCE_THRESHOLD
    shoulder_valid = visible[:, :, SHOULDER_INDICES].all(axis=(1, 2))
    shoulder_width = np.linalg.norm(
        points[:, :, SHOULDER_INDICES[0]] - points[:, :, SHOULDER_INDICES[1]], axis=-1
    )
    shoulder_valid &= (shoulder_width > 1.0).all(axis=1)
    # The attacker needs at least one visible forearm. A target must be visible.
    forearm_valid = (visible[:, 0, ELBOW_INDICES] & visible[:, 0, WRIST_INDICES]).any(axis=1)
    usable = shoulder_valid & forearm_valid
    if usable.mean() < 0.75 or not usable[-1]:
        raise ValueError("Observations insuffisantes : épaules ou bras masqués dans la fenêtre.")
    visible &= shoulder_valid[:, None, None]
    origin = points[:, 1, SHOULDER_INDICES].mean(axis=1)
    scale = np.maximum(shoulder_width.mean(axis=1), 1.0)
    coordinates = (points - origin[:, None, None, :]) / scale[:, None, None, None]
    coordinates = np.where(visible[..., None], np.clip(coordinates, -20, 20), 0)
    confidence = np.where(visible, confidence, 0)
    velocity = np.zeros_like(coordinates)
    consecutive = visible[1:] & visible[:-1]
    velocity[1:] = np.where(
        consecutive[..., None], np.clip(np.diff(coordinates, axis=0) * sample_fps, -100, 100), 0
    )
    wrists = coordinates[:, 0, WRIST_INDICES]
    targets = coordinates[:, 1, TARGET_INDICES]
    geometry_valid = (
        visible[:, 0, WRIST_INDICES][:, :, None]
        & visible[:, 1, TARGET_INDICES][:, None, :]
    )
    offsets = wrists[:, :, None, :] - targets[:, None, :, :]
    offsets = np.where(geometry_valid[..., None], offsets, 0)
    distances = np.linalg.norm(offsets, axis=-1)
    result = np.concatenate([
        coordinates.reshape(window_size, -1),
        confidence.reshape(window_size, -1),
        visible.reshape(window_size, -1),
        velocity.reshape(window_size, -1),
        offsets.reshape(window_size, -1),
        distances.reshape(window_size, -1),
        geometry_valid.reshape(window_size, -1),
    ], axis=1).astype(np.float32)
    if result.shape != (window_size, FEATURE_DIM) or not np.isfinite(result).all():
        raise ValueError("Échec de construction des caractéristiques de mouvement.")
    return result
