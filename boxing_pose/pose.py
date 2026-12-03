"""RTMPose COCO-17 adapter, with explicit handling of no-person frames."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class UpperBodyPose:
    """Run full COCO-17 pose; consumers select upper body or arms.

    Body's default detector weights are trained on HumanArt. See licensing
    notes in docs/ETAT_DE_L_ART.md before distributing those weights.
    No RTMPose weights are trained by this package.
    """

    def __init__(self, mode="balanced", pose_model=None, detector_model=None,
                 pose_size=(192, 256), detector_size=(640, 640), cache_dir="models/rtmlib"):
        from rtmlib import Body, RTMPose, YOLOX
        from rtmlib.tools.file import download_checkpoint

        for model in (pose_model, detector_model):
            if model is not None and not Path(model).is_file():
                raise ValueError(f"Modèle ONNX local introuvable : {model}")
        defaults = Body.MODE[mode]
        self.model_sources = dict(pose=pose_model or defaults["pose"],
                                  detector=detector_model or defaults["det"])
        detector_path = detector_model or download_checkpoint(defaults["det"], dst_dir=str(cache_dir))
        pose_path = pose_model or download_checkpoint(defaults["pose"], dst_dir=str(cache_dir))
        # Explicit classes avoid Body's path-based RTMO auto-selection.
        self.body = SimpleNamespace(
            det_model=YOLOX(detector_path,
                            model_input_size=tuple(detector_size) if detector_model else defaults["det_input_size"],
                            backend="onnxruntime", device="cpu"),
            pose_model=RTMPose(pose_path,
                              model_input_size=tuple(pose_size) if pose_model else defaults["pose_input_size"],
                              to_openpose=False, backend="onnxruntime", device="cpu"),
        )

    def __call__(self, image, with_boxes=False):
        boxes = self.body.det_model(image)

        # RTMPose alone interprets an empty bbox list as the whole image.
        # Do not invent one person when the detector found nobody.
        if len(boxes) == 0:
            results = np.empty((0, 17, 2), np.float32), np.empty((0, 17), np.float32)
            return (*results, np.empty((0, 4), np.float32)) if with_boxes else results
        keypoints, scores = self.body.pose_model(image, bboxes=boxes)
        keypoints = np.asarray(keypoints, dtype=np.float32)
        scores = np.asarray(scores, dtype=np.float32)
        if keypoints.shape != (len(boxes), 17, 2) or scores.shape != (len(boxes), 17):
            raise ValueError("Ce prototype attend un modèle RTMPose COCO à 17 points.")
        valid = np.isfinite(keypoints).all(axis=-1) & np.isfinite(scores)
        keypoints[~valid] = 0
        scores[~valid] = 0
        result = (keypoints, np.clip(scores, 0, 1))
        return (*result, boxes) if with_boxes else result


UPPER_EDGES = ((0, 1), (0, 2), (1, 3), (2, 4), (5, 6),
               (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12))
ARM_EDGES = ((5, 7), (7, 9), (6, 8), (8, 10))
COLORS = ((80, 210, 255), (255, 150, 60), (120, 240, 100), (230, 100, 220))


def draw_tracks(frame, tracks, arms_only=False, min_score=0.3, labels=None):
    import cv2

    image = frame.copy()
    edges = ARM_EDGES if arms_only else UPPER_EDGES
    indices = range(5, 11) if arms_only else range(13)
    for track_id, (points, scores) in tracks.items():
        color = COLORS[track_id % len(COLORS)]
        visible = (scores >= min_score) & np.isfinite(points).all(axis=-1)
        for a, b in edges:
            if visible[a] and visible[b]:
                cv2.line(image, tuple(points[a].astype(int)), tuple(points[b].astype(int)), color, 2)
        for joint in indices:
            if visible[joint]:
                cv2.circle(image, tuple(points[joint].astype(int)), 4, color, -1)
        shown = [j for j in indices if visible[j]]
        if shown:
            x, y = points[shown].min(axis=0).astype(int)
            label = labels.get(track_id, f"ID {track_id}") if labels else f"ID {track_id}"
            cv2.putText(image, label, (max(0, x), max(20, y - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
    return image

