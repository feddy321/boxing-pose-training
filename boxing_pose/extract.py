"""Extract tracked pose archives from constant-frame-rate video or webcam."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .pose import UpperBodyPose, draw_tracks
from .tracking import PoseTracker


def pack_archive(observations, timestamps, fps, frame_size):
    """Missing observations have zero confidence, never carried-forward poses."""
    ids = sorted({track_id for frame in observations for track_id in frame})
    index = {track_id: i for i, track_id in enumerate(ids)}
    points = np.zeros((len(observations), len(ids), 17, 2), np.float32)
    scores = np.zeros((len(observations), len(ids), 17), np.float32)
    for frame_idx, frame in enumerate(observations):
        for track_id, (pose, confidence) in frame.items():
            points[frame_idx, index[track_id]] = pose
            scores[frame_idx, index[track_id]] = confidence
    return dict(keypoints=points, scores=scores, timestamps=np.asarray(timestamps, np.float64),
                track_ids=np.asarray(ids, np.int64), fps=np.float64(fps),
                frame_size=np.asarray(frame_size, np.int64), schema_version=np.int64(1))


def load_fighter_references(capture, pose, times, fps, select_floor):
    import cv2

    from .appearance import extract_appearance
    from .fighter_selection import select_reference, select_ring

    references = ([], [])
    anchors, detections = {}, {}
    ring = None
    for time_s in sorted(times):
        index = round(time_s * fps)
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            raise ValueError(f"Impossible de se placer sur l'image de référence à {time_s:g} s.")
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"Impossible de lire l'image de référence à {time_s:g} s.")
        points, scores, boxes = pose(frame, with_boxes=True)
        picks = select_reference(frame, boxes, index / fps)
        for fighter, detection in enumerate(picks):
            if not (scores[detection] >= 0.3).any():
                raise ValueError("Choisis une image où la pose des deux boxeurs est visible.")
            appearance = extract_appearance(frame, points[detection], scores[detection], boxes[detection])
            if any(part is not None for part in appearance):
                references[fighter].append(appearance)
        anchors[index] = picks
        detections[index] = (points, scores, boxes)
        if select_floor and ring is None:
            ring = select_ring(frame)

    if not all(references):
        raise ValueError("Choisis des images de référence avec le casque ou le torse visible pour chaque boxeur.")
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
        raise ValueError("Impossible de revenir au début de la vidéo.")
    return references, anchors, detections, ring


def _draw_preview(frame, tracks, boxes, timestamp, arms_only, fighters=False, ring=None):
    import cv2

    labels = {0: "A (ID 0)", 1: "B (ID 1)"} if fighters else None
    image = draw_tracks(frame, tracks, arms_only=arms_only, labels=labels)
    for box in boxes:
        if not np.isfinite(box).all():
            continue
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), 2)
    if ring is not None:
        cv2.polylines(image, [np.rint(ring).astype(np.int32)], True, (90, 220, 255), 2)
    status = "poses uniquement"
    if fighters:
        status = " | ".join(f"{label} : {'visible' if person in tracks else 'identite/pose incertaine'}"
                            for person, label in enumerate("AB"))
    cv2.putText(image, f"{timestamp:.3f} s | {status}", (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return image


def _preview_writer(path, fps, frame_size):
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, frame_size)
    if not writer.isOpened():
        writer.release()
        raise ValueError("Impossible de créer la vidéo de prévisualisation")
    return writer


def _render_fighter_preview(args, frames, tracks, timestamps, fps, frame_size, ring):
    import cv2

    title = "Boxe - Suivi A/B"
    show = args.show
    writer = None
    capture = cv2.VideoCapture(str(args.video))
    try:
        if not capture.isOpened():
            raise ValueError("Impossible de rouvrir la vidéo pour produire l'aperçu.")
        if args.preview:
            writer = _preview_writer(args.preview, fps, frame_size)
        for detections, people, timestamp in zip(frames, tracks, timestamps):
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Impossible de relire une image pour l'aperçu.")
            annotated = _draw_preview(frame, people, detections.boxes, timestamp,
                                      args.arms_only, fighters=True, ring=ring)
            if writer is not None:
                writer.write(annotated)
            if show:
                cv2.imshow(title, annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    cv2.destroyWindow(title)
                    show = False
                    if writer is None:
                        break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()


def main(argv=None):
    import cv2

    parser = argparse.ArgumentParser(description="Détecter et suivre les bras / le haut du corps.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--camera", type=int, help="Index webcam, par exemple 0.")
    parser.add_argument("--output", type=Path, required=True, help="Archive .npz des poses.")
    parser.add_argument("--preview", type=Path, help="Vidéo .mp4 avec rectangles, squelettes et identifiants.")
    parser.add_argument("--show", action="store_true", help="Aperçu à l'écran ; Q pour fermer.")
    parser.add_argument("--arms-only", action="store_true", help="Afficher seulement les bras ; conserver 17 points.")
    tracking = parser.add_mutually_exclusive_group()
    tracking.add_argument("--pose-only-tracking", action="store_true",
                          help="Suivre les identifiants uniquement à partir des points articulaires.")
    tracking.add_argument("--fighter-reference", action="append", type=float, metavar="SECONDES",
                          help="Sélectionner A puis B sur une image nette. Répétable, pour une vidéo enregistrée.")
    parser.add_argument("--select-ring", action="store_true",
                        help="Cliquer les quatre coins du sol du ring sur la première référence (caméra fixe).")
    parser.add_argument("--mode", choices=["lightweight", "balanced", "performance"], default="balanced")
    parser.add_argument("--fps", type=float, help="Cadence réelle de la vidéo si ses métadonnées sont incorrectes.")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--cache-dir", type=Path, default=Path("models/rtmlib"), help="Dossier local des poids téléchargés.")
    parser.add_argument("--pose-model", help="RTMPose ONNX local COCO-17.")
    parser.add_argument("--detector-model", help="YOLOX ONNX local compatible rtmlib.")
    parser.add_argument("--pose-size", type=int, nargs=2, default=[192, 256], metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--detector-size", type=int, nargs=2, default=[640, 640], metavar=("WIDTH", "HEIGHT"))
    args = parser.parse_args(argv)
    if args.output.suffix != ".npz":
        parser.error("--output doit se terminer par .npz")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames doit être positif")
    if args.fps is not None and (not np.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps doit être positif et fini")
    if args.video is not None and not args.video.is_file():
        parser.error(f"Vidéo introuvable : {args.video}")
    if args.preview and args.preview.resolve() == (args.video.resolve() if args.video else None):
        parser.error("La prévisualisation ne doit pas écraser la vidéo source")
    if min(args.pose_size + args.detector_size) <= 0:
        parser.error("Les dimensions des modèles doivent être positives")
    if args.fighter_reference and not args.video:
        parser.error("--fighter-reference nécessite une vidéo enregistrée.")
    if args.fighter_reference and any(not np.isfinite(t) or t < 0 for t in args.fighter_reference):
        parser.error("--fighter-reference attend des temps positifs ou nuls, en secondes.")
    if args.select_ring and not args.fighter_reference:
        parser.error("--select-ring s'utilise avec --fighter-reference.")
    pose = UpperBodyPose(args.mode, args.pose_model, args.detector_model,
                         args.pose_size, args.detector_size, args.cache_dir)
    capture = cv2.VideoCapture(str(args.video) if args.video else args.camera)
    if not capture.isOpened():
        capture.release()
        parser.error("Impossible d'ouvrir la vidéo ou la caméra")
    fps = args.fps if args.fps is not None else capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        capture.release()
        parser.error("Cadence inconnue : préciser --fps avec la cadence réelle")
    frames = []
    references = anchors = reference_detections = ring = None
    if args.fighter_reference:
        from .fighters import assign_fighters, prepare_fighter_frame

        positions = [round(t * fps) for t in args.fighter_reference]
        if len(set(positions)) != len(positions) or (args.max_frames and max(positions) >= args.max_frames):
            capture.release()
            parser.error("Choisis des images de référence distinctes dans la plage à extraire.")
        try:
            references, anchors, reference_detections, ring = load_fighter_references(
                capture, pose, args.fighter_reference, fps, args.select_ring
            )
        except (ValueError, cv2.error) as exc:
            capture.release()
            parser.error(str(exc))
        except KeyboardInterrupt:
            capture.release()
            return
    else:
        tracker = PoseTracker(max_missing=max(1, round(fps * 0.5)))
    observations, timestamps = [], []
    writer = None
    frame_size = None
    start = None
    try:
        while args.max_frames is None or len(timestamps) < args.max_frames:
            success, frame = capture.read()
            if not success:
                break
            captured_at = time.perf_counter()
            if start is None:
                start = captured_at
            index = len(timestamps)
            timestamp = index / fps if args.video else captured_at - start
            frame_size = (frame.shape[1], frame.shape[0])
            if reference_detections is not None and index in reference_detections:
                keypoints, scores, boxes = reference_detections[index]
            else:
                keypoints, scores, boxes = pose(frame, with_boxes=True)
            if references is not None:
                frames.append(prepare_fighter_frame(frame, keypoints, scores, boxes, references, ring))
            else:
                tracks = tracker.update(keypoints, scores, boxes=None if args.pose_only_tracking else boxes)
                observations.append(tracks)
            timestamps.append(timestamp)
            if references is None and (args.show or args.preview):
                annotated = _draw_preview(frame, tracks, boxes, timestamp, args.arms_only)
                if args.preview:
                    if writer is None:
                        writer = _preview_writer(args.preview, fps, frame_size)
                    writer.write(annotated)
                if args.show:
                    cv2.imshow("Boxe - RTMPose", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
            if len(timestamps) % 100 == 0:
                print(f"{len(timestamps)} images analysées", flush=True)
    except KeyboardInterrupt:
        print("Arrêt demandé ; sauvegarde des poses déjà extraites.")
    finally:
        capture.release()
        if writer:
            writer.release()
        if args.show and references is None:
            cv2.destroyAllWindows()
    if not timestamps:
        parser.error("Aucune image lisible")
    if references is not None:
        observations = assign_fighters(frames, anchors, fps)
    archive = pack_archive(observations, timestamps, fps, frame_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **archive)
    metadata = dict(schema_version=1, source=str(args.video.resolve()) if args.video else f"camera:{args.camera}",
                    frames=len(observations), track_ids=archive["track_ids"].tolist(),
                    mode=args.mode, pose_model=pose.model_sources["pose"],
                    detector_model=pose.model_sources["detector"],
                    tracking_mode="pose_only" if args.pose_only_tracking else "boxes_and_pose",
                    timestamp_mode="constant_fps" if args.video else "monotonic_capture",
                    note="Identités automatiques à vérifier sur la prévisualisation.")
    if references is not None:
        metadata.update(
            tracking_mode="fighter_appearance",
            fighters={"A": 0, "B": 1},
            fighter_references=[
                {"time_s": index / fps, "frame": index,
                 "boxes": np.asarray(reference_detections[index][2])[list(picks)].tolist()}
                for index, picks in anchors.items()
            ],
            ring_polygon=ring.tolist() if ring is not None else None,
        )
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Poses enregistrées : {args.output} ; identifiants : {metadata['track_ids']}")
    if references is not None and (args.show or args.preview):
        _render_fighter_preview(args, frames, observations, timestamps, fps, frame_size, ring)


if __name__ == "__main__":
    main()

