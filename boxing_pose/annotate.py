"""Local frame-by-frame annotation of exclusive contact outcomes."""
import argparse
import csv
import os
from pathlib import Path

import numpy as np

from .features import load_pose_archive, sample_window
from .labels import LABEL_NAMES, parse_label
from .pose import draw_tracks

FIELDS = ["poses_path", "group", "attacker_id", "defender_id", "time_s", "label"]
KEY_LABELS = {ord(str(index)): label for index, label in enumerate(LABEL_NAMES)}


def save_annotation(path, row):
    """Upsert one directed label without dropping other recorded annotations."""
    path = Path(path)
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != FIELDS:
                raise ValueError(f"Colonnes attendues : {FIELDS}")
            rows = list(reader)
        for old in rows:
            old["label"] = LABEL_NAMES[parse_label(old["label"])]
    row = {key: str(row[key]) for key in FIELDS}
    row["label"] = LABEL_NAMES[parse_label(row["label"])]
    def identity(value):
        return ((path.parent / value["poses_path"]).resolve(),
                int(value["attacker_id"]), int(value["defender_id"]),
                round(float(value["time_s"]), 6))
    rows = [old for old in rows if identity(old) != identity(row)]
    rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main(argv=None):
    import cv2

    parser = argparse.ArgumentParser(description="Annoter aucun contact, tete, corps ou garde dans une vidéo.")
    parser.add_argument("--video", type=Path, required=True, help="La vidéo source utilisée pour extract.")
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Annotations CSV à créer ou compléter.")
    parser.add_argument("--group", required=True, help="Même nom pour tous les extraits d'une même séance.")
    parser.add_argument("--fighters", type=int, nargs=2, required=True, metavar=("ATTAQUANT", "DEFENSEUR"))
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--sample-fps", type=float, default=30)
    args = parser.parse_args(argv)
    archive = load_pose_archive(args.poses)
    if args.fighters[0] == args.fighters[1] or any(i not in archive["track_ids"] for i in args.fighters):
        parser.error("Choisir deux identifiants distincts présents dans les poses")
    if args.window_size < 2 or not np.isfinite(args.sample_fps) or args.sample_fps <= 0:
        parser.error("Fenêtre >= 2 et cadence finie positive requises")
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        parser.error("Impossible d'ouvrir la vidéo source")
    # Every extracted frame corresponds to one source frame; never use a webcam preview here.
    if capture.get(cv2.CAP_PROP_FRAME_COUNT) < len(archive["timestamps"]):
        capture.release()
        parser.error("La vidéo contient moins d'images que l'archive")
    frame_idx, message = 0, "0 = aucun ; 1 = tete ; 2 = corps ; 3 = garde ; X = ignorer"
    print("A/D : image précédente/suivante ; J/L : -/+10 images ; "
          "0 : aucun ; 1 : tête ; 2 : corps ; 3 : garde ; X : ignorer ; Q : quitter.")
    try:
        while True:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Image vidéo illisible")
            tracks = {int(track): (archive["keypoints"][frame_idx, i], archive["scores"][frame_idx, i])
                      for i, track in enumerate(archive["track_ids"])}
            image = draw_tracks(frame, tracks)
            time_s = float(archive["timestamps"][frame_idx])
            cv2.putText(image, f"{time_s:.3f}s | {args.fighters[0]} -> {args.fighters[1]}",
                        (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(image, message, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("Boxe - Annotation", image)
            key = cv2.waitKey(0) & 0xFF
            if key == ord("q") or cv2.getWindowProperty("Boxe - Annotation", cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in KEY_LABELS:
                try:
                    sample_window(archive, *args.fighters, time_s, args.window_size, args.sample_fps)
                except ValueError as exc:
                    message = "Fenetre inexploitable (voir terminal)"
                    print(exc)
                else:
                    save_annotation(args.output, dict(
                        poses_path=os.path.relpath(args.poses.resolve(), args.output.parent.resolve()),
                        group=args.group, attacker_id=args.fighters[0], defender_id=args.fighters[1],
                        time_s=f"{time_s:.9f}", label=KEY_LABELS[key]))
                    message = f"Label {KEY_LABELS[key]} sauvegarde a {time_s:.3f}s"
            step = {ord("a"): -1, ord("d"): 1, ord("j"): -10, ord("l"): 10, ord("x"): 1}.get(key, 0)
            frame_idx = min(max(0, frame_idx + step), len(archive["timestamps"]) - 1)
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

