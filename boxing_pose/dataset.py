"""Reviewed annotations and recording-level validation splits."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .features import load_pose_archive, sample_window
from .labels import LABEL_NAMES, NUM_CLASSES, parse_label


@dataclass(frozen=True)
class Annotation:
    poses_path: Path
    group: str
    attacker_id: int
    defender_id: int
    time_s: float
    label: int


def read_annotations(path: str | Path) -> list[Annotation]:
    """Paths are relative to the CSV, groups identify original recordings."""
    csv_path = Path(path).expanduser().resolve(strict=True)
    rows: list[Annotation] = []
    with csv_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = {"poses_path", "group", "attacker_id", "defender_id", "time_s", "label"}
        if not columns.issubset(reader.fieldnames or []):
            raise ValueError(f"Colonnes requises : {', '.join(sorted(columns))}")
        seen = set()
        for line_number, row in enumerate(reader, start=2):
            try:
                group = row["group"].strip()
                pose_name = row["poses_path"].strip()
                if not group or not pose_name:
                    raise ValueError("group et poses_path ne peuvent pas être vides")
                poses_path = (csv_path.parent / pose_name).expanduser().resolve(strict=True)
                if not poses_path.is_file():
                    raise ValueError("poses_path doit désigner un fichier")
                attacker, defender = int(row["attacker_id"]), int(row["defender_id"])
                time_s, label = float(row["time_s"]), parse_label(row["label"])
                if attacker == defender or not np.isfinite(time_s) or time_s < 0:
                    raise ValueError("pistes, instant ou étiquette invalides")
                identity = (poses_path, attacker, defender, time_s)
                if identity in seen:
                    raise ValueError("annotation dupliquée pour la même paire et le même instant")
                seen.add(identity)
                rows.append(Annotation(poses_path, group, attacker, defender, time_s, label))
            except (ValueError, TypeError, AttributeError, OSError) as exc:
                raise ValueError(f"{csv_path}, ligne {line_number} : {exc}") from exc
    if not rows:
        raise ValueError("Le fichier d’annotations est vide.")
    return rows


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_annotations(
    annotations: Sequence[Annotation], val_groups: Sequence[str]
) -> tuple[list[Annotation], list[Annotation]]:
    """Split by explicit recording groups and reject shared/copy archives.

    Distinct crops/exports of the same recording must still receive the same
    group in the CSV. Content hashing also catches byte-identical file copies.
    """
    validation_groups = {group.strip() for group in val_groups if group.strip()}
    groups = {item.group for item in annotations}
    if not validation_groups:
        raise ValueError("Indiquer au moins un groupe de validation indépendant.")
    if validation_groups - groups:
        raise ValueError(f"Groupes de validation inconnus : {sorted(validation_groups - groups)}")
    train = [item for item in annotations if item.group not in validation_groups]
    validation = [item for item in annotations if item.group in validation_groups]
    if not train or not validation:
        raise ValueError("Les jeux d’entraînement et de validation doivent être non vides.")
    train_paths = {item.poses_path.resolve() for item in train}
    validation_paths = {item.poses_path.resolve() for item in validation}
    if train_paths & validation_paths:
        raise ValueError("Fuite de données : une archive figure dans les deux jeux.")
    train_digests = {_digest(path) for path in train_paths}
    if train_digests & {_digest(path) for path in validation_paths}:
        raise ValueError("Fuite de données : des copies de la même archive figurent dans les deux jeux.")
    for name, split in (("entraînement", train), ("validation", validation)):
        present = {item.label for item in split}
        if present != set(range(NUM_CLASSES)):
            missing = [label for index, label in enumerate(LABEL_NAMES) if index not in present]
            raise ValueError(
                f"Le jeu de {name} doit contenir les quatre catégories : "
                f"aucun, tete, corps, garde. Catégories manquantes : {', '.join(missing)}."
            )
    return train, validation


class ContactDataset(Dataset):
    """Prepare validated windows once, loading one recording at a time."""

    def __init__(self, annotations: Sequence[Annotation], window_size: int = 32, sample_fps: float = 30.0):
        if not annotations:
            raise ValueError("Aucune annotation à charger.")
        grouped: dict[Path, list[tuple[int, Annotation]]] = {}
        for index, annotation in enumerate(annotations):
            grouped.setdefault(annotation.poses_path, []).append((index, annotation))
        features: list[np.ndarray | None] = [None] * len(annotations)
        for poses_path, items in grouped.items():
            archive = load_pose_archive(poses_path)
            for index, item in items:
                try:
                    features[index] = sample_window(
                        archive, item.attacker_id, item.defender_id, item.time_s, window_size, sample_fps
                    )
                except ValueError as exc:
                    raise ValueError(f"{poses_path.name}, t={item.time_s:g}, {item.attacker_id}→{item.defender_id} : {exc}") from exc
        self.features = torch.from_numpy(np.stack(features))
        self.labels = torch.tensor([item.label for item in annotations], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.features[index], self.labels[index]
