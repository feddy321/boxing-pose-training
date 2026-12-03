"""Train a contact head from manually reviewed sparring annotations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import ContactDataset, read_annotations, split_annotations
from .features import FEATURE_DIM, FEATURE_VERSION
from .labels import LABEL_NAMES, NUM_CLASSES, TASK_VERSION, predicted_labels
from .model import ContactTCN


def multiclass_metrics(probabilities: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> dict:
    predicted = predicted_labels(probabilities, threshold)
    labels = np.asarray(labels)
    if labels.shape != predicted.shape or len(labels) == 0 or not np.isin(labels, range(NUM_CLASSES)).all():
        raise ValueError("Étiquettes de validation invalides.")
    confusion = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(confusion, (labels.astype(int), predicted), 1)
    per_class = {}
    for index, name in enumerate(LABEL_NAMES):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum()) - tp
        fn = int(confusion[index].sum()) - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = dict(precision=precision, recall=recall, f1=f1,
                               support=int(confusion[index].sum()), tp=tp, fp=fp, fn=fn)
    return dict(
        accuracy=float(np.mean(predicted == labels)),
        macro_f1=float(np.mean([values["f1"] for values in per_class.values()])),
        per_class=per_class, confusion_matrix=confusion.tolist(), label_names=list(LABEL_NAMES),
    )


def evaluate(model: ContactTCN, loader: DataLoader, device: str, threshold: float) -> dict:
    model.eval()
    loss_sum = 0.0
    predictions, targets = [], []
    with torch.inference_mode():
        for features, labels in loader:
            logits = model(features.to(device))
            loss_sum += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum").item()
            predictions.append(torch.softmax(logits, dim=-1).cpu().numpy())
            targets.append(labels.numpy())
    metrics = multiclass_metrics(np.concatenate(predictions), np.concatenate(targets), threshold)
    metrics["loss"] = loss_sum / len(loader.dataset)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Entraîner les catégories aucun, tete, corps, garde sur les poses RTMPose.")
    parser.add_argument("--annotations", type=Path, required=True, help="CSV avec label = aucun, tete, corps ou garde.")
    parser.add_argument("--val-groups", required=True, help="Groupes de séances réservés à la validation, séparés par des virgules.")
    parser.add_argument("--output", type=Path, default=Path("models/contact.pt"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--window-size", type=int, default=32)
    parser.add_argument("--sample-fps", type=float, default=30.0)
    parser.add_argument("--threshold", type=float, default=0.5, help="Seuil sur P(tete) + P(corps) + P(garde), non calibré automatiquement.")
    parser.add_argument("--device", default="cpu", help="cpu, cuda ou mps selon votre installation PyTorch.")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.hidden_dim < 1 or args.window_size < 2:
        parser.error("Les tailles doivent être positives ; la fenêtre doit contenir au moins 2 images.")
    if not 0 < args.learning_rate < float("inf") or not 0 < args.sample_fps < float("inf"):
        parser.error("La cadence et le taux d’apprentissage doivent être positifs et finis.")
    if not 0 <= args.dropout < 1 or not 0 < args.threshold < 1:
        parser.error("dropout doit être dans [0, 1[ et threshold dans ]0, 1[.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    try:
        annotations = read_annotations(args.annotations)
        train_rows, validation_rows = split_annotations(annotations, args.val_groups.split(","))
        train_data = ContactDataset(train_rows, args.window_size, args.sample_fps)
        validation_data = ContactDataset(validation_rows, args.window_size, args.sample_fps)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=generator)
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False)
    config = {"input_dim": FEATURE_DIM, "hidden_dim": args.hidden_dim, "dropout": args.dropout}
    model = ContactTCN(**config).to(args.device)
    class_counts = torch.bincount(train_data.labels, minlength=NUM_CLASSES).float()
    class_weights = (len(train_data) / (NUM_CLASSES * class_counts)).to(args.device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for features, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(features.to(args.device))
            loss = criterion(logits, labels.to(args.device))
            if not torch.isfinite(loss):
                raise RuntimeError("Perte non finie : vérifier les données et le taux d’apprentissage.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            train_loss += loss.item() * len(labels)
        metrics = evaluate(model, validation_loader, args.device, args.threshold)
        if not np.isfinite(metrics["loss"]):
            raise RuntimeError("La perte de validation n’est pas finie.")
        print(json.dumps({"epoch": epoch, "train_loss": train_loss / len(train_data), "validation": metrics}), flush=True)
        if metrics["loss"] < best_loss:
            best_loss = metrics["loss"]
            checkpoint = {
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "model_config": config,
                "feature_version": FEATURE_VERSION,
                "task_version": TASK_VERSION,
                "label_names": list(LABEL_NAMES),
                "window_size": args.window_size,
                "sample_fps": args.sample_fps,
                "threshold": args.threshold,
                "epoch": epoch,
                "seed": args.seed,
                "validation_metrics": metrics,
                "training_groups": sorted({item.group for item in train_rows}),
                "validation_groups": sorted({item.group for item in validation_rows}),
                "training_samples": len(train_data),
                "validation_samples": len(validation_data),
            }
            temporary = args.output.with_suffix(args.output.suffix + ".tmp")
            torch.save(checkpoint, temporary)
            temporary.replace(args.output)
    print(f"Modèle enregistré : {args.output}. Les métriques portent uniquement sur les séances de validation fournies.")


if __name__ == "__main__":
    main()
