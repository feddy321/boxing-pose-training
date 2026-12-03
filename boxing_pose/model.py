"""A small causal temporal network trained separately from frozen RTMPose."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .features import FEATURE_DIM, FEATURE_VERSION
from .labels import LABEL_NAMES, NUM_CLASSES, TASK_VERSION


class CausalConv1d(nn.Conv1d):
    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        left_padding = (self.kernel_size[0] - 1) * self.dilation[0]
        return super().forward(F.pad(inputs, (left_padding, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, hidden_dim: int, dilation: int, dropout: float):
        super().__init__()
        self.layers = nn.Sequential(
            CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            CausalConv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.layers(inputs)


class ContactTCN(nn.Module):
    """Map [batch, time, feature] to four exclusive outcome logits per pair."""

    def __init__(self, input_dim: int = FEATURE_DIM, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        if input_dim <= 0 or hidden_dim <= 0 or not 0 <= dropout < 1:
            raise ValueError("Dimensions et taux de dropout invalides.")
        self.input_dim = input_dim
        self.projection = nn.Conv1d(input_dim, hidden_dim, kernel_size=1)
        self.temporal = nn.Sequential(*(TemporalBlock(hidden_dim, dilation, dropout) for dilation in (1, 2, 4)))
        self.classifier = nn.Conv1d(hidden_dim, NUM_CLASSES, kernel_size=1)

    def sequence_logits(self, inputs: torch.Tensor) -> torch.Tensor:
        """Expose causal per-step logits [batch, time, class]."""
        if inputs.ndim != 3 or inputs.shape[-1] != self.input_dim or inputs.shape[1] < 1:
            raise ValueError(f"Entrée attendue : [batch, temps, {self.input_dim}].")
        hidden = self.projection(inputs.transpose(1, 2))
        return self.classifier(self.temporal(hidden)).transpose(1, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.sequence_logits(inputs)[:, -1]


def load_contact_model(path: str | Path, device: str | torch.device = "cpu") -> tuple[ContactTCN, dict]:
    """Load only the state dictionary and primitive checkpoint metadata."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Version de caractéristiques incompatible avec ce modèle.")
    if checkpoint.get("task_version") != TASK_VERSION or checkpoint.get("label_names") != list(LABEL_NAMES):
        raise ValueError(
            "Modèle de touches incompatible : réentraîner avec les catégories aucun, tete, corps, garde."
        )
    required = {"state_dict", "model_config", "window_size", "sample_fps", "threshold"}
    if not required.issubset(checkpoint):
        raise ValueError("Checkpoint de contact incomplet.")
    model_config = checkpoint["model_config"]
    if not isinstance(model_config, dict) or model_config.get("input_dim") != FEATURE_DIM:
        raise ValueError("Configuration du modèle incompatible avec les caractéristiques.")
    if set(model_config) != {"input_dim", "hidden_dim", "dropout"}:
        raise ValueError("Configuration du modèle inconnue.")
    if not isinstance(checkpoint["window_size"], int) or checkpoint["window_size"] < 2:
        raise ValueError("Taille de fenêtre invalide dans le checkpoint.")
    if not 0 < float(checkpoint["sample_fps"]) < float("inf"):
        raise ValueError("Cadence invalide dans le checkpoint.")
    if not 0 < float(checkpoint["threshold"]) < 1:
        raise ValueError("Seuil invalide dans le checkpoint.")
    model = ContactTCN(**model_config)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()
    config = {name: value for name, value in checkpoint.items() if name != "state_dict"}
    return model, config
