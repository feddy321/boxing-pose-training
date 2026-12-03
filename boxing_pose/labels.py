"""Shared, exclusive contact outcomes for annotations, training and prediction."""

import unicodedata

import numpy as np

LABEL_NAMES = ("aucun", "tete", "corps", "garde")
CONTACT_LABELS = LABEL_NAMES[1:]
NUM_CLASSES = len(LABEL_NAMES)
TASK_VERSION = "contact-outcomes-v1"


def parse_label(value: str) -> int:
    """Accept named labels (including 'tête'), never reinterpret binary labels."""
    normalized = "".join(
        char for char in unicodedata.normalize("NFD", value.strip().casefold())
        if not unicodedata.combining(char)
    )
    if normalized not in LABEL_NAMES:
        raise ValueError(
            "Étiquette invalide : utiliser aucun, tete, corps ou garde. "
            "Les anciennes annotations 0/1 doivent être réannotées."
        )
    return LABEL_NAMES.index(normalized)


def predicted_labels(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    """Detect any contact, then select its most likely exclusive category.

    Detection uses P(tete) + P(corps) + P(garde). This common contact signal also
    drives the event counter so category changes cannot create extra contacts.
    """
    probabilities = np.asarray(probabilities)
    if probabilities.ndim != 2 or probabilities.shape[1] != NUM_CLASSES:
        raise ValueError("Quatre probabilités attendues par instant.")
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilités invalides.")
    if not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Les quatre probabilités doivent avoir une somme de 1.")
    if not np.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Le seuil doit être strictement entre 0 et 1.")
    labels = probabilities[:, 1:].argmax(axis=1) + 1
    contact_probability = 1.0 - probabilities[:, 0].astype(np.float64)
    return np.where(contact_probability >= threshold, labels, 0)
