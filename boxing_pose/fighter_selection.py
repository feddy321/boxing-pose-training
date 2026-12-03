"""OpenCV dialogs to mark clean fighter detections and the ring floor."""

from collections.abc import Callable
from typing import TypeVar

import numpy as np


_Item = TypeVar("_Item")
_HEADER = 64
_FIGHTER_COLORS = ((255, 200, 80), (90, 220, 255))


def _select(
    frame: np.ndarray,
    title: str,
    instructions: str,
    count: int,
    pick: Callable[[int, int, list[_Item]], _Item | None],
    draw: Callable[[np.ndarray, float, list[_Item]], None],
    check: Callable[[list[_Item]], str] | None = None,
) -> list[_Item]:
    import cv2

    height, width = frame.shape[:2]
    scale = min(1.0, 1200 / width, 700 / height)
    displayed = cv2.resize(
        frame, (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    selected: list[_Item] = []
    feedback = ""

    def on_mouse(event, x, y, _flags, _param):
        nonlocal feedback
        if event == cv2.EVENT_RBUTTONDOWN and selected:
            selected.pop()
            feedback = ""
        elif event == cv2.EVENT_LBUTTONDOWN and len(selected) < count and y >= _HEADER:
            x = min(width - 1, round(x / scale))
            y = min(height - 1, round((y - _HEADER) / scale))
            item = pick(x, y, selected)
            if item is None:
                feedback = "Clique dans un rectangle encore disponible."
            else:
                selected.append(item)
                feedback = ""

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    try:
        cv2.setMouseCallback(title, on_mouse)
        saw_visible_window = False
        while True:
            marked = displayed.copy()
            draw(marked, scale, selected)
            image = cv2.copyMakeBorder(marked, _HEADER, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
            cv2.putText(image, instructions, (12, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, (255, 255, 255), 1, cv2.LINE_AA)
            status = feedback or f"{len(selected)}/{count}  |  Entree : valider  |  Clic droit : retirer  |  Echap : annuler"
            cv2.putText(image, status, (12, 48), cv2.FONT_HERSHEY_SIMPLEX,
                        0.50, (220, 220, 220), 1, cv2.LINE_AA)
            cv2.imshow(title, image)
            key = cv2.waitKey(30) & 0xFF
            if key == 27:
                raise ValueError("Sélection annulée.")
            try:
                visible = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                visible = 0  # Cocoa can raise when the named window has closed.
            if visible == 0 or (visible < 0 and saw_visible_window):
                raise ValueError("Sélection annulée.")
            saw_visible_window = saw_visible_window or visible > 0
            if key in (10, 13) and len(selected) == count:
                feedback = "" if check is None else check(selected)
                if not feedback:
                    return selected
    finally:
        try:
            cv2.destroyWindow(title)
        except cv2.error:
            pass  # The user may have closed the window.


def select_reference(frame: np.ndarray, boxes: np.ndarray, time_s: float) -> tuple[int, int]:
    """Return the selected detection indices in fighter A, fighter B order."""
    import cv2

    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.size == 0:
        boxes = boxes.reshape(0, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("Les rectangles de sélection doivent avoir quatre coordonnées.")
    height, width = frame.shape[:2]
    valid = np.flatnonzero(
        np.isfinite(boxes).all(axis=1)
        & (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        & (boxes[:, 2:] > 0).all(axis=1)
        & (boxes[:, :2] < [width, height]).all(axis=1)
    )
    if len(valid) < 2:
        raise ValueError(f"Moins de deux rectangles visibles à {time_s:g} s. Choisis une autre image.")

    def pick(x, y, selected):
        candidates = [
            int(index) for index in valid
            if index not in selected
            and boxes[index, 0] <= x <= boxes[index, 2]
            and boxes[index, 1] <= y <= boxes[index, 3]
        ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda index: np.linalg.norm(
                (boxes[index, :2] + boxes[index, 2:]) / 2 - (x, y)
            ),
        )

    def draw(image, scale, selected):
        last_x, last_y = image.shape[1] - 1, image.shape[0] - 1
        for index in valid:
            corners = np.rint(boxes[index] * scale).clip(0, [last_x, last_y] * 2).astype(int)
            x1, y1, x2, y2 = corners
            fighter = selected.index(index) if index in selected else None
            color = (220, 220, 220) if fighter is None else _FIGHTER_COLORS[fighter]
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 1 if fighter is None else 3)
            if fighter is not None:
                cv2.putText(image, "AB"[fighter], (x1 + 6, max(24, y1 + 24)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)

    first, second = _select(
        frame, "Choisir les boxeurs", f"{time_s:.2f} s  |  Clique sur le boxeur A, puis sur le boxeur B.",
        2, pick, draw,
    )
    return first, second


def select_ring(frame: np.ndarray) -> np.ndarray:
    """Return the four clicked corners of the ring floor, in source pixels."""
    import cv2

    def pick(x, y, _selected):
        return x, y

    def draw(image, scale, selected):
        if not selected:
            return
        positions = np.rint(np.asarray(selected) * scale).astype(np.int32)
        color = (90, 220, 255)
        if len(positions) > 1:
            cv2.polylines(image, [positions], len(positions) == 4, color, 2, cv2.LINE_AA)
        for index, point in enumerate(positions, 1):
            x, y = point
            cv2.circle(image, (x, y), 5, color, -1, cv2.LINE_AA)
            cv2.putText(image, str(index), (x + 7, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2, cv2.LINE_AA)

    def check(selected):
        polygon = np.asarray(selected, dtype=np.int32)
        if not cv2.isContourConvex(polygon) or cv2.contourArea(polygon) == 0:
            return "Clique sur les quatre coins dans l'ordre du contour."
        return ""

    points = _select(
        frame, "Delimiter le ring", "Clique sur les quatre coins du sol du ring, en suivant le contour.",
        4, pick, draw, check,
    )
    return np.asarray(points, dtype=np.float32)
