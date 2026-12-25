"""The printed chessboard used for calibration."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Chessboard:
    """A flat chessboard.

    columns, rows: number of INNER corners, where four squares meet.
        A board of 10 x 7 squares has 9 x 6 inner corners.
    square_size: side of one square, in the unit you want for measurements (for example mm).
    """

    columns: int
    rows: int
    square_size: float

    def __post_init__(self) -> None:
        if self.columns < 3 or self.rows < 3:
            raise ValueError("a chessboard needs at least 3 x 3 inner corners")
        if not self.square_size > 0:
            raise ValueError("square_size must be positive")

    @property
    def points(self) -> np.ndarray:
        """3D position of each inner corner on the board (N, 3), with z = 0."""
        x, y = np.meshgrid(np.arange(self.columns), np.arange(self.rows))
        grid = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
        return (grid * self.square_size).astype(np.float32)

    def detect(self, image: np.ndarray) -> np.ndarray | None:
        """Pixel position of each inner corner (N, 2), or None if the board is not found."""
        gray = _to_gray(image)
        found, corners = cv2.findChessboardCornersSB(
            gray, (self.columns, self.rows), flags=cv2.CALIB_CB_ACCURACY
        )
        return corners.reshape(-1, 2) if found else None


def _to_gray(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.size == 0:
        raise ValueError("the image must be a non-empty uint8 array")
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] == 1:
        return image[:, :, 0].copy()
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"the image must have 1, 3 or 4 channels, got shape {image.shape}")
