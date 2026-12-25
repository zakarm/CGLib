"""Finding the camera parameters from photos of a chessboard."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cglib.camera import Camera
from cglib.chessboard import Chessboard

MIN_VIEWS = 4


@dataclass(frozen=True, eq=False)
class Calibration:
    """Result of calibrate().

    camera: the calibrated camera.
    error: root mean square reprojection error over all corners, in pixels.
    view_errors: the same error for each image used, by image index.
    rejected: indexes of the images where the board was not found.
    """

    camera: Camera
    error: float
    view_errors: dict[int, float]
    rejected: list[int]


def calibrate(images: Iterable[np.ndarray | str | Path], board: Chessboard) -> Calibration:
    """Calibrate a camera from images (arrays or file paths) of one chessboard.

    All images must come from the same camera, with the same size, zoom and focus.
    Use 10 to 20 images, with the board tilted and in every part of the picture.
    """
    size: tuple[int, int] | None = None
    corners: dict[int, np.ndarray] = {}
    rejected: list[int] = []

    for index, source in enumerate(images):
        image = read_image(source) if isinstance(source, (str, Path)) else source
        found = board.detect(image)
        image_size = (image.shape[1], image.shape[0])
        if size is not None and image_size != size:
            raise ValueError(f"image {index} is {image_size}, but the first image is {size}")
        size = image_size
        if found is None:
            rejected.append(index)
        else:
            corners[index] = found

    if size is None or len(corners) < MIN_VIEWS:
        raise ValueError(
            f"the board was found in {len(corners)} image(s), at least {MIN_VIEWS} are needed"
        )

    error, matrix, distortion, _, _, _, _, view_errors = cv2.calibrateCameraExtended(
        [board.points] * len(corners),
        [found.reshape(-1, 1, 2).astype(np.float32) for found in corners.values()],
        size,
        np.eye(3),  # filled by OpenCV, not used as a first guess
        np.zeros(5),
    )
    return Calibration(
        camera=Camera(size[0], size[1], matrix, distortion),
        error=float(error),
        view_errors=dict(zip(corners, view_errors.ravel().tolist(), strict=True)),
        rejected=rejected,
    )


def read_image(path: str | Path) -> np.ndarray:
    """Read an image file, with an error instead of None when it fails."""
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    return image
