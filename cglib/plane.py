"""Measuring real distances on a flat surface, such as a table or a conveyor belt."""

from __future__ import annotations

import cv2
import numpy as np

from cglib.camera import Camera
from cglib.chessboard import Chessboard


class Plane:
    """A flat surface seen by a fixed camera.

    Positions on the plane use the unit of the board's square_size.
    Only points that lie on the surface are correct: the top of a thick object is not on it.
    """

    def __init__(self, camera: Camera, rotation: np.ndarray, translation: np.ndarray) -> None:
        self.camera = camera
        self.rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
        self.translation = np.asarray(translation, dtype=np.float64).reshape(3)

    @classmethod
    def from_image(cls, camera: Camera, board: Chessboard, image: np.ndarray) -> Plane:
        """Find the plane from one image with the chessboard lying on the surface."""
        if (image.shape[1], image.shape[0]) != camera.size:
            raise ValueError("the image size is not the size of the camera")
        corners = board.detect(image)
        if corners is None:
            raise ValueError("the chessboard was not found in the image")
        found, rotation, translation = cv2.solvePnP(
            board.points,
            corners.astype(np.float64),
            camera.matrix,
            camera.distortion,
            flags=cv2.SOLVEPNP_IPPE,
        )
        if not found:
            raise ValueError("the position of the chessboard could not be computed")
        rotation, translation = cv2.solvePnPRefineLM(
            board.points,
            corners.astype(np.float64),
            camera.matrix,
            camera.distortion,
            rotation,
            translation,
        )
        return cls(camera, cv2.Rodrigues(rotation)[0], translation)

    def locate(self, pixels: np.ndarray) -> np.ndarray:
        """Position on the plane (N, 2) of each pixel (N, 2) of the original image."""
        rays = self.camera.rays(pixels)
        normal = self.rotation[:, 2]
        slope = rays @ normal
        with np.errstate(divide="ignore", invalid="ignore"):
            depth = (normal @ self.translation) / slope
        if not (np.isfinite(depth) & (depth > 0)).all():
            raise ValueError("a pixel does not see the plane")
        points = rays * depth[:, None]
        located: np.ndarray = ((points - self.translation) @ self.rotation)[:, :2]
        return located

    def distance(self, pixel_a: np.ndarray, pixel_b: np.ndarray) -> float:
        """Real distance between two pixels that lie on the plane."""
        a, b = self.locate(np.array([pixel_a, pixel_b], dtype=np.float64))
        return float(np.linalg.norm(a - b))
