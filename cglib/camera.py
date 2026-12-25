"""The camera model: pinhole projection with OpenCV lens distortion."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_FORMAT_VERSION = 1
# OpenCV stops after 5 steps by default, which is not enough near the corners of a wide lens.
_CRITERIA = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)


@dataclass(frozen=True, eq=False)
class Camera:
    """Intrinsic parameters of one camera at one image size.

    width, height: image size in pixels.
    matrix: 3x3 camera matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
    distortion: OpenCV coefficients (k1, k2, p1, p2, k3, ...). Default: no distortion.
    """

    width: int
    height: int
    matrix: np.ndarray
    distortion: np.ndarray = field(default_factory=lambda: np.zeros(5))

    def __post_init__(self) -> None:
        matrix = np.array(self.matrix, dtype=np.float64)
        distortion = np.array(self.distortion, dtype=np.float64).ravel()
        if self.width <= 0 or self.height <= 0:
            raise ValueError("width and height must be positive")
        if matrix.shape != (3, 3):
            raise ValueError(f"matrix must be 3x3, got {matrix.shape}")
        if distortion.size not in (4, 5, 8, 12, 14):
            raise ValueError(f"distortion needs 4, 5, 8, 12 or 14 values, got {distortion.size}")
        if not (np.isfinite(matrix).all() and np.isfinite(distortion).all()):
            raise ValueError("matrix and distortion must be finite numbers")
        if matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
            raise ValueError("focal lengths must be positive")
        # Read-only, so a camera shared between threads cannot change.
        matrix.setflags(write=False)
        distortion.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "distortion", distortion)

    @property
    def size(self) -> tuple[int, int]:
        """(width, height), the order OpenCV uses."""
        return self.width, self.height

    @property
    def field_of_view(self) -> tuple[float, float]:
        """Horizontal and vertical field of view in degrees, without distortion."""
        fx, fy, cx, cy = self.matrix[[0, 1, 0, 1], [0, 1, 2, 2]]
        horizontal = np.arctan((cx + 0.5) / fx) + np.arctan((self.width - 0.5 - cx) / fx)
        vertical = np.arctan((cy + 0.5) / fy) + np.arctan((self.height - 0.5 - cy) / fy)
        return float(np.degrees(horizontal)), float(np.degrees(vertical))

    def project(self, points: np.ndarray) -> np.ndarray:
        """Project 3D points in camera coordinates (N, 3) to pixels (N, 2)."""
        points = _points(points, 3)
        if (points[:, 2] <= 0).any():
            raise ValueError("points must be in front of the camera (z > 0)")
        pixels, _ = cv2.projectPoints(
            points, np.zeros(3), np.zeros(3), self.matrix, self.distortion
        )
        return pixels.reshape(-1, 2)

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Direction (x, y, 1) in camera coordinates of each pixel (N, 2), distortion removed."""
        straight = self.undistort_points(pixels)
        rays: np.ndarray = (
            np.column_stack([straight, np.ones(len(straight))]) @ np.linalg.inv(self.matrix).T
        )
        return rays

    def undistort_points(self, pixels: np.ndarray) -> np.ndarray:
        """Move pixels (N, 2) to where they would be without lens distortion."""
        pixels = _points(pixels, 2).reshape(-1, 1, 2)
        # The criteria argument has another name in OpenCV 4, so it is given by position.
        straight = cv2.undistortImagePoints(pixels, self.matrix, self.distortion, None, _CRITERIA)
        return straight.reshape(-1, 2)

    def resized(self, width: int, height: int) -> Camera:
        """The same camera after the whole image is resized (not cropped)."""
        sx, sy = width / self.width, height / self.height
        # Pixel centres are at whole numbers, so the image starts at -0.5.
        scale = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]])
        return Camera(width, height, scale @ self.matrix, self.distortion)

    def save(self, path: str | Path) -> None:
        """Write the camera to a JSON file."""
        data = {
            "format": _FORMAT_VERSION,
            "width": self.width,
            "height": self.height,
            "matrix": self.matrix.tolist(),
            "distortion": self.distortion.tolist(),
        }
        Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Camera:
        """Read a camera written by save()."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("format") != _FORMAT_VERSION:
            raise ValueError(f"{path} is not a CGLib camera file of format {_FORMAT_VERSION}")
        missing = {"width", "height", "matrix", "distortion"} - data.keys()
        if missing:
            raise ValueError(f"{path} has no {', '.join(sorted(missing))}")
        return cls(data["width"], data["height"], data["matrix"], data["distortion"])


def _points(points: np.ndarray, columns: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != columns or len(points) == 0:
        raise ValueError(f"expected points with shape (N, {columns}), got {points.shape}")
    return points
