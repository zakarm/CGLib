"""Removing lens distortion from images and video frames."""

from __future__ import annotations

import cv2
import numpy as np

from cglib.camera import Camera


class Undistorter:
    """Removes lens distortion from many images of the same camera.

    The pixel map is computed once, so each call only does the remapping.

    keep_all: False crops the result so that it has no black borders.
        True keeps every pixel of the source image, with black borders.
    """

    def __init__(self, camera: Camera, keep_all: bool = False) -> None:
        matrix, _ = cv2.getOptimalNewCameraMatrix(
            camera.matrix, camera.distortion, camera.size, 1.0 if keep_all else 0.0
        )
        self.source = camera
        #: The camera of the corrected images. It has no distortion.
        self.camera = Camera(camera.width, camera.height, matrix)
        self._maps = cv2.initUndistortRectifyMap(
            camera.matrix, camera.distortion, None, matrix, camera.size, cv2.CV_16SC2
        )

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if (image.shape[1], image.shape[0]) != self.source.size:
            raise ValueError(
                f"image is {image.shape[1]}x{image.shape[0]}, "
                f"the camera is {self.source.width}x{self.source.height}"
            )
        return cv2.remap(image, *self._maps, cv2.INTER_LINEAR)
