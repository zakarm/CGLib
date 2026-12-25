"""Artificial photos of a chessboard from a camera whose true parameters are known."""

from functools import cache

import cv2
import numpy as np
import pytest

from cglib import Camera, Chessboard

BOARD = Chessboard(columns=9, rows=6, square_size=25.0)
CAMERA = Camera(
    width=960,
    height=720,
    matrix=[[800.0, 0, 470.0], [0, 805.0, 365.0], [0, 0, 1]],
    distortion=[-0.25, 0.08, 0.001, -0.0008, 0.0],
)


def pose(tilt_x, tilt_y, turn, x, y, z):
    """Rotation and translation of a board whose centre is at (x, y, z), angles in degrees."""
    rotation = cv2.Rodrigues(np.radians([0.0, 0.0, turn]))[0]
    rotation = cv2.Rodrigues(np.radians([tilt_x, tilt_y, 0.0]))[0] @ rotation
    centre = np.array([(BOARD.columns - 1) / 2, (BOARD.rows - 1) / 2, 0]) * BOARD.square_size
    return rotation, np.array([x, y, z], dtype=float) - rotation @ centre


@cache
def pixel_rays():
    """Rays through 3 x 3 points inside every pixel, for smooth edges."""
    u, v = np.meshgrid(np.arange(CAMERA.width), np.arange(CAMERA.height))
    pixels = np.column_stack([u.ravel(), v.ravel()])
    offsets = (-1 / 3, 0, 1 / 3)
    return [CAMERA.rays(pixels + (dx, dy)) for dy in offsets for dx in offsets]


def photo(rotation, translation):
    """Draw the board: follow the rays of each pixel to the board and read the colour there."""
    image = np.zeros((CAMERA.height, CAMERA.width))
    for rays in pixel_rays():
        depth = (rotation[:, 2] @ translation) / (rays @ rotation[:, 2])
        board = ((rays * depth[:, None] - translation) @ rotation)[:, :2] / BOARD.square_size
        cell = np.floor(board).astype(int) + 1
        on_board = (cell >= 0).all(1) & (cell[:, 0] <= BOARD.columns) & (cell[:, 1] <= BOARD.rows)
        dark = on_board & (cell.sum(1) % 2 == 0)
        image += np.where(dark, 30, 220).reshape(image.shape)
    noise = np.random.default_rng(0).normal(0, 2, image.shape)
    return np.clip(image / 9 + noise, 0, 255).astype(np.uint8)


POSES = [
    pose(0, 0, 0, 0, 0, 420),
    pose(30, 0, 5, -60, -40, 450),
    pose(-30, 5, 0, 60, 40, 450),
    pose(0, 32, -5, -70, 40, 460),
    pose(5, -32, 0, 70, -40, 460),
    pose(25, 25, 10, 0, 60, 480),
    pose(-25, 25, -10, -90, 0, 480),
    pose(20, -25, 85, 60, 0, 520),
]


@pytest.fixture(scope="session")
def photos():
    return [photo(*p) for p in POSES]
