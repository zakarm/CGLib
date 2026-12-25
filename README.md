![Apollume CGLib. Calibrate a camera, remove lens distortion and measure on a flat surface. Created by Zakariae Mrabet.](.github/images/banner.png)

# CGLib

[![tests](https://github.com/zakarm/cglib/actions/workflows/tests.yml/badge.svg)](https://github.com/zakarm/cglib/actions/workflows/tests.yml)

CGLib (Camera Geometry Library) is a small Python library for fixed industrial cameras, built on OpenCV. It does three things:

1. **Calibrate** a camera from photos of a chessboard.
2. **Undistort** images and video frames.
3. **Measure** real distances on a flat surface, such as a table or a conveyor belt.

## Install

```bash
pip install git+https://github.com/zakarm/cglib
```

You need Python 3.10 or newer.

CGLib is not on PyPI. `pip install cglib` installs a different project with the same name.

## Calibrate

Print a chessboard and glue it to something flat. Take 10 to 20 photos with the same zoom and focus, with the board tilted and in every part of the picture.

```python
from pathlib import Path
from cglib import Chessboard, calibrate

# Inner corners, where four squares meet: a board of 10 x 7 squares has 9 x 6.
board = Chessboard(columns=9, rows=6, square_size=25.0)  # 25 mm

result = calibrate(sorted(Path("photos").glob("*.png")), board)
print(result.error)  # average error in pixels, lower is better
print(result.view_errors)  # error of each photo, to find the bad ones
print(result.rejected)  # photos where the board was not found
result.camera.save("camera.json")
```

## Undistort

The pixel map is computed once, so the same object can process every frame of a video.

```python
import cv2
from cglib import Camera, Undistorter

undistort = Undistorter(Camera.load("camera.json"))
straight = undistort(cv2.imread("frame.png"))
```

`undistort.camera` is the camera of the corrected images. Use it for any later computation on them.

## Measure on a flat surface

Put the chessboard on the surface once, with the camera in its final position:

```python
import cv2
from cglib import Camera, Chessboard, Plane

board = Chessboard(columns=9, rows=6, square_size=25.0)
belt = Plane.from_image(Camera.load("camera.json"), board, cv2.imread("board_on_belt.png"))

belt.distance((412, 300), (655, 318))  # in mm, because square_size is in mm
```

Give pixels of the original image, not of the undistorted one. Only points on the surface are measured correctly. The top of a thick object is closer to the camera, so it looks larger than it is.

## Command line

```bash
cglib calibrate photos/*.png --columns 9 --rows 6 --square 25 -o camera.json
cglib undistort camera.json frames/*.png -o corrected/
```

## Errors

CGLib raises `ValueError` with a clear message when an image has the wrong type or size, when the board is not found, or when a camera file is not valid. A `Camera` cannot change after it is made, so threads can share it.

## How it is tested

The tests draw artificial photos of a chessboard with a known camera, then check that CGLib finds that camera again and measures the right distances. They run on Linux, Windows and macOS, with Python 3.10 and 3.13. It has not been compared with a calibrated industrial camera yet. Check the accuracy on your own setup before you rely on it.

## Limits

- Standard lenses only. Fisheye lenses are not supported.
- One camera at a time. There is no stereo calibration.
- Chessboards only, and the whole board must be visible.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch and commit rules, and for good first contributions. Report security problems as described in [SECURITY.md](SECURITY.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## About

An open source project by [Apollume](https://apollume.com), an AI engineering studio. Created by [Zakariae Mrabet](https://github.com/zakarm).

More from Apollume: [tinytransformer](https://github.com/zakarm/tinytransformer), a transformer written from scratch in C++17.

## License

[MIT](LICENSE)
