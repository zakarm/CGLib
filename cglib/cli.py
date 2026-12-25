"""The `cglib` command."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2

from cglib.calibration import calibrate, read_image
from cglib.camera import Camera
from cglib.chessboard import Chessboard
from cglib.undistort import Undistorter


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cglib", description="Camera calibration tools.")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("calibrate", help="find the camera parameters")
    command.add_argument("images", nargs="+", type=Path, help="photos of the chessboard")
    command.add_argument("--columns", type=int, required=True, help="inner corners in one row")
    command.add_argument("--rows", type=int, required=True, help="inner corners in one column")
    command.add_argument("--square", type=float, required=True, help="side of one square, e.g. mm")
    command.add_argument("-o", "--output", type=Path, default=Path("camera.json"))
    command.set_defaults(run=_calibrate)

    command = commands.add_parser("undistort", help="remove lens distortion from images")
    command.add_argument("camera", type=Path, help="file written by `cglib calibrate`")
    command.add_argument("images", nargs="+", type=Path)
    command.add_argument("-o", "--output", type=Path, required=True, help="output folder")
    command.add_argument("--keep-all", action="store_true", help="keep all pixels, black borders")
    command.set_defaults(run=_undistort)

    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError) as error:
        print(f"cglib: {error}", file=sys.stderr)
        return 1
    return 0


def _calibrate(args: argparse.Namespace) -> None:
    result = calibrate(args.images, Chessboard(args.columns, args.rows, args.square))
    for index, path in enumerate(args.images):
        if index in result.view_errors:
            print(f"{path}: error {result.view_errors[index]:.3f} px")
        else:
            print(f"{path}: board not found, image not used")
    result.camera.save(args.output)
    print(f"total error {result.error:.3f} px, saved to {args.output}")


def _undistort(args: argparse.Namespace) -> None:
    undistort = Undistorter(Camera.load(args.camera), keep_all=args.keep_all)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in args.images:
        target = args.output / path.name
        if target.resolve() == path.resolve():
            raise ValueError(f"{target} would replace the original image, choose another folder")
        if not cv2.imwrite(str(target), undistort(read_image(path))):
            raise ValueError(f"cannot write image: {target}")
        print(target)


if __name__ == "__main__":
    sys.exit(main())
