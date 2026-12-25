# Contributing

Bug reports, questions and pull requests are welcome.

1. For a bug, open an issue with your Python and OpenCV versions and the shortest code that shows it. A photo helps when the board is not found.
2. For a new feature, open an issue first, so we can agree on it before you write code.
3. Install the project for development:

   ```bash
   git clone https://github.com/zakarm/cglib
   cd cglib
   pip install -e ".[dev]"
   ```

4. Change the code and add a test. `tests/conftest.py` draws photos from a camera with known parameters, so a test can compare with the true answer.
5. Run `ruff format .`, `ruff check .` and `pytest`. All must pass.
6. Open the pull request and say what it changes and why.

Do not add photos from a client or a workplace to this repository.

## Good first contributions

- Fisheye lenses
- ChArUco boards, which also work when part of the board is hidden
- A command that measures between two pixels
- A printable chessboard file
