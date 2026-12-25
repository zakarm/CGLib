# Contributing

Bug reports, questions and pull requests are welcome. By taking part, you agree to the [code of conduct](CODE_OF_CONDUCT.md).

For a new feature or a large change, open an issue first, so we can agree on it before you write code.

## Set up

```bash
git clone https://github.com/zakarm/cglib
cd cglib
pip install -e ".[dev]"
```

## Branches

`main` is the only permanent branch. It must always work, and nobody pushes to it directly.

1. Start a short branch from the newest `main`.
2. Name it `type/short-description`, with one of the types below. Example: `fix/empty-image`.
3. Open a pull request into `main`. Keep it to one subject.
4. The automatic tests must pass and a maintainer must approve it.
5. A maintainer merges it with "Squash and merge". The branch can then be deleted.

## Commit and pull request titles

Titles follow [Conventional Commits](https://www.conventionalcommits.org): `type: what changes`. The pull request title becomes the commit on `main`.

| Type | Use it for |
|---|---|
| `feat` | something new for users |
| `fix` | a bug |
| `docs` | documentation only |
| `test` | tests only |
| `refactor` | code that changes without a change for users |
| `perf` | faster code |
| `ci`, `chore` | automation, tools and dependencies |

When a change breaks code that uses CGLib, add `!` after the type, such as `feat!: rename Plane`, and explain in the pull request what users must change.

## Code

1. Add a test for each change. `tests/conftest.py` draws photos from a camera with known parameters, so a test can compare with the true answer. Coverage must stay at 95% or more.
2. Every public function has type hints and a docstring.
3. Do not add photos from a client or a workplace to this repository.

Before you open the pull request, run `ruff format .`, `ruff check .`, `mypy` and `pytest --cov`.

When users will notice the change, add a line under "Unreleased" in [CHANGELOG.md](CHANGELOG.md).

## Versions and releases

Versions follow [Semantic Versioning](https://semver.org). Before 1.0.0, a new minor version (0.1 to 0.2) may break existing code.

For maintainers:

1. In a pull request, change `version` in `pyproject.toml` and `__version__` in `cglib/__init__.py`, and move the "Unreleased" lines in the changelog under the new version.
2. After the merge, tag that commit: `git tag -a v0.2.0 -m "v0.2.0" && git push origin v0.2.0`.
3. The release workflow runs the tests and publishes the release on GitHub.

## Good first contributions

- Fisheye lenses
- ChArUco boards, which also work when part of the board is hidden
- A command that measures between two pixels
- A printable chessboard file
