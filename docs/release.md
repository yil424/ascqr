# Manual release steps

Run these steps once the package is approved for public release. On December 7, 2026, the PyPI project JSON and Simple Index endpoints both returned HTTP 404 for `ascqr`. Recheck before uploading because availability can change and PyPI applies naming rules when accepting a new project. [PyPI project endpoint](https://pypi.org/pypi/ascqr/json) · [PyPI Simple Index](https://pypi.org/simple/ascqr/).

## Check and build

From the repository root, with an active Python 3.12 virtual environment:

```sh
python -m pip install -e '.[development]'
PYTHONDONTWRITEBYTECODE=1 python -m pytest
python -m build
python -m twine check dist/ascqr-0.1.0-py3-none-any.whl dist/ascqr-0.1.0.tar.gz
```

Keep both files for the release. Before another release, update `pyproject.toml`, `src/ascqr/__init__.py`, `CITATION.cff`, and the changelog together.

## Publish a GitHub repository

Create an empty GitHub repository under the account that should own the package. Set `ASCQR_GIT_REMOTE` to that repository's URL. Commit the source and tag the exact revision used for the build:

```sh
git branch -M main
git add .
git commit -m "Release ascqr 0.1.0"
git tag -a v0.1.0 -m "ascqr 0.1.0"
git remote add origin "$ASCQR_GIT_REMOTE"
git push -u origin main
git push origin v0.1.0
```

## Upload to PyPI

Run the following from the repository root after reviewing the artifacts. For manual authentication enter `__token__` as the username and supply the token at Twine's password prompt. Keep it out of the package files and shell command history. [Python packaging upload guide](https://packaging.python.org/en/latest/tutorials/packaging-projects/#uploading-the-distribution-archives).

```sh
python -m twine upload --repository pypi dist/ascqr-0.1.0-py3-none-any.whl dist/ascqr-0.1.0.tar.gz
```

After publication succeeds, verify from a fresh Python 3.12 environment:

```sh
python -m pip install ascqr==0.1.0
python -c "import ascqr; print(ascqr.__version__)"
```
