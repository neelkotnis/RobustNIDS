# 0001: Python tooling and environment

**Status:** Accepted

## Context

Experiments must be reproducible on another machine, and the project should carry no
dependency without a clear purpose.

## Decision

- **Python 3.11.** Conservative enough to be supported by PyTorch, XGBoost, SHAP and
  IBM ART at the same time. Pinned in `.python-version` and limited to `>=3.11,<3.13`.
- **uv** manages the environment. `uv.lock` pins exact versions of every dependency for
  all platforms, and uv installs the right Python version automatically.
- **src layout** (`src/robustnids/`), so tests run against the installed package rather
  than whatever happens to be on the import path.
- **ruff** for linting and formatting (replacing black, isort and flake8 with one tool)
  and **pytest** for tests.
- **Dependencies are added in the milestone that first uses them**, not upfront.
  Milestone 1 has no runtime dependencies.
- A `requirements.txt` for pip users is exported from `uv.lock` once runtime
  dependencies exist, using `uv export --no-dev --no-hashes -o requirements.txt`.
- **GitHub Actions** runs lint, format and test checks on every push.

## Alternatives considered

- **pip with requirements.txt only:** simpler, but no lockfile covering transitive
  dependencies across platforms.
- **conda:** heavier, and unnecessary because every required library ships wheels on
  PyPI.

## Consequences

Contributors need uv installed. Every dependency change produces a `uv.lock` diff that
is committed alongside the code that needs it.

On the development machine, Windows Application Control blocks the Python builds that
uv downloads and the launcher executables that uv generates. The machine therefore uses
the signed python.org installer with `UV_PYTHON_PREFERENCE=only-system`, and every
documented command uses the `python -m` form. If later dependencies are blocked as well,
the fallback is to develop inside WSL2.
