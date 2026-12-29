# MiniGrid Development Guide

## Tech stack and dependencies

- MiniGrid is a Python 3.11+ library of Gymnasium grid-world environments, packaged with setuptools.
- Runtime dependencies are NumPy, Gymnasium, and pygame-ce. Wave Function Collapse (WFC) environments use the optional `wfc` extra for NetworkX and ImageIO.
- Tests use pytest and the `testing` extra. Sphinx builds the documentation with dependencies from `docs/requirements.txt`.

## Project structure

- `minigrid/minigrid_env.py` defines the base `MiniGridEnv` class. `minigrid/core/` contains grids, world objects, actions, mission spaces, and room-grid helpers.
- `minigrid/envs/` contains environment implementations, including `babyai/` for instruction-following tasks and `wfc/` for procedural layouts. Gymnasium registrations are in `minigrid/__init__.py`, with WFC presets defined in `minigrid/envs/wfc/config.py`.
- `minigrid/wrappers.py` contains Gymnasium wrappers. `minigrid/manual_control.py` and `minigrid/benchmark.py` provide developer tools.
- `tests/` contains the pytest suite, with dedicated BabyAI and WFC subdirectories.
- `docs/` contains Sphinx sources, and `docs/_scripts/` generates environment pages and listings.
- `pyproject.toml`, `.pre-commit-config.yaml`, and `.github/workflows/` configure packaging, local checks, and CI.

## Coding conventions

- Follow the style and docstring conventions of nearby Python code. Pre-commit runs Black, isort, flake8, pyupgrade, and codespell. Pyright settings are in `pyproject.toml`.
- Reuse `MiniGridEnv` and the helpers in `minigrid/core/` when adding environments. See `docs/content/create_env_tutorial.md` for the `_gen_grid()` pattern.
- Preserve Gymnasium's `reset()` and `step()` return signatures, and keep observations consistent with the declared observation space. Use the environment's seeded RNG (`self.np_random` or the existing `_rand_*` helpers) for environment randomness.
- Export new environment classes from the appropriate package and register public variants in `minigrid/__init__.py`. Check versioned environment IDs when changing task semantics or seeded behavior that experiments depend on.
- Use version tags for external actions in `uses:`. Prefer floating tags such as `actions/checkout@v7` or `pypa/cibuildwheel@v4.3`. Use a full release tag when no floating tag is available. Avoid commit SHAs and branches.

## Branch names

- Use short, descriptive, lowercase branch names with hyphens, such as `fix-wrapper-seeding`.

## Editable install

From the repository root, create a virtual environment and install MiniGrid with the same extras used by test CI.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[wfc,testing]'
```

Edits to Python source take effect in the editable install without a rebuild.

## Running tests

Run the relevant pytest file while developing. For the full suite, use the CI command from `.github/workflows/tests.yml`.

```sh
python -m pytest tests/test_wrappers.py
python -m pytest tests -v -s --timeout=300 --timeout-method=thread
```

Use `-n auto` to run tests in parallel with pytest-xdist. On headless systems, set `SDL_VIDEODRIVER=dummy` when running tests that open a pygame window.

## Adding tests

- Cover behavior changes with focused tests in the closest existing test file. General environment checks are in `tests/test_envs.py`, wrapper checks are in `tests/test_wrappers.py`, and task-specific tests can go in `tests/test_babyai/` or `tests/test_wfc/`.
- Exercise registered environments through `gymnasium.make()` when testing public behavior. Use fixed seeds for reproducible rollouts and check observation-space membership when observations change.

## Running pre-commit hooks

```sh
python -m pip install pre-commit
pre-commit install
pre-commit run --all-files
```

## Versioning Gymnasium environments

Each released environment ID identifies a particular task and seeded behavior. The same versioning rules apply whether you keep or retire the previous ID.

### When to bump

- Bump the affected ID when a change alters the task or a previously valid seeded rollout. This includes fixes to layouts, starting rooms, objects, missions, actions, observations, rewards, termination, truncation and default episode limits. Changes to random draw order can also require a bump.
- Keep the same ID for documentation, logging, tests and refactors that preserve behavior. A fix that only recovers from a hang or crash can keep the ID if previously successful resets and rollouts are unchanged.
- Check all registrations that share the changed class or helper. Version each affected variant independently. Leave unaffected variants alone.

### How to bump

1. Check the released registrations in `minigrid/__init__.py`, the implementation defaults and any overrides in `reset()` or `step()`.
2. Keep an older ID only if the current class can reproduce its behavior through existing constructor kwargs without preserving a bug. Pin those kwargs explicitly in the registration. Otherwise, retire the affected ID. Do not add compatibility flags, copy old implementations, or reintroduce bugs to keep an ID available.
3. Register the next version above the highest suffix for that exact environment name, including retired versions. Start new tasks at `-v0`. Reuse the current class when only configuration changes.
4. Document the behavior change and any retired IDs in the environment docstring. Update examples to use the new ID.
5. Test the new ID through `gymnasium.make()` and check the changed behavior directly. Verify that the unversioned name resolves to the newest version. For any older ID you keep, compare resets or rollouts with the pre-change implementation using the same seeds and actions. Run the relevant tests and report the compatibility impact in the PR.

For example, if only the default episode limit changes, the older ID can pin the previous `max_steps` value. If keeping an ID would require restoring a key placement bug, retire that ID and register the fix under the next version.

## Updating the package version

Environment IDs and package releases are versioned separately. Leave `__version__` unchanged for an environment ID bump. For a package release, update `__version__` in `minigrid/__init__.py`. `setup.py` reads this value for builds, and `docs/conf.py` uses it for the documentation release.

## Updating documentation

- Edit environment class docstrings for content in generated environment pages. The generation scripts use those docstrings and Gymnasium registrations to produce pages and listings under `docs/environments/`.
- Update public API docstrings and the corresponding pages under `docs/api/` or `docs/content/` when behavior or usage changes.
- Use `docs/README.md` for the documentation workflow. To generate and build from the repository root, run the following commands. The environment page generator also imports `tqdm`.

```sh
python -m pip install -r docs/requirements.txt tqdm
python -m pip install -e '.[wfc]'
python docs/_scripts/gen_env_docs.py
python docs/_scripts/gen_envs_display.py
sphinx-build -b dirhtml docs _build
```
