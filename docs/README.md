# Minigrid documentation

This folder contains the documentation for Minigrid.

For more information about how to contribute to the documentation go to our [CONTRIBUTING.md](https://github.com/Farama-Foundation/Celshast/blob/main/CONTRIBUTING.md)


## Build the Documentation

Install the required packages and Minigrid:

```
pip install -r docs/requirements.txt
pip install -e .
```

Generate the documentation files for the environments:

```
python docs/_scripts/gen_env_docs.py
python docs/_scripts/gen_envs_display.py
```

To build the documentation once:

```
cd docs
make dirhtml
```

To rebuild the documentation automatically every time a change is made:

```
cd docs
sphinx-autobuild -b dirhtml . _build
```

## Regenerate environment GIFs

The documentation uses the GIFs checked into `docs/_static/videos/`. Run either
script from the repository root to update its previews, or run both in any
order. Both scripts preserve the separately recorded Maze solution.

### Random policies

[`gen_random_policy_gifs.py`](_scripts/gen_random_policy_gifs.py) records an
agent taking seeded random actions. It uses the first registered variant of
each environment class and records a separate GIF for each registered WFC
preset. It skips the trained previews for DoorKey, Memory, and GoToDoor.

```sh
python -m pip install -e '.[wfc]' pillow tqdm
python docs/_scripts/gen_random_policy_gifs.py
```

### Trained policies

[`gen_policy_gifs.py`](_scripts/gen_policy_gifs.py) trains a separate tabular
Q-learning policy from scratch for each selected task. It records episodes
with fixed seeds, choosing the highest-valued action at each step. It replaces
a task's GIF only if the agent succeeds in every recorded episode.

Run the script without arguments for all three tasks, or pass one of
`DoorKeyEnv`, `MemoryEnv`, or `GoToDoorEnv` to update a single preview.

```sh
python docs/_scripts/gen_policy_gifs.py
```

## Agent and LLM support

The website is also published for LLMs and agents: `docs/_extra/llms.txt` (an index of the documentation, update it when adding or renaming pages) and `docs/_extra/robots.txt` are copied to the site root, `sphinx-sitemap` generates `sitemap.xml`, and the docs workflows build a markdown copy of every page (e.g., `content/basic_usage/` → `content/basic_usage.md`) with:

```
sphinx-build -b markdown -d _build/.doctrees docs _build_md
rsync -a --include='*/' --include='*.md' --exclude='*' --prune-empty-dirs _build_md/ _build/
```
