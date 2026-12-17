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

The documentation uses the GIFs checked into `docs/_static/videos/`. Run these
commands from the repository root only when you want to replace the previews.

### Batch previews with `gen_gifs.py`

[`gen_gifs.py`](_scripts/gen_gifs.py) reads the Gymnasium registry and records
one example per environment class, with a separate GIF for each WFC preset.
Most previews show an agent taking seeded random actions. For Memory and
GoToDoor, the script calls `gen_policy_gifs.py` to show the agent solving the
task. It leaves the DoorKey GIF untouched because training takes longer.

To refresh the full set, run the batch first and then generate just DoorKey.
This avoids training Memory and GoToDoor twice.

```sh
python -m pip install -e '.[wfc]' pillow tqdm
python docs/_scripts/gen_gifs.py
python docs/_scripts/gen_policy_gifs.py DoorKeyEnv
```

### Successful episodes with `gen_policy_gifs.py`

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
