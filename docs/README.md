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

To regenerate all three learned-policy GIFs, run the following command from the
repository root. Each preview trains a tabular Q-learning policy from scratch.

```sh
python docs/_scripts/gen_policy_gifs.py
```

To regenerate just one preview, append `DoorKeyEnv`, `GoToDoorEnv`, or `MemoryEnv`.
The batch script `gen_gifs.py` also regenerates Memory and GoToDoor, but skips
the longer DoorKey training run.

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

## Agent and LLM support

The website is also published for LLMs and agents: `docs/_extra/llms.txt` (an index of the documentation, update it when adding or renaming pages) and `docs/_extra/robots.txt` are copied to the site root, `sphinx-sitemap` generates `sitemap.xml`, and the docs workflows build a markdown copy of every page (e.g., `content/basic_usage/` → `content/basic_usage.md`) with:

```
sphinx-build -b markdown -d _build/.doctrees docs _build_md
rsync -a --include='*/' --include='*.md' --exclude='*' --prune-empty-dirs _build_md/ _build/
```
