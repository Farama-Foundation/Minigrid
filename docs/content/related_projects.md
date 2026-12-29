---
layout: "contents"
title: Related Projects
firstpage:
---

# Related Projects

These projects extend Minigrid, reimplement its environments, or provide tools and datasets for training agents.
Each project has its own maintainers.

```{warning}
Before using any of these projects, always verify that it is compatible with your version of Minigrid and the environments and wrappers you use.
```

To suggest another project or update an entry, [open a pull request](https://github.com/Farama-Foundation/Minigrid/pulls).

## Extensions and Related Environments

- [MultiGrid](https://github.com/ini/multigrid) extends Minigrid to multiple agents sharing a grid and provides interfaces for PettingZoo and RLlib.
- [SocialAI School](https://github.com/flowersteam/social-ai) uses Minigrid to study how agents learn from social interactions, such as following another character's pointing gesture.
- [XLand-MiniGrid](https://github.com/dunnolab/xland-minigrid) is a JAX benchmark for meta-reinforcement learning. It varies both the goal and the rules of the environment across tasks.

## Accelerated Implementations

- [NAVIX](https://github.com/epignatelli/navix) reimplements Minigrid environments in JAX so you can run many environments in parallel on a GPU.
- [EnvPool](https://envpool.readthedocs.io/en/latest/env/minigrid.html) provides C++ implementations of Minigrid and BabyAI environments for batched simulation on CPUs.
- [minigrid-rs](https://github.com/BetaNow/minigrid-rs) speeds up the existing Minigrid and BabyAI environments in place: it computes steps and observations in Rust with the same results as Minigrid, and provides a vector environment that steps many environments in one call.

## Training and Datasets

- [RL Starter Files](https://github.com/lcswillems/rl-starter-files) provides PyTorch scripts to train, evaluate, and visualize agents on Minigrid tasks using PPO or A2C.
- [Minari](https://minari.farama.org/datasets/minigrid/index.html) provides recorded episodes from BabyAI environments for offline reinforcement learning.

## Discontinued Projects

- [BabyAI](https://github.com/mila-iqia/babyai) introduced tasks in which agents follow natural language instructions. The original repository is no longer actively maintained. Minigrid now maintains the [BabyAI environments](../environments/babyai/index.md).
- [MiniWorld](https://github.com/Farama-Foundation/Miniworld) was a companion library for 3D navigation and object interaction in rooms and mazes. Farama discontinued support in August 2025.
