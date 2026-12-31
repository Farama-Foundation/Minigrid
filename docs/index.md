---
hide-toc: true
firstpage:
lastpage:
---

```{project-logo} _static/img/minigrid-text-transparent.png
:alt: Minigrid Logo
:class: farama-black-logo-invert
```

```{project-heading}
Lightweight, configurable grid worlds for reinforcement learning.
```

```{figure} ../figures/door-key-curriculum.gif
   :alt: door key environment gif
   :width: 350
   :height: 350
```

Minigrid, formerly gym-minigrid, provides 2D grid worlds with goal-oriented tasks. The agent in these environments is a triangle-like agent with a discrete action space. The tasks involve solving different maze maps and interacting with different objects such as doors, keys, or boxes.  The design of the library is meant to be simple, fast, and easily customizable.

In addition, the environments found in the [BabyAI](https://github.com/mila-iqia/babyai) repository have been included in Minigrid and will be further maintained under this library.

Use the Gymnasium API to initialize and interact with Minigrid environments:

```{code-block} python

import gymnasium as gym
import minigrid
env = gym.make("MiniGrid-Empty-5x5-v0", render_mode="human")
observation, info = env.reset(seed=42)
for _ in range(1000):
   action = env.action_space.sample()  # Replace with your policy.
   observation, reward, terminated, truncated, info = env.step(action)

   if terminated or truncated:
      observation, info = env.reset()
env.close()
```

To cite this project please use:

```bibtex
@inproceedings{MinigridMiniworld23,
  author       = {Maxime Chevalier{-}Boisvert and Bolun Dai and Mark Towers and Rodrigo Perez{-}Vicente and Lucas Willems and Salem Lahlou and Suman Pal and Pablo Samuel Castro and Jordan Terry},
  title        = {Minigrid {\&} Miniworld: Modular {\&} Customizable Reinforcement Learning Environments for Goal-Oriented Tasks},
  booktitle    = {Advances in Neural Information Processing Systems 36, New Orleans, LA, USA},
  month        = {December},
  year         = {2023},
}
```

```{toctree}
:hidden:
:caption: Introduction

content/basic_usage
content/create_env_tutorial
content/training
content/related_projects
content/publications
```

```{toctree}
:hidden:
:caption: Wrappers

api/wrapper
```


```{toctree}
:hidden:
:caption: Environments

environments/minigrid/index
environments/babyai/index
environments/wfc/index
```

```{toctree}
:hidden:
:caption: Development

release_notes
GitHub <https://github.com/Farama-Foundation/Minigrid>
Contribute to the Docs <https://github.com/Farama-Foundation/Minigrid/blob/main/docs/README.md>
Farama Discord <https://discord.gg/PfR7a79FpQ>
```
