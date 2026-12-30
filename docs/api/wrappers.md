---
title: Wrappers
tocdepth: 2
lastpage:
---

# Action Bonus

```{eval-rst}
.. autoclass:: minigrid.wrappers.ActionBonus
```

# Dict Observation Space

```{eval-rst}
.. autoclass:: minigrid.wrappers.DictObservationSpaceWrapper
```

# Direction Obs

```{eval-rst}
.. autoclass:: minigrid.wrappers.DirectionObsWrapper
```

# FlatObs

```{eval-rst}
.. autoclass:: minigrid.wrappers.FlatObsWrapper
```

# Fully Obs

```{eval-rst}
.. autoclass:: minigrid.wrappers.FullyObsWrapper
```

To render a saved full observation, decode its image and call
`grid.render(tile_size)`. The decoded grid includes the agent at its
recorded position and direction. Passing both `agent_pos` and `agent_dir`
overrides the recorded marker.

The marker replaces the cell underneath it. For example, a goal looks
like empty ground under the agent unless you saved that cell separately.
You can record the cell at the same step and restore it before rendering:

```python
import gymnasium as gym
import numpy as np
from minigrid.core.actions import Actions
from minigrid.core.grid import Grid
from minigrid.core.world_object import WorldObj
from minigrid.wrappers import FullyObsWrapper

with FullyObsWrapper(gym.make("MiniGrid-Empty-5x5-v0")) as env:
    env.reset(seed=0)
    forward = Actions.forward
    for action in (forward, forward, Actions.right, forward, forward):
        obs, *_ = env.step(action)
    image = obs["image"].copy()
    pos = tuple(env.unwrapped.agent_pos)
    cell = env.unwrapped.grid.get(*pos)
    tile = cell.encode() if cell is not None else None
    reference = env.unwrapped.get_frame(highlight=False, tile_size=16)

# The environment is now closed.
grid, _ = Grid.decode(image)
rgb = grid.render(16)  # Agent visible, goal hidden.
if tile is not None:
    grid.set(*pos, WorldObj.decode(*tile))
    rgb = grid.render(16, pos, int(image[pos][2]))
np.testing.assert_array_equal(rgb, reference)
```

If a custom object's appearance is not encoded, record the RGB frames
with `env.unwrapped.get_frame(highlight=False)` for exact replay.

# Image Observation
```{eval-rst}
.. autoclass:: minigrid.wrappers.ImgObsWrapper
```

# Move Action

```{eval-rst}
.. autoclass:: minigrid.wrappers.MoveActionWrapper
```

# No Death

```{eval-rst}
.. autoclass:: minigrid.wrappers.NoDeath
```

# Observation

```{eval-rst}
.. autoclass:: minigrid.wrappers.ObservationWrapper
```

# One Hot Partial Obs

```{eval-rst}
.. autoclass:: minigrid.wrappers.OneHotPartialObsWrapper
```

# Reseed

```{eval-rst}
.. autoclass:: minigrid.wrappers.ReseedWrapper
```

# RGB Img Obs

```{eval-rst}
.. autoclass:: minigrid.wrappers.RGBImgObsWrapper
```

# RGB Partial Img Obs
```{eval-rst}
.. autoclass:: minigrid.wrappers.RGBImgPartialObsWrapper
```

# Position Bonus

```{eval-rst}
.. autoclass:: minigrid.wrappers.PositionBonus
```

# Stochastic Action
```{eval-rst}
.. autoclass:: minigrid.wrappers.StochasticActionWrapper
```

# Symbolic Obs

```{eval-rst}
.. autoclass:: minigrid.wrappers.SymbolicObsWrapper
```

# View Size

```{eval-rst}
.. autoclass:: minigrid.wrappers.ViewSizeWrapper
```
