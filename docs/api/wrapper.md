---
title: Wrapper
lastpage:
myst:
  all_links_external: true
---

## Wrapper
Wraps an environment to allow a modular transformation of the :meth:`step` and :meth:`reset` methods. This class is the base class for all wrappers. The subclass could override some methods to change the behavior of the original environment without touching the original code. Note: Don't forget to call ``super().__init__(env)`` if the subclass overrides :meth:`__init__`.

MiniGrid is built to support tasks involving natural language and sparse rewards.
The observations are dictionaries, with an 'image' field, partially observable
view of the environment, a 'mission' field which is a textual string
describing the objective the agent should reach to get a reward, and a 'direction'
field which can be used as an optional compass. Using dictionaries makes it
easy for you to add additional information to observations
if you need to, without having to encode everything into a single tensor.

There are a variety of wrappers to change the observation format available in [minigrid/wrappers.py](https://github.com/Farama-Foundation/Minigrid/blob/main/minigrid/wrappers.py).
If your RL code expects one single tensor for observations, take a look at `FlatObsWrapper`.
There is also an `ImgObsWrapper` that gets rid of the 'mission' field in observations, leaving only the image field tensor.

Please note that the default observation format is a partially observable view of the environment using a
compact and efficient encoding, with 3 input values per visible grid cell, 7x7x3 values total.
These values are **not pixels**. If you want to obtain an array of RGB pixels as observations instead,
use the `RGBImgPartialObsWrapper`. You can use it as follows:

```python
import gymnasium as gym
from minigrid.wrappers import RGBImgPartialObsWrapper, ImgObsWrapper

env = gym.make('MiniGrid-Empty-8x8-v0')
env = RGBImgPartialObsWrapper(env) # Get pixel observations
env = ImgObsWrapper(env) # Get rid of the 'mission' field
obs, _ = env.reset() # This now produces an RGB tensor only
```

For a custom RGB view, apply `ViewSizeWrapper` first to set the field of view
in tiles, then apply `RGBImgPartialObsWrapper` to render it. A five-tile view
with eight pixels per tile produces a 40 × 40 RGB image. Apply `ImgObsWrapper`
last if you only need the image.

```python
from minigrid.wrappers import ViewSizeWrapper

env = gym.make("MiniGrid-Empty-8x8-v0")
env = ViewSizeWrapper(env, agent_view_size=5)
env = RGBImgPartialObsWrapper(env, tile_size=8)
obs, _ = env.reset(seed=10)
assert obs["image"].shape == (40, 40, 3)
```

Reversing the order makes `ViewSizeWrapper` replace the RGB image with a
5 × 5 grid of object, color and state codes. For this compact encoding,
use `ViewSizeWrapper` alone to avoid rendering an unused image.

Custom environments can render resized views by accepting the keyword
`agent_view_size` in `get_pov_render` and passing it to `super().get_pov_render`.
If an override only accepts `tile_size`, the wrappers use it for the default
view and use MiniGrid's standard renderer for other sizes.

```{toctree}
:hidden:
wrappers
```
