# WFC Obstacles Hogs2

![WFC Obstacles Hogs2](_static/videos/wfc/WFCObstaclesHogs2Env.gif)

|                   |                                                                                                                                                           |
|-------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------|
| Action Space      | `Discrete(7)`                                                                                                                                             |
| Observation Space | `Dict('direction': Discrete(4), 'image': Box(0, 255, (7, 7, 3), uint8), 'mission': MissionSpace(<function WFCEnv._gen_mission at 0x7c5646fc2b60>, None))` |
| Creation          | `gymnasium.make("MiniGrid-WFC-ObstaclesHogs2-v0")`                                                                                                        |

## Description

This environment procedurally generates a level using the Wave Function Collapse algorithm.
The `ObstaclesHogs2` preset learns width-2 patterns from the Hogs source image to create smaller organic obstacle clusters.

See [WFC module page](index.md) for sample images of the available presets.

Requires the optional dependencies `imageio` and `networkx` to be installed with `pip install minigrid[wfc]`.

## WFC Preset

|                                  |                  |
|----------------------------------|------------------|
| Preset                           | `ObstaclesHogs2` |
| Registered by default            | No               |
| Requires additional registration | Yes              |
| Slow preset                      | No               |

## Registration

This preset is not registered by default. Register the additional WFC preset group before creating it.

```python
import gymnasium
from minigrid.envs.wfc.config import WFC_PRESETS_INCONSISTENT, register_wfc_presets

register_wfc_presets(WFC_PRESETS_INCONSISTENT, gymnasium.register)
```

## Generation Notes

This preset is not marked as slow, but it can require many attempts to generate a consistent level.

## Mission Space

“traverse the maze to get to the goal”

## Action Space

|   Num | Name    | Action       |
|-------|---------|--------------|
|     0 | left    | Turn left    |
|     1 | right   | Turn right   |
|     2 | forward | Move forward |
|     3 | pickup  | Unused       |
|     4 | drop    | Unused       |
|     5 | toggle  | Unused       |
|     6 | done    | Unused       |

## Observation Encoding

- Each tile is encoded as a 3 dimensional tuple:
  `(OBJECT_IDX, COLOR_IDX, STATE)`
- `OBJECT_TO_IDX` and `COLOR_TO_IDX` mapping can be found in
  [minigrid/core/constants.py](../../_modules/minigrid/core/constants.md)
- `STATE` refers to the door state with 0=open, 1=closed and 2=locked (unused)

## Rewards

A reward of ‘1 - 0.9 \* (step_count / max_steps)’ is given for success, and ‘0’ for failure.

## Termination

The episode ends if any one of the following conditions is met:

1. The agent reaches the goal.
2. Timeout (see `max_steps`).

## Research

Adapted for `Minigrid` by the following work.

```bibtex
@inproceedings{garcin2024dred,
  title = {DRED: Zero-Shot Transfer in Reinforcement Learning via Data-Regularised Environment Design},
  author = {Garcin, Samuel and Doran, James and Guo, Shangmin and Lucas, Christopher G and Albrecht, Stefano V},
  booktitle = {Forty-first International Conference on Machine Learning},
  year = {2024},
}
```
