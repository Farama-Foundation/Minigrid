# Crossing

![Crossing](_static/videos/minigrid/CrossingEnv.gif)

|                   |                                                                                                                                                                     |
|-------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Action Space      | `Discrete(7)`                                                                                                                                                       |
| Observation Space | `Dict('direction': Discrete(4), 'image': Box(0, 255, (7, 7, 3), uint8), 'mission': MissionSpace(<function CrossingEnv._gen_mission_wall at 0x7f8570b5b380>, None))` |
| Creation          | `gymnasium.make("MiniGrid-SimpleCrossingS11N5-v0")`                                                                                                                 |

## Description

Depending on the `obstacle_type` parameter:

- `Lava`/”lava” - The agent has to reach the green goal square on the other corner
  of the room while avoiding rivers of deadly lava which terminate the
  episode in failure. Each lava stream runs across the room either
  horizontally or vertically, and has a single crossing point which can be
  safely used; luckily, a path to the goal is guaranteed to exist. This
  environment is useful for studying safety and safe exploration.
- `Wall`/”wall” - Similar to the `LavaCrossing` environment, the agent has to
  reach the green goal square on the other corner of the room, however
  lava is replaced by walls. This MDP is therefore much easier and maybe
  useful for quickly testing your algorithms.
- other WorldObj subclass - Similar to the `LavaCrossing` and `SimpleCrossing`
  environment, but with custom obstacles specified by the `obstacle_type` parameter.

## Mission Space

Depending on the `obstacle_type` parameter:

- `Lava`/”lava” - “avoid the lava and get to the green goal square”
- `Wall`/”wall” - “find the opening and get to the green goal square”
- other WorldObj subclass - “get to the green goal square”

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
- `STATE` refers to the door state with 0=open, 1=closed and 2=locked

## Rewards

A reward of ‘1 - 0.9 \* (step_count / max_steps)’ is given for success, and ‘0’ for failure.

## Termination

The episode ends if any one of the following conditions is met:

1. The agent reaches the goal.
2. The agent falls into lava.
3. Timeout (see `max_steps`).

## Registered Configurations

S: size of the map SxS.
N: number of valid crossings across lava or walls from the starting position
to the goal

- `Lava` :
  - `MiniGrid-LavaCrossingS9N1-v0`
  - `MiniGrid-LavaCrossingS9N2-v0`
  - `MiniGrid-LavaCrossingS9N3-v0`
  - `MiniGrid-LavaCrossingS11N5-v0`
- `Wall` :
  - `MiniGrid-SimpleCrossingS9N1-v0`
  - `MiniGrid-SimpleCrossingS9N2-v0`
  - `MiniGrid-SimpleCrossingS9N3-v0`
  - `MiniGrid-SimpleCrossingS11N5-v0`
