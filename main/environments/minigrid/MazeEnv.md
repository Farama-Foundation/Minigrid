# Maze

![Maze](_static/videos/minigrid/MazeEnv.gif)

|                   |                                                                                                                                                                 |
|-------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Action Space      | `Discrete(7)`                                                                                                                                                   |
| Observation Space | `Dict('direction': Discrete(4), 'image': Box(0, 255, (7, 7, 3), uint8), 'mission': MissionSpace(<function MazeEnv._gen_mission_lava at 0x7f14b8c61300>, None))` |
| Creation          | `gymnasium.make("MiniGrid-MazeLavaS15-v0")`                                                                                                                     |

## Description

A randomly generated perfect maze. The agent starts in a passage along the
left edge and must reach a green goal along the right edge. The randomized
Prim-style generator grows connected passages by opening a frontier wall
only when it has exactly one adjacent passage, preventing cycles.

Interior obstacles are lava by default, or walls with `obstacle_type=Wall`.
The outer boundary is always walls. Resetting with the same seed reproduces
the maze, entrance and goal. The default observation is partial; walls block
sight and lava retains MiniGrid’s usual transparent visibility behavior.
`FullyObsWrapper` exposes the full grid.

![Example wall and lava mazes](_static/images/maze_examples.png)

## Baselines

Across maze seeds 0-99, a full-map breadth-first planner solved all six
configurations. Mean action counts (including turns) were 15.47, 21.41 and
32.36 for sizes 9, 11 and 15. Uniformly sampling all seven actions with a
NumPy RNG seeded by the maze seed gave wall success rates of 3%, 4% and 0%,
and lava rates of 0%, 1% and 0%, within the default budget. These are planning
and random-policy baselines, not partial-observation training results.

## Mission Space

Depending on the `obstacle_type` parameter:

- `Lava` - “avoid the lava and get to the green goal square”
- otherwise - “find the opening and get to the green goal square”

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

Success gives `1 - 0.9 * step_count / max_steps`; failure gives zero.

## Termination

The episode ends if any one of the following conditions is met:

1. The agent reaches the goal.
2. The agent falls into lava.
3. Timeout (see `max_steps`).

## Registered Configurations

`size` must be an odd integer of at least 5. The default step budget is
`4 * size**2`; smaller custom budgets may prevent completion.

- `MiniGrid-MazeS9-v0`
- `MiniGrid-MazeS11-v0`
- `MiniGrid-MazeS15-v0`
- `MiniGrid-MazeLavaS9-v0`
- `MiniGrid-MazeLavaS11-v0`
- `MiniGrid-MazeLavaS15-v0`
