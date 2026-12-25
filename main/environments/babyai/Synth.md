# Synth

![Synth](_static/videos/babyai/Synth.gif)

|                   |                                                                                                                                                                       |
|-------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Action Space      | `Discrete(7)`                                                                                                                                                         |
| Observation Space | `Dict('direction': Discrete(4), 'image': Box(0, 255, (7, 7, 3), uint8), 'mission': MissionSpace(<function BabyAIMissionSpace._gen_mission at 0x7fc638391f80>, None))` |
| Creation          | `gymnasium.make("BabyAI-SynthS5R2-v1")`                                                                                                                               |

## Description

Union of all instructions from PutNext, Open, Goto and PickUp.
The agent may need to move objects around. The agent may have
to unlock the door, but only if it is explicitly referred by
the instruction.

Competencies: Maze, Unblock, Unlock, GoTo, PickUp, PutNext, Open

## Mission Space

“go to the {color} {type}”

or

“pick up a/the {color} {type}”

or

“open the {color} door”

or

“put the {color} {type} next to the {color} {type}”

{color} is the color of the box. Can be “red”, “green”, “blue”, “purple”,
“yellow” or “grey”.

{type} is the type of the object. Can be “ball”, “box” or “key”.

## Action Space

|   Num | Name    | Action            |
|-------|---------|-------------------|
|     0 | left    | Turn left         |
|     1 | right   | Turn right        |
|     2 | forward | Move forward      |
|     3 | pickup  | Pick up an object |
|     4 | drop    | Drops held item   |
|     5 | toggle  | Open/closes door  |
|     6 | done    | Unused            |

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

1. The agent achieves the task.
2. Timeout (see `max_steps`).

## Registered Configurations

- `BabyAI-Synth-v0`
- `BabyAI-SynthS5R2-v0` (deprecated, preserves MiniGrid’s 2×3 layout of 5×5 rooms with 18 distractors)
- `BabyAI-SynthS5R2-v1` (matches the original BabyAI 2×2 layout of 5×5 rooms with 7 distractors)
