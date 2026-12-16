# Synth Loc

![Synth Loc](_static/videos/babyai/SynthLoc.gif)

|                   |                                                                                                                                                                       |
|-------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Action Space      | `Discrete(7)`                                                                                                                                                         |
| Observation Space | `Dict('direction': Discrete(4), 'image': Box(0, 255, (7, 7, 3), uint8), 'mission': MissionSpace(<function BabyAIMissionSpace._gen_mission at 0x70c1a9b7ff60>, None))` |
| Creation          | `gymnasium.make("BabyAI-SynthLoc-v0")`                                                                                                                                |

## Description

Like Synth, but a significant share of object descriptions involves
location language like in PickUpLoc. No implicit unlocking.

Competencies: Maze, Unblock, Unlock, GoTo, PickUp, PutNext, Open, Loc

## Mission Space

“go to the {color} {type} {location}”

or

“pick up a/the {color} {type} {location}”

or

“open the {color} door {location}”

or

“put the {color} {type} {location} next to the {color} {type} {location}”

{color} is the color of the box. Can be “red”, “green”, “blue”, “purple”,
“yellow” or “grey”.

{type} is the type of the object. Can be “ball”, “box” or “key”.

{location} can be “ “, “in front of you”, “behind you”, “on your left”
or “on your right”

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

- `BabyAI-SynthLoc-v0`
