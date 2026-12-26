# Open Doors Order

![Open Doors Order](_static/videos/babyai/OpenDoorsOrder.gif)

|                   |                                                                                                                                                                       |
|-------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Action Space      | `Discrete(7)`                                                                                                                                                         |
| Observation Space | `Dict('direction': Discrete(4), 'image': Box(0, 255, (7, 7, 3), uint8), 'mission': MissionSpace(<function BabyAIMissionSpace._gen_mission at 0x7f748c991f80>, None))` |
| Creation          | `gymnasium.make("BabyAI-OpenDoorsOrderN4Debug-v1")`                                                                                                                   |

## Description

Open one or two doors in the order specified.

## Mission Space

“open the {color} door, then open the {color} door”

or

“open the {color} door after you open the {color} door”

or

“open the {color} door”

{color} is the color of the box. Can be “red”, “green”, “blue”, “purple”,
“yellow” or “grey”.

## Action Space

|   Num | Name    | Action            |
|-------|---------|-------------------|
|     0 | left    | Turn left         |
|     1 | right   | Turn right        |
|     2 | forward | Move forward      |
|     3 | pickup  | Pick up an object |
|     4 | drop    | Unused            |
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

1. The agent opens the door.
2. Timeout (see `max_steps`).

## Registered Configurations

- `BabyAI-OpenDoorsOrderN2-v0`
- `BabyAI-OpenDoorsOrderN4-v0`
- `BabyAI-OpenDoorsOrderN2Debug-v1`
- `BabyAI-OpenDoorsOrderN4Debug-v1`
