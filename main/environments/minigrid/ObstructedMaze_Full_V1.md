# Obstructed Maze Full V1

![Obstructed Maze Full V1](_static/videos/minigrid/ObstructedMaze_Full_V1.gif)

|                   |                                                                                                                                                                            |
|-------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Action Space      | `Discrete(7)`                                                                                                                                                              |
| Observation Space | `Dict('direction': Discrete(4), 'image': Box(0, 255, (7, 7, 3), uint8), 'mission': MissionSpace(<function ObstructedMazeEnv._gen_mission at 0x7e7b2fb85f80>, [['blue']]))` |
| Creation          | `gymnasium.make("MiniGrid-ObstructedMaze-Full-v1")`                                                                                                                        |

A blue ball is hidden in one of the 4 corners of a 3x3 maze. Doors
are locked, doors are obstructed by a ball and keys are hidden in
boxes.

All doors and their corresponding blocking balls will be added first,
followed by the boxes containing the keys.

## Registered Configurations

“NDl” are the number of doors locked.
“h” if the key is hidden in a box.
“b” if the door is obstructed by a ball.
“Q” number of quarters that will have doors and keys out of the 9 that the
map already has.
“Full” 3x3 maze with “h” and “b” options.
“v1” prevents the key from being covered by the blocking ball. Only 2Dlhb, 1Q, 2Q, and Full are
updated to v1. Other configurations won’t face this issue because there is no blocking ball (1Dl,
1Dlh, 2Dl, 2Dlh) or the only blocking ball is added before the key (1Dlhb).

- `MiniGrid-ObstructedMaze-1Dl-v0`
- `MiniGrid-ObstructedMaze-1Dlh-v0`
- `MiniGrid-ObstructedMaze-1Dlhb-v0`
- `MiniGrid-ObstructedMaze-2Dl-v0`
- `MiniGrid-ObstructedMaze-2Dlh-v0`
- `MiniGrid-ObstructedMaze-2Dlhb-v0` (deprecated)
- `MiniGrid-ObstructedMaze-2Dlhb-v1`
- `MiniGrid-ObstructedMaze-1Q-v0` (deprecated)
- `MiniGrid-ObstructedMaze-1Q-v1`
- `MiniGrid-ObstructedMaze-2Q-v0` (deprecated)
- `MiniGrid-ObstructedMaze-2Q-v1` (deprecated)
- `MiniGrid-ObstructedMaze-2Q-v2`
- `MiniGrid-ObstructedMaze-Full-v0` (deprecated)
- `MiniGrid-ObstructedMaze-Full-v1`
