# Playground

![Playground](_static/videos/minigrid/PlaygroundEnv.gif)

|                   |                                                                                                                                                                  |
|-------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Action Space      | `Discrete(7)`                                                                                                                                                    |
| Observation Space | `Dict('direction': Discrete(4), 'image': Box(0, 255, (7, 7, 3), uint8), 'mission': MissionSpace(<function PlaygroundEnv._gen_mission at 0x7c564870e8e0>, None))` |
| Creation          | `gymnasium.make("MiniGrid-Playground-v0")`                                                                                                                       |

Environment with multiple rooms and random objects.
This environment has no specific goals or rewards.
