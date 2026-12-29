from __future__ import annotations

import gymnasium as gym
import pytest

from minigrid.core.constants import COLOR_NAMES
from minigrid.core.world_object import Ball, Box

TESTING_ENVS = [
    "MiniGrid-ObstructedMaze-2Dlhb-v1",
    "MiniGrid-ObstructedMaze-1Q-v1",
    "MiniGrid-ObstructedMaze-2Q-v1",
    "MiniGrid-ObstructedMaze-2Q-v2",
    "MiniGrid-ObstructedMaze-Full-v1",
]


def find_ball_room(env):
    for obj in env.unwrapped.grid.grid:
        if isinstance(obj, Ball) and obj.color == COLOR_NAMES[0]:
            return env.unwrapped.room_from_pos(*obj.cur_pos)


def find_target_key(env, color):
    for obj in env.unwrapped.grid.grid:
        if isinstance(obj, Box) and obj.contains.color == color:
            return True
    return False


def env_test(env_id, repeats=10000):
    env = gym.make(env_id)

    cnt = 0
    for _ in range(repeats):
        env.reset()
        ball_room = find_ball_room(env)
        ball_room_doors = list(filter(None, ball_room.doors))
        keys_exit = [find_target_key(env, door.color) for door in ball_room_doors]
        if not any(keys_exit):
            cnt += 1

    return (cnt / repeats) * 100


@pytest.mark.parametrize("env_id", TESTING_ENVS)
def test_solvable_env(env_id):
    assert env_test(env_id) == 0, f"{env_id} is unsolvable."


@pytest.mark.parametrize(
    "version, start_room", [("v0", (2, 1)), ("v1", (2, 1)), ("v2", (1, 1))]
)
def test_2q_starting_room(version, start_room):
    """Only v2 starts in the middle room. The target corners stay the same."""
    with gym.make(f"MiniGrid-ObstructedMaze-2Q-{version}") as env:
        maze = env.unwrapped
        for seed in range(20):
            env.reset(seed=seed)
            assert maze.room_from_pos(*maze.agent_pos) is maze.get_room(*start_room)
            assert find_ball_room(env) in (maze.get_room(2, 0), maze.get_room(2, 2))


def main():
    """
    Test the frequency of unsolvable situation in this environment, including
    MiniGrid-ObstructedMaze-2Dlhb, -1Q, -2Q, and -Full. The reason for the unsolvable
    situation is that in the v0 version of these environments, the box containing
    the key to the door connecting the upper-right room may be covered by the
    blocking ball of the door connecting the lower-right room.

    Note: Covering that occurs in MiniGrid-ObstructedMaze-Full won't lead to an
    unsolvable situation.

    Expected probability of unsolvable situation:
    - MiniGrid-ObstructedMaze-2Dlhb-v0: 1 / 15 = 6.67%
    - MiniGrid-ObstructedMaze-1Q-v0: 1/ 15 = 6.67%
    - MiniGrid-ObstructedMaze-2Q-v0: 1 / 30 = 3.33%
    - MiniGrid-ObstructedMaze-Full-v0: 0%
    """

    for env_id in (
        "MiniGrid-ObstructedMaze-2Dlhb-v0",
        "MiniGrid-ObstructedMaze-1Q-v0",
        "MiniGrid-ObstructedMaze-2Q-v0",
        "MiniGrid-ObstructedMaze-Full-v0",
        *TESTING_ENVS,
    ):
        print(f"{env_id}: {env_test(env_id):.2f}% unsolvable.")


if __name__ == "__main__":
    main()
