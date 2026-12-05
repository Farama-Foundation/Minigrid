from __future__ import annotations

import gymnasium as gym
import pytest

from minigrid.core.mission import MissionSpace
from minigrid.core.roomgrid import RoomGrid
from minigrid.core.world_object import Ball
from minigrid.envs.babyai import Synth


def test_synth_s5r2_layout():
    """SynthS5R2 follows the original BabyAI level: a 2x2 grid of 5x5 rooms
    with 7 distractors"""
    env = gym.make("BabyAI-SynthS5R2-v0").unwrapped
    assert isinstance(env, Synth)
    assert (env.num_rows, env.num_cols, env.room_size) == (2, 2, 5)
    assert env.num_dists == 7

    for seed in range(5):
        env.reset(seed=seed)
        assert (env.width, env.height) == (9, 9)
        # 7 distractors, plus the key of the locked room when there is one
        num_objs = sum(
            cell is not None and cell.type in ("key", "ball", "box")
            for cell in env.grid.grid
        )
        assert num_objs == 7 + (env.locked_room is not None)


def test_place_agent_gives_up_when_every_free_cell_faces_an_object():
    """`RoomGrid.place_agent` used to loop forever here, which made the crowded
    SynthS5R2 level hang in CI for some seeds"""
    env = RoomGrid(
        room_size=5,
        num_rows=1,
        num_cols=1,
        mission_space=MissionSpace(mission_func=lambda: "test"),
    )
    env.reset(seed=0)

    # Fill the 3x3 room interior except its center, which then faces a ball in
    # every direction
    for x in range(1, 4):
        for y in range(1, 4):
            env.grid.set(x, y, None if (x, y) == (2, 2) else Ball())

    with pytest.raises(RecursionError):
        env.place_agent(0, 0)
