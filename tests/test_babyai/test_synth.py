from __future__ import annotations

import gymnasium as gym
import pytest

from minigrid.core.mission import MissionSpace
from minigrid.core.roomgrid import RoomGrid
from minigrid.core.world_object import Ball
from minigrid.envs.babyai import Synth


@pytest.mark.parametrize(
    "env_id, num_cols, num_dists, width",
    [
        ("BabyAI-SynthS5R2-v0", 3, 18, 13),
        ("BabyAI-SynthS5R2-v1", 2, 7, 9),
    ],
)
def test_synth_s5r2_layout(env_id, num_cols, num_dists, width):
    """Keep both the legacy MiniGrid layout and the original BabyAI layout."""
    with gym.make(env_id) as env:
        level = env.unwrapped
        assert isinstance(level, Synth)
        assert (level.num_rows, level.num_cols, level.room_size) == (2, num_cols, 5)
        assert level.num_dists == num_dists
        assert (level.width, level.height) == (width, 9)

        # Seed 1741 requires retrying agent placement in the crowded v0 layout.
        for seed in (0, 1, 2, 3, 4, 1741):
            obs, _ = env.reset(seed=seed)
            assert env.observation_space.contains(obs)
            # A locked room adds one key to the distractors.
            num_objs = sum(
                cell is not None and cell.type in ("key", "ball", "box")
                for cell in level.grid.grid
            )
            assert num_objs == num_dists + (level.locked_room is not None)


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
