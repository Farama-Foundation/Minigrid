"""Regression tests for https://github.com/Farama-Foundation/Minigrid/pull/447."""

from __future__ import annotations

import gymnasium as gym
import pytest

from minigrid.core.actions import Actions
from minigrid.core.constants import DIR_TO_VEC
from minigrid.core.world_object import Box


@pytest.mark.parametrize(
    "env_id",
    [
        "MiniGrid-BlockedUnlockPickup-v0",
        "MiniGrid-UnlockPickup-v0",
        "BabyAI-BlockedUnlockPickup-v0",
        "BabyAI-UnlockPickup-v0",
        "BabyAI-UnlockPickupDist-v0",
    ],
)
def test_toggle_does_not_delete_mission_box(env_id):
    env = gym.make(env_id)
    env.reset(seed=1)
    env = env.unwrapped

    # the mission is "pick up the [color] box"
    words = env.mission.split()
    color = words[-2] if words[-2] != "the" else None
    box_pos = next(
        (x, y)
        for x in range(env.grid.width)
        for y in range(env.grid.height)
        if isinstance(env.grid.get(x, y), Box)
        and color in (None, env.grid.get(x, y).color)
    )
    box = env.grid.get(*box_pos)

    # stand the agent next to the box, facing it
    for direction, (dx, dy) in enumerate(DIR_TO_VEC):
        pos = (box_pos[0] - dx, box_pos[1] - dy)
        if env.grid.get(*pos) is None:
            env.agent_pos = pos
            env.agent_dir = direction
            break

    assert env.grid.get(*env.front_pos) is box
    env.step(Actions.toggle)
    assert env.grid.get(*box_pos) is box

    env.step(Actions.pickup)
    assert env.carrying is box
    env.close()
