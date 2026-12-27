from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

from minigrid.core.actions import Actions

pytest.importorskip("networkx")
pytest.importorskip("imageio")


@pytest.mark.parametrize("ensure_connected", [True, False])
def test_wfc_retries_single_empty_cell(ensure_connected):
    """The first solution for this seed has room for only one endpoint."""
    with gym.make(
        "MiniGrid-WFC-MazeSimple-v0", size=4, ensure_connected=ensure_connected
    ) as env:
        obs, _ = env.reset(seed=2)
        assert obs in env.observation_space
        grid = env.unwrapped.grid.encode()
        start = env.unwrapped.agent_pos
        env.step(Actions.left)
        env.step(Actions.left)
        _, reward, terminated, truncated, _ = env.step(Actions.forward)
        assert terminated and not truncated
        assert reward == pytest.approx(1 - 0.9 * 3 / env.unwrapped.max_steps)

        env.reset(seed=2)
        np.testing.assert_array_equal(env.unwrapped.grid.encode(), grid)
        np.testing.assert_array_equal(env.unwrapped.agent_pos, start)


def test_wfc_isolated_cells_respect_connectivity_and_attempt_limit():
    """The first pattern has three empty cells, all isolated."""
    env_id = "MiniGrid-WFC-DungeonMazeScaled-v0"
    with gym.make(env_id, size=5) as env:
        env.unwrapped.max_attempts = 1
        with pytest.raises(RuntimeError, match="within 1 attempts"):
            env.reset(seed=0)

    with gym.make(env_id, size=5, ensure_connected=False) as env:
        env.unwrapped.max_attempts = 1
        env.reset(seed=0)
        assert tuple(env.unwrapped.agent_pos) == (1, 1)
        assert env.unwrapped.grid.get(3, 1).type == "goal"


def test_wfc_requires_space_for_two_endpoints():
    with pytest.raises(ValueError, match="at least 4"):
        gym.make("MiniGrid-WFC-MazeSimple-v0", size=3)
