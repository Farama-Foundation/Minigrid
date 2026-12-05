from __future__ import annotations

import gymnasium as gym

from minigrid.envs.babyai import Synth


def test_synth_s5r2_v1_layout():
    """SynthS5R2-v1 follows the original BabyAI level: a 2x2 grid of 5x5 rooms
    with 7 distractors"""
    env = gym.make("BabyAI-SynthS5R2-v1").unwrapped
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
