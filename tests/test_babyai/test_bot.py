from __future__ import annotations

import gymnasium as gym
import pytest

from minigrid.utils.baby_ai_bot import BabyAIBot

# see discussion starting here: https://github.com/Farama-Foundation/Minigrid/pull/381#issuecomment-1646800992
broken_bonus_envs = {
    "BabyAI-PutNextS5N2Carrying-v1",
    "BabyAI-PutNextS6N3Carrying-v1",
    "BabyAI-PutNextS7N4Carrying-v1",
    "BabyAI-KeyInBox-v0",
}

# get all babyai envs (except the broken ones)
babyai_envs = []
for k_i in gym.envs.registry.keys():
    if k_i.split("-")[0] == "BabyAI":
        if k_i not in broken_bonus_envs:
            babyai_envs.append(k_i)


# A single replan can get stuck before the step limit is reached.
@pytest.mark.timeout(10)
@pytest.mark.parametrize("env_id", babyai_envs)
@pytest.mark.parametrize("seed", range(5))
def test_bot(env_id, seed):
    """
    The BabyAI Bot should be able to solve all BabyAI environments,
    allowing us therefore to generate demonstrations.
    """
    with gym.make(env_id) as env:
        env.reset(seed=seed)
        num_steps = env.unwrapped.max_steps
        expert = BabyAIBot(env)
        last_action = None
        for _ in range(num_steps):
            last_action = expert.replan(last_action)
            _, reward, terminated, truncated, _ = env.step(last_action)
            if terminated or truncated:
                assert terminated and reward > 0, env.unwrapped.mission
                return

        pytest.fail(
            f"Bot did not solve {env.unwrapped.mission!r} within {num_steps} steps"
        )
