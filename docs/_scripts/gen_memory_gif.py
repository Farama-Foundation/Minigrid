"""Train and render the tabular Q-learning policy used in the Memory example."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

import minigrid
from minigrid.core.constants import OBJECT_TO_IDX


def observation_key(obs, cue):
    tiles = obs["image"][:, :, 0]
    # The start-room cue can be seen immediately in front of the agent.
    # Retain it across the hallway after it leaves the partial observation.
    front = tiles[tiles.shape[0] // 2, -2]
    if front in (OBJECT_TO_IDX["key"], OBJECT_TO_IDX["ball"]):
        cue = int(front)
    return (tiles.tobytes(), obs["direction"], cue), cue


def train(env):
    rng = np.random.default_rng(19)
    # The three actions are left, right and forward.
    values = defaultdict(lambda: np.zeros(3, dtype=np.float32))
    for seed in range(7500):
        obs, _ = env.reset(seed=seed)
        state, cue = observation_key(obs, 0)
        epsilon = max(0.14, 0.65 - (seed // 500) * 0.04)
        for _ in range(55):
            scores = values[state]
            if rng.random() < epsilon:
                action = int(rng.integers(3))
            else:
                action = int(rng.choice(np.flatnonzero(scores == scores.max())))
            obs, reward, terminated, truncated, _ = env.step(action)
            next_state, cue = observation_key(obs, cue)
            target = reward
            if not (terminated or truncated):
                target += 0.97 * values[next_state].max()
            scores[action] += 0.2 * (target - scores[action])
            if terminated or truncated:
                break
            state = next_state
    return values


def generate_memory_gif(path):
    gym.register_envs(minigrid)
    env = gym.make("MiniGrid-MemoryS7-v0", render_mode="rgb_array")
    frames = []
    durations = []
    try:
        values = train(env)
        # Same start and end-room layout, different cue and correct exit.
        for seed in (120000, 120005):
            obs, _ = env.reset(seed=seed)
            cue = 0
            frames.append(Image.fromarray(env.render()))
            durations.append(700)
            for _ in range(55):
                state, cue = observation_key(obs, cue)
                obs, reward, terminated, truncated, _ = env.step(
                    int(np.argmax(values[state]))
                )
                frames.append(Image.fromarray(env.render()))
                durations.append(200)
                if terminated or truncated:
                    break
            if reward <= 0:
                raise RuntimeError(f"The learned policy failed on seed {seed}")
            durations[-1] = 1000
    finally:
        env.close()

    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=durations, loop=0
    )


if __name__ == "__main__":
    generate_memory_gif(
        Path(__file__).resolve().parents[1] / "_static/videos/minigrid/MemoryEnv.gif"
    )
