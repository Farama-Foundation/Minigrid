"""Generate the GoToDoor preview using a policy learned from environment rewards."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw

import minigrid
from minigrid.core.actions import Actions
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX

ACTIONS = (Actions.left, Actions.right, Actions.forward, Actions.done)


def observation_state(obs):
    image = obs["image"]
    color = COLOR_TO_IDX[obs["mission"].split()[-2]]
    doors = np.argwhere(
        (image[:, :, 0] == OBJECT_TO_IDX["door"]) & (image[:, :, 1] == color)
    )
    target = tuple(doors[0]) if len(doors) else None
    # The agent looks up from the bottom center of its partial view.
    front_is_empty = image[image.shape[0] // 2, -2, 0] == OBJECT_TO_IDX["empty"]
    return target, front_is_empty


def train_policy(env):
    values = defaultdict(lambda: np.zeros(len(ACTIONS)))
    rng = np.random.default_rng(37)
    for seed in range(2500):
        obs, _ = env.reset(seed=seed)
        state = observation_state(obs)
        while True:
            if rng.random() < 0.35:
                choice = rng.integers(len(ACTIONS))
            else:
                choice = np.argmax(values[state])
            obs, reward, terminated, truncated, _ = env.step(ACTIONS[choice])
            next_state = observation_state(obs)
            target = reward if terminated else reward + 0.95 * values[next_state].max()
            values[state][choice] += 0.3 * (target - values[state][choice])
            if terminated or truncated:
                break
            state = next_state
    return values


def captioned_frame(env, mission, done=False):
    grid = Image.fromarray(env.render())
    frame = Image.new("RGB", (grid.width, grid.height + 20), "white")
    frame.paste(grid)
    caption = mission + (" (done)" if done else "")
    ImageDraw.Draw(frame).text((5, grid.height + 3), caption, fill="black")
    return frame


def generate_gotodoor_gif(path):
    gym.register_envs(minigrid)
    frames, durations = [], []
    with gym.make("MiniGrid-GoToDoor-5x5-v0", render_mode="rgb_array") as env:
        values = train_policy(env)
        # Same room and starting pose, different requested doors.
        for seed in (10238, 10593):
            obs, _ = env.reset(seed=seed)
            mission = obs["mission"]
            frames.append(captioned_frame(env, mission))
            durations.append(800)
            while True:
                action = ACTIONS[np.argmax(values[observation_state(obs)])]
                obs, reward, terminated, truncated, _ = env.step(action)
                finished = terminated or truncated
                frames.append(captioned_frame(env, mission, done=finished))
                durations.append(1200 if finished else 400)
                if finished:
                    if reward <= 0:
                        raise RuntimeError(f"Policy failed to complete {mission!r}")
                    break
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=durations, loop=0
    )


if __name__ == "__main__":
    generate_gotodoor_gif(
        Path(__file__).resolve().parents[1] / "_static/videos/minigrid/GoToDoorEnv.gif"
    )
