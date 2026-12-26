"""Record successful episodes of trained policies for the documentation.

Train a tabular Q-learning policy from scratch for each selected task, then
record it on fixed seeds. Save the GIF only if every recorded episode succeeds.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import repeat
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw

import minigrid
from minigrid.core.actions import Actions
from minigrid.core.constants import COLOR_TO_IDX, OBJECT_TO_IDX
from minigrid.wrappers import FullyObsWrapper

gym.register_envs(minigrid)

MOVES = (Actions.left, Actions.right, Actions.forward)
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "_static/videos/minigrid"


class TabularPolicy:
    """Map each observation and the previous state (initially None) to a Q-table key."""

    def __init__(self, actions, state_key, dtype=np.float64):
        self.actions = actions
        self.state_key = state_key
        self.values = defaultdict(lambda: np.zeros(len(actions), dtype=dtype))

    def train(
        self,
        env,
        *,
        episode_seeds,
        seed,
        epsilon,
        learning_rate,
        discount,
        random_ties=True,
    ):
        """Learn from environment rewards using an epsilon-greedy policy."""
        rng = np.random.default_rng(seed)
        for episode, reset_seed in enumerate(episode_seeds):
            obs, _ = env.reset(seed=reset_seed)
            state = self.state_key(obs, None)
            exploration = epsilon(episode)
            while True:
                scores = self.values[state]
                if rng.random() < exploration:
                    choice = rng.integers(len(self.actions))
                elif random_ties:
                    choice = rng.choice(np.flatnonzero(scores == scores.max()))
                else:
                    choice = scores.argmax()

                obs, reward, terminated, truncated, _ = env.step(self.actions[choice])
                next_state = self.state_key(obs, state)
                # A time limit does not make the next state terminal for learning.
                target = reward
                if not terminated:
                    target += discount * self.values[next_state].max()
                scores[choice] += learning_rate * (target - scores[choice])
                if terminated or truncated:
                    break
                state = next_state

            if (episode + 1) % 1000 == 0:
                print(f"Trained {episode + 1} episodes", flush=True)

    def record(self, env, path, *, seeds, durations, caption=False):
        """Save greedy rollouts with pauses at the start and end of each episode."""
        start_ms, step_ms, end_ms = durations
        frames, delays = [], []
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            mission = obs["mission"] if caption else None
            frames.append(render_frame(env, mission))
            delays.append(start_ms)
            state = None
            while True:
                state = self.state_key(obs, state)
                action = self.actions[self.values[state].argmax()]
                obs, reward, terminated, truncated, _ = env.step(action)
                finished = terminated or truncated
                frames.append(render_frame(env, mission, finished))
                delays.append(end_ms if finished else step_ms)
                if finished:
                    break
            if reward <= 0:
                raise RuntimeError(f"Policy failed on seed {seed}: {obs['mission']}")

        frames[0].save(
            path, save_all=True, append_images=frames[1:], duration=delays, loop=0
        )
        print(f"Saved {path}")


def render_frame(env, mission, done=False):
    grid = Image.fromarray(env.render())
    if mission is None:
        return grid
    frame = Image.new("RGB", (grid.width, grid.height + 20), "white")
    frame.paste(grid)
    caption = mission + (" (done)" if done else "")
    ImageDraw.Draw(frame).text((5, grid.height + 3), caption, fill="black")
    return frame


def generate_doorkey_gif(path):
    # FullyObsWrapper changes the policy's observations but delegates rendering.
    base_env = gym.make(
        "MiniGrid-DoorKey-5x5-v0", render_mode="rgb_array", tile_size=64
    )
    with FullyObsWrapper(base_env) as env:
        policy = TabularPolicy(tuple(Actions), lambda obs, _: obs["image"].tobytes())
        # Draw successive layouts from a single seeded stream.
        env.reset(seed=73)
        episodes = 10_000
        policy.train(
            env,
            episode_seeds=repeat(None, episodes),
            seed=73,
            epsilon=lambda i: max(0.05, 1.0 - i / (episodes * 0.8)),
            learning_rate=0.1,
            discount=0.99,
        )
        policy.record(env, path, seeds=(123,), durations=(700, 300, 1600))


def memory_state(obs, previous):
    tiles = obs["image"][:, :, 0]
    # Remember the cue after it leaves the agent's partial view.
    cue = previous[2] if previous is not None else 0
    front = tiles[tiles.shape[0] // 2, -2]
    if front in (OBJECT_TO_IDX["key"], OBJECT_TO_IDX["ball"]):
        cue = int(front)
    return tiles.tobytes(), obs["direction"], cue


def generate_memory_gif(path):
    with gym.make(
        "MiniGrid-MemoryS7-v0", render_mode="rgb_array", max_episode_steps=55
    ) as env:
        policy = TabularPolicy(MOVES, memory_state, dtype=np.float32)
        policy.train(
            env,
            episode_seeds=range(7500),
            seed=19,
            epsilon=lambda i: max(0.14, 0.65 - (i // 500) * 0.04),
            learning_rate=0.2,
            discount=0.97,
        )
        # Same layout, different cues and correct exits.
        policy.record(env, path, seeds=(120000, 120005), durations=(700, 200, 1000))


def gotodoor_state(obs, _):
    image = obs["image"]
    color = COLOR_TO_IDX[obs["mission"].split()[-2]]
    doors = np.argwhere(
        (image[:, :, 0] == OBJECT_TO_IDX["door"]) & (image[:, :, 1] == color)
    )
    target = tuple(doors[0]) if len(doors) else None
    # The agent looks up from the bottom center of its partial view.
    front_is_empty = image[image.shape[0] // 2, -2, 0] == OBJECT_TO_IDX["empty"]
    return target, front_is_empty


def generate_gotodoor_gif(path):
    with gym.make("MiniGrid-GoToDoor-5x5-v0", render_mode="rgb_array") as env:
        policy = TabularPolicy((*MOVES, Actions.done), gotodoor_state)
        policy.train(
            env,
            episode_seeds=range(2500),
            seed=37,
            epsilon=lambda _: 0.35,
            learning_rate=0.3,
            discount=0.95,
            random_ties=False,
        )
        # Same room and starting pose, different requested doors.
        policy.record(
            env, path, seeds=(10238, 10593), durations=(800, 400, 1200), caption=True
        )


def generate_redbluedoor_gif(path):
    base_env = gym.make("MiniGrid-RedBlueDoors-6x6-v0", render_mode="rgb_array")
    with FullyObsWrapper(base_env) as env:
        policy = TabularPolicy(
            (*MOVES, Actions.toggle), lambda obs, _: obs["image"].tobytes()
        )
        policy.train(
            env,
            episode_seeds=range(10_000),
            seed=1,
            epsilon=lambda _: 0.5,
            learning_rate=0.5,
            discount=0.9,
        )
        # Both episodes start facing the blue door, which must be opened last.
        policy.record(
            env, path, seeds=(10255, 11378), durations=(800, 300, 1200), caption=True
        )


GENERATORS = {
    "DoorKeyEnv": generate_doorkey_gif,
    "MemoryEnv": generate_memory_gif,
    "GoToDoorEnv": generate_gotodoor_gif,
    "RedBlueDoorEnv": generate_redbluedoor_gif,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "environment",
        nargs="?",
        choices=[*GENERATORS, "all"],
        default="all",
        help="Choose one environment or omit this argument to regenerate all GIFs.",
    )
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, generate in GENERATORS.items():
        if args.environment in (name, "all"):
            generate(OUTPUT_DIR / f"{name}.gif")
