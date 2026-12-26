#!/usr/bin/env python3

from __future__ import annotations

import time

import gymnasium as gym

from minigrid.core.actions import Actions
from minigrid.manual_control import ManualControl
from minigrid.wrappers import ImgObsWrapper, RGBImgPartialObsWrapper


def benchmark(env_id, num_resets, num_frames):
    env = gym.make(env_id, render_mode="rgb_array")
    # Benchmark env.reset
    t0 = time.time()
    for i in range(num_resets):
        env.reset()
    t1 = time.time()
    dt = t1 - t0
    reset_time = (1000 * dt) / num_resets

    # Benchmark rendering
    t0 = time.time()
    for i in range(num_frames):
        env.render()
    t1 = time.time()
    dt = t1 - t0
    frames_per_sec = num_frames / dt

    # Create an environment with an RGB agent observation
    env = gym.make(env_id, render_mode="rgb_array")
    env = RGBImgPartialObsWrapper(env)
    env = ImgObsWrapper(env)

    env.reset()
    # Benchmark rendering in agent view
    t0 = time.time()
    for i in range(num_frames):
        obs, reward, terminated, truncated, info = env.step(0)
    t1 = time.time()
    dt = t1 - t0
    agent_view_fps = num_frames / dt

    print(f"Env reset time: {reset_time:.1f} ms")
    print(f"Rendering FPS : {frames_per_sec:.0f}")
    print(f"Agent view FPS: {agent_view_fps:.0f}")

    env.close()


def benchmark_manual_control(env_id, num_resets, num_frames, tile_size, seed=None):
    """Time the manual controller in the full-grid and agent-view windows."""

    def make_env(agent_pov):
        env = gym.make(
            env_id, render_mode="human", tile_size=tile_size, agent_pov=agent_pov
        )
        # Limit pygame's frame delay to 1 ms without changing the interactive
        # frame rate for other instances of this environment.
        env.unwrapped.metadata = {**env.unwrapped.metadata, "render_fps": 1000}
        return env

    with make_env(agent_pov=False) as env:
        controller = ManualControl(env, seed=seed)
        t0 = time.perf_counter()
        for _ in range(num_resets):
            controller.reset(seed)
        reset_time = 1000 * (time.perf_counter() - t0) / num_resets

        t0 = time.perf_counter()
        for _ in range(num_frames):
            env.render()
        frames_per_sec = num_frames / (time.perf_counter() - t0)

    # Match the RGB observation wrappers used by manual_control --agent-view.
    with make_env(agent_pov=True) as env:
        agent_env = ImgObsWrapper(RGBImgPartialObsWrapper(env, tile_size))
        controller = ManualControl(agent_env, seed=seed)
        controller.reset(seed)

        t0 = time.perf_counter()
        for _ in range(num_frames):
            controller.step(Actions.left)
        agent_view_fps = num_frames / (time.perf_counter() - t0)

    print(f"Env reset time: {reset_time:.1f} ms")
    print(f"Rendering FPS : {frames_per_sec:.0f}")
    print(f"Agent view FPS: {agent_view_fps:.0f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--env-id",
        dest="env_id",
        help="gym environment to load",
        default="MiniGrid-LavaGapS7-v0",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="random seed to generate the environment with",
        default=None,
    )
    parser.add_argument(
        "--num-resets",
        type=int,
        help="number of times to reset the environment for benchmarking",
        default=200,
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        help="number of frames to test rendering for",
        default=5000,
    )
    parser.add_argument(
        "--tile-size", type=int, help="size at which to render tiles", default=32
    )

    args = parser.parse_args()
    benchmark(args.env_id, args.num_resets, args.num_frames)

    benchmark_manual_control(
        args.env_id, args.num_resets, args.num_frames, args.tile_size, seed=args.seed
    )
