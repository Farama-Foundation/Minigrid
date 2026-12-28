"""Record documentation GIFs using seeded random actions.

Skip the trained previews managed by gen_policy_gifs.py and the separately
recorded Maze solution. This script never trains a policy.
"""

from __future__ import annotations

import os

import gymnasium
from gen_policy_gifs import GENERATORS as TRAINED_GENERATORS
from PIL import Image

import minigrid

gymnasium.register_envs(minigrid)

# how many steps to record an env for
LENGTH = 300

output_dir = os.path.join(os.path.dirname(__file__), "..", "_static", "videos")


def random_policy_envs(specs):
    """Yield the first registered variant for each random preview."""
    excluded = {*TRAINED_GENERATORS, "MazeEnv"}
    seen = set()
    for spec in specs:
        if not isinstance(spec.entry_point, str):
            continue
        module, _, name = spec.entry_point.partition(":")
        if not module.startswith("minigrid."):
            continue

        # Group minigrid.envs, minigrid.envs.babyai and minigrid.envs.wfc separately.
        env_type = "minigrid" if module == "minigrid.envs" else module.split(".")[-1]
        if name == "WFCEnv":
            name = spec.kwargs["wfc_config"]
        if name in excluded or name in seen:
            continue
        seen.add(name)
        yield spec, env_type, name


if __name__ == "__main__":
    from tqdm import tqdm

    previews = list(random_policy_envs(gymnasium.registry.values()))
    for env_spec, env_type, env_name in tqdm(previews):
        os.makedirs(os.path.join(output_dir, env_type), exist_ok=True)
        path = os.path.join(output_dir, env_type, env_name + ".gif")

        # Allow other previews to run if an optional dependency is missing.
        try:
            env = gymnasium.make(env_spec.id, render_mode="rgb_array")
            env.reset(seed=123)
            env.action_space.seed(123)

            # the gymnasium needs to be rgb renderable
            if not ("rgb_array" in env.metadata["render_modes"]):
                continue

            # obtain and save LENGTH frames worth of steps
            frames = []
            t = 0
            while True:
                state, info = env.reset()
                terminated, truncated = False, False
                while not (terminated or truncated) and len(frames) <= LENGTH:
                    frame = env.render()
                    frames.append(Image.fromarray(frame))
                    action = env.action_space.sample()

                    # Slow down movement by stepping once every ten frames.
                    if t % 10 == 0:
                        state_next, reward, terminated, truncated, info = env.step(
                            action
                        )
                    t += 1

                if len(frames) > LENGTH:
                    break

            env.close()

            frames[0].save(
                path,
                save_all=True,
                append_images=frames[1:],
                duration=50,
                loop=0,
            )
            print("Saved: " + env_name)

        except Exception as e:
            print(f"Error generating {env_name}: {e}")
