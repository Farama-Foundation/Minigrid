from __future__ import annotations

import hashlib
import json
import pickle
import re
import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.envs.registration import EnvSpec
from gymnasium.utils.env_checker import check_env, data_equivalence

from minigrid.core.actions import Actions
from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Ball, Door, Goal, Key, Wall
from minigrid.envs import MemoryEnv
from minigrid.minigrid_env import MiniGridEnv
from tests.utils import all_testing_env_specs, assert_equals

CHECK_ENV_IGNORE_WARNINGS = [
    f"\x1b[33mWARN: {message}\x1b[0m"
    for message in [
        "A Box observation space minimum value is -infinity. This is probably too low.",
        "A Box observation space maximum value is -infinity. This is probably too high.",
        "For Box action spaces, we recommend using a symmetric and normalized space (range=[-1, 1] or [0, 1]). See https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips.html for more information.",
    ]
] + [
    "The system font 'freesansbold.ttf' couldn't be found. Did you mean: 'freesansbold', 'freesans'? Verify your font name input. Using the default font instead.",
]


@pytest.mark.parametrize(
    "spec", all_testing_env_specs, ids=[spec.id for spec in all_testing_env_specs]
)
def test_env(spec):
    # Capture warnings
    env = spec.make(disable_env_checker=True).unwrapped
    warnings.simplefilter("always")
    # Test if env adheres to Gym API
    with warnings.catch_warnings(record=True) as w:
        check_env(env)
    for warning in w:
        if warning.message.args[0] not in CHECK_ENV_IGNORE_WARNINGS:
            raise gym.error.Error(f"Unexpected warning: {warning.message}")


# Note that this precludes running this test in multiple threads.
# However, we probably already can't do multithreading due to some environments.
SEED = 0
NUM_STEPS = 50


@pytest.mark.parametrize(
    "env_spec", all_testing_env_specs, ids=[env.id for env in all_testing_env_specs]
)
def test_env_determinism_rollout(env_spec: EnvSpec):
    """Run a rollout with two environments and assert equality.

    This test run a rollout of NUM_STEPS steps with two environments
    initialized with the same seed and assert that:

    - observation after first reset are the same
    - same actions are sampled by the two envs
    - observations are contained in the observation space
    - obs, rew, terminated, truncated and info are equals between the two envs
    """
    # Don't check rollout equality if it's a nondeterministic environment.
    if env_spec.nondeterministic is True:
        return

    env_1 = env_spec.make(disable_env_checker=True)
    env_2 = env_spec.make(disable_env_checker=True)

    initial_obs_1 = env_1.reset(seed=SEED)
    initial_obs_2 = env_2.reset(seed=SEED)
    assert_equals(initial_obs_1, initial_obs_2)

    env_1.action_space.seed(SEED)

    for time_step in range(NUM_STEPS):
        # We don't evaluate the determinism of actions
        action = env_1.action_space.sample()

        obs_1, rew_1, terminated_1, truncated_1, info_1 = env_1.step(action)
        obs_2, rew_2, terminated_2, truncated_2, info_2 = env_2.step(action)

        assert_equals(obs_1, obs_2, f"[{time_step}] ")
        assert env_1.observation_space.contains(
            obs_1
        )  # obs_2 verified by previous assertion

        assert rew_1 == rew_2, f"[{time_step}] reward 1={rew_1}, reward 2={rew_2}"
        assert (
            terminated_1 == terminated_2
        ), f"[{time_step}] terminated 1={terminated_1}, terminated 2={terminated_2}"
        assert (
            truncated_1 == truncated_2
        ), f"[{time_step}] truncated 1={truncated_1}, truncated 2={truncated_2}"
        assert_equals(info_1, info_2, f"[{time_step}] ")

        if (
            terminated_1 or truncated_1
        ):  # terminated_2 and truncated_2 verified by previous assertion
            env_1.reset(seed=SEED)
            env_2.reset(seed=SEED)

    env_1.close()
    env_2.close()


@pytest.mark.parametrize(
    "spec", all_testing_env_specs, ids=[spec.id for spec in all_testing_env_specs]
)
def test_render_modes(spec):
    env = spec.make()

    for mode in env.metadata.get("render_modes", []):
        if mode != "human":
            new_env = spec.make(render_mode=mode)

            new_env.reset()
            new_env.step(new_env.action_space.sample())
            new_env.render()


def test_pov_render_highlight():
    frames = {}
    for highlight in [True, False]:
        env = gym.make(
            "MiniGrid-Empty-8x8-v0",
            render_mode="rgb_array",
            agent_pov=True,
            highlight=highlight,
        )
        env.reset(seed=0)
        frames[highlight] = env.render()
        frame = env.unwrapped.get_frame(highlight=highlight, agent_pov=True)
        np.testing.assert_array_equal(frame, frames[highlight])

    assert not np.array_equal(frames[True], frames[False])


def test_pov_render_resized_without_highlight():
    with gym.make("MiniGrid-Empty-8x8-v0") as env:
        env.reset(seed=0)
        base = env.unwrapped
        assert isinstance(base, MiniGridEnv)
        grid, _ = base.gen_obs_grid(5)
        expected = grid.render(8, agent_pos=(2, 4), agent_dir=3)

        # The second positional argument still controls highlighting.
        frame = base.get_pov_render(8, False, agent_view_size=5)
        np.testing.assert_array_equal(frame, expected)
        assert base.agent_view_size == 7


def test_pov_render_legacy_override(monkeypatch):
    with gym.make("MiniGrid-Empty-8x8-v0") as env:
        env.reset(seed=0)
        base = env.unwrapped
        frame = base.get_pov_render(8)
        monkeypatch.setattr(base, "get_pov_render", lambda tile_size: frame)
        assert base.get_frame(tile_size=8, agent_pov=True) is frame


@pytest.mark.parametrize(
    "spec", all_testing_env_specs, ids=[spec.id for spec in all_testing_env_specs]
)
def test_spec_json_serialization(spec):
    serialized = spec.to_json()
    assert json.loads(serialized)["id"] == spec.id


def test_observation_rotations_and_padding():
    """Project world coordinates into each view, including off-grid padding."""
    with gym.make("MiniGrid-Empty-5x5-v0", agent_view_size=7) as env:
        env.reset(seed=0)
        base = env.unwrapped
        base.grid.set(2, 3, Ball("blue"))
        base.carrying = Key("yellow")
        for _ in range(4):
            obs, *_ = env.step(Actions.right)
            assert env.observation_space.contains(obs)
            expected = np.full((7, 7, 3), Wall().encode(), dtype=np.uint8)
            for x in range(base.width):
                for y in range(base.height):
                    pos = base.relative_coords(x, y)
                    if pos is not None:
                        cell = base.grid.get(x, y)
                        expected[pos] = (
                            cell.encode() if cell else (OBJECT_TO_IDX["empty"], 0, 0)
                        )
            expected[3, 6] = base.carrying.encode()
            np.testing.assert_array_equal(obs["image"], expected)


def test_observation_visibility_through_door():
    """An in-place door toggle must immediately reveal or hide the goal."""
    with gym.make("MiniGrid-DoorKey-8x8-v0", agent_view_size=5) as env:
        env.reset(seed=0)
        base = env.unwrapped
        base.agent_pos = (4, 5)
        base.agent_dir = 3
        base.carrying = Key("yellow")
        base.grid = Grid(8, 8)
        base.grid.horz_wall(0, 4)
        door = Door("yellow", is_locked=True)
        goal = Goal()
        base.grid.set(4, 4, door)
        base.grid.set(4, 3, goal)

        for action, visible in [
            (Actions.done, False),
            (Actions.toggle, True),
            (Actions.toggle, False),
        ]:
            obs, *_ = env.step(action)
            assert env.observation_space.contains(obs)
            np.testing.assert_array_equal(obs["image"][2, 3], door.encode())
            np.testing.assert_array_equal(
                obs["image"][2, 2], goal.encode() if visible else (0, 0, 0)
            )
            assert base.grid.get(4, 3) is goal


@pytest.mark.parametrize("env_id", ["MiniGrid-DoorKey-6x6-v0"])
def test_agent_sees_method(env_id):
    env = gym.make(env_id)
    goal_pos = (env.unwrapped.grid.width - 2, env.unwrapped.grid.height - 2)

    # Test the env.agent_sees() function
    env.reset()
    # Test the "in" operator on grid objects
    assert ("green", "goal") in env.unwrapped.grid
    assert ("blue", "key") not in env.unwrapped.grid
    for i in range(0, 500):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)

        grid, _ = Grid.decode(obs["image"])
        goal_visible = ("green", "goal") in grid

        agent_sees_goal = env.unwrapped.agent_sees(*goal_pos)
        assert agent_sees_goal == goal_visible
        if terminated or truncated:
            env.reset()

    env.close()


@pytest.mark.parametrize(
    "env_spec", all_testing_env_specs, ids=[spec.id for spec in all_testing_env_specs]
)
def test_max_steps_argument(env_spec):
    """
    Test that when initializing an environment with a fixed number of steps per episode (`max_steps` argument),
    the episode will be truncated after taking that number of steps.
    """
    max_steps = 50
    env = env_spec.make(max_steps=max_steps)
    env.reset()
    step_count = 0
    while True:
        _, _, terminated, truncated, _ = env.step(4)
        step_count += 1
        if truncated:
            assert step_count == max_steps
            step_count = 0
            break

    env.close()


@pytest.mark.parametrize(
    "env_spec",
    all_testing_env_specs,
    ids=[spec.id for spec in all_testing_env_specs],
)
def test_pickle_env(env_spec):
    """Test that all environments are picklable."""
    env: gym.Env = env_spec.make()
    pickled_env: gym.Env = pickle.loads(pickle.dumps(env))

    data_equivalence(env.reset(), pickled_env.reset())

    action = env.action_space.sample()
    data_equivalence(env.step(action), pickled_env.step(action))
    env.close()
    pickled_env.close()


@pytest.mark.parametrize(
    "env_spec",
    all_testing_env_specs,
    ids=[spec.id for spec in all_testing_env_specs],
)
def old_run_test(env_spec):
    # Load the gym environment
    env = env_spec.make()
    env.max_steps = min(env.max_steps, 200)
    env.reset()
    env.render()

    # Verify that the same seed always produces the same environment
    for i in range(0, 5):
        seed = 1337 + i
        _ = env.reset(seed=seed)
        grid1 = env.grid
        _ = env.reset(seed=seed)
        grid2 = env.grid
        assert grid1 == grid2

    env.reset()

    # Run for a few episodes
    num_episodes = 0
    while num_episodes < 5:
        # Pick a random action
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)

        # Validate the agent position
        assert env.agent_pos[0] < env.width
        assert env.agent_pos[1] < env.height

        # Test observation encode/decode roundtrip
        img = obs["image"]
        grid, vis_mask = Grid.decode(img)
        img2 = grid.encode(vis_mask=vis_mask)
        assert np.array_equal(img, img2)

        # Test the env to string function
        str(env)

        # Check that the reward is within the specified range
        assert reward >= env.reward_range[0], reward
        assert reward <= env.reward_range[1], reward

        if terminated or truncated:
            num_episodes += 1
            env.reset()

        env.render()

    # Test the close method
    env.close()


@pytest.mark.parametrize("env_id", ["MiniGrid-Empty-8x8-v0"])
def test_interactive_mode(env_id):
    env = gym.make(env_id)
    env.reset()

    for i in range(0, 100):
        print(f"step {i}")

        # Pick a random action
        action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)

    # Test the close method
    env.close()


@pytest.mark.parametrize("color", ["green", "darkgreen", "verydarkgreen"])
def test_mission_space_nested_placeholders(color):
    mission_space = MissionSpace(
        mission_func=lambda color: f"Get the {color} ball.",
        ordered_placeholders=[["green", "darkgreen", "verydarkgreen"]],
    )

    assert mission_space.contains(f"Get the {color} ball.")
    assert not mission_space.contains(f"Get the {color} key.")


def test_mission_space_multiple_overlapping_placeholders():
    mission_space = MissionSpace(
        mission_func=lambda color, obj_type: f"Get the {color} {obj_type}.",
        ordered_placeholders=[["green", "darkgreen"], ["ball", "football"]],
    )

    assert mission_space.contains("Get the darkgreen football.")
    assert not mission_space.contains("Get the darkgreen football football.")


@pytest.mark.parametrize("with_placeholders", [False, True])
@pytest.mark.parametrize(
    "value",
    [
        None,
        1,
        0.5,
        b"Get the red ball.",
        ["red"],
        {"red": 1},
        np.array(["red", "blue"]),
    ],
)
def test_mission_space_non_string_membership(with_placeholders, value):
    mission_space = (
        MissionSpace(lambda color: f"Get the {color} ball.", [["red", "blue"]])
        if with_placeholders
        else MissionSpace(lambda: "Get the red ball.")
    )
    assert not mission_space.contains(value)
    assert value not in mission_space
    assert mission_space.contains(mission_space.sample())
    assert mission_space.contains(np.str_("Get the red ball."))


@pytest.mark.parametrize(
    "env_id", ["MiniGrid-Empty-5x5-v0", "MiniGrid-Fetch-5x5-N2-v0"]
)
def test_mission_membership_in_environment_observations(env_id):
    with gym.make(env_id) as env:
        observation, _ = env.reset(seed=0)
        for _ in range(5):
            assert env.observation_space.contains(observation)
            for value in (None, 1, b"not a mission", np.array(["red", "blue"])):
                assert not env.observation_space.contains(
                    {**observation, "mission": value}
                )
            observation, _, terminated, truncated, _ = env.step(0)
            assert not terminated and not truncated


@pytest.mark.parametrize("n", ["1", "11"])
def test_mission_space_placeholders_overlapping_by_one_character(n):
    # Placeholder end ids are inclusive, so "1" at the last character of "11" overlaps it
    # by exactly one character and must still be dropped in favour of the longer match.
    mission_space = MissionSpace(
        mission_func=lambda n: f"go {n} steps",
        ordered_placeholders=[["1", "11"]],
    )

    assert mission_space.contains(f"go {n} steps")
    assert not mission_space.contains("go 111 steps")


def test_mission_space_placeholder_sharing_last_character():
    # "d" shares only the final character of "red" and has to be discarded as nested in it.
    mission_space = MissionSpace(
        mission_func=lambda color, obj_type: f"Get the {color} {obj_type}.",
        ordered_placeholders=[["d", "red"], ["ball", "key"]],
    )

    assert mission_space.contains("Get the red ball.")
    assert mission_space.contains("Get the d key.")


def test_mission_space():
    # Test placeholders
    mission_space = MissionSpace(
        mission_func=lambda color, obj_type: f"Get the {color} {obj_type}.",
        ordered_placeholders=[["green", "red"], ["ball", "key"]],
    )

    assert mission_space.contains("Get the green ball.")
    assert mission_space.contains("Get the red key.")
    assert not mission_space.contains("Get the purple box.")

    # Test passing inverted placeholders
    assert not mission_space.contains("Get the key red.")

    # Test passing extra repeated placeholders
    assert not mission_space.contains("Get the key red key.")

    # Test contained placeholders like "get the" and "go get the". "get the" string is contained in both placeholders.
    mission_space = MissionSpace(
        mission_func=lambda get_syntax, obj_type: f"{get_syntax} {obj_type}.",
        ordered_placeholders=[
            ["go get the", "get the", "go fetch the", "fetch the"],
            ["ball", "key"],
        ],
    )

    assert mission_space.contains("get the ball.")
    assert mission_space.contains("go get the key.")
    assert mission_space.contains("go fetch the ball.")

    # Test repeated placeholders
    mission_space = MissionSpace(
        mission_func=lambda get_syntax, color_1, obj_type_1, color_2, obj_type_2: f"{get_syntax} {color_1} {obj_type_1} and the {color_2} {obj_type_2}.",
        ordered_placeholders=[
            ["go get the", "get the", "go fetch the", "fetch the"],
            ["green", "red"],
            ["ball", "key"],
            ["green", "red"],
            ["ball", "key"],
        ],
    )

    assert mission_space.contains("get the green key and the green key.")
    assert mission_space.contains("go fetch the red ball and the green key.")


@pytest.mark.parametrize("container", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_mission_space_different_placeholder_modes_compare_unequal(container, reverse):
    left = MissionSpace(lambda color: f"get {color}", [["red", "green"]])
    right = MissionSpace(lambda: "get red")
    if container:
        left = gym.spaces.Dict({"mission": left})
        right = gym.spaces.Dict({"mission": right})
    if reverse:
        left, right = right, left
    assert (left == right) is False
    assert (left != right) is True


@pytest.mark.parametrize("placeholders", [None, [["red", "green"]]])
def test_equivalent_mission_spaces_compare_equal(placeholders):
    mission = (
        (lambda: "get red") if placeholders is None else (lambda color: f"get {color}")
    )
    left = MissionSpace(mission, placeholders)
    right = MissionSpace(mission, placeholders)
    assert left == right
    assert left != object()


# not reasonable to test for all environments, test for a few of them.
@pytest.mark.parametrize(
    "env_id",
    [
        "MiniGrid-Empty-8x8-v0",
        "MiniGrid-DoorKey-16x16-v0",
        "MiniGrid-ObstructedMaze-1Dl-v0",
    ],
)
def test_env_sync_vectorization(env_id):
    def env_maker(env_id, **kwargs):
        def env_func():
            env = gym.make(env_id, **kwargs)
            return env

        return env_func

    num_envs = 4
    env = gym.vector.SyncVectorEnv([env_maker(env_id) for _ in range(num_envs)])
    env.reset()
    env.step(env.action_space.sample())
    env.close()


def test_pprint_grid(env_id="MiniGrid-Empty-8x8-v0"):
    env = gym.make(env_id)

    env_repr = str(env)
    assert (
        env_repr
        == "<OrderEnforcing<PassiveEnvChecker<EmptyEnv<MiniGrid-Empty-8x8-v0>>>>"
    )

    with pytest.raises(
        ValueError,
        match=re.escape(
            "The environment hasn't been `reset` therefore the `agent_pos`, `agent_dir` or `grid` are unknown."
        ),
    ):
        env.unwrapped.pprint_grid()

    env.reset()
    assert isinstance(env.unwrapped.pprint_grid(), str)


@pytest.mark.parametrize("highlight", [True, False])
@pytest.mark.parametrize("agent_dir", range(4))
def test_full_render_tiles(agent_dir, highlight):
    tile_size = 8
    # The grid is not square and has doors that block the view.
    with gym.make("MiniGrid-RedBlueDoors-6x6-v0") as env:
        env = env.unwrapped
        env.reset(seed=0)
        env.agent_dir = agent_dir
        _, vis_mask = env.gen_obs_grid()
        img = env.get_full_render(highlight, tile_size)
        assert img.shape == (env.height * tile_size, env.width * tile_size, 3)

        for x in range(env.width):
            for y in range(env.height):
                view_pos = env.relative_coords(x, y)
                expected = Grid.render_tile(
                    env.grid.get(x, y),
                    agent_dir=agent_dir if (x, y) == tuple(env.agent_pos) else None,
                    highlight=bool(
                        highlight and view_pos is not None and vis_mask[view_pos]
                    ),
                    tile_size=tile_size,
                )
                tile = img[
                    y * tile_size : (y + 1) * tile_size,
                    x * tile_size : (x + 1) * tile_size,
                ]
                np.testing.assert_array_equal(tile, expected.astype(np.uint8))


def test_render_tile_subdivisions(monkeypatch):
    monkeypatch.setattr(Grid, "tile_cache", {})
    aliased = Grid.render_tile(None, agent_dir=0, tile_size=8, subdivs=1)
    antialiased = Grid.render_tile(None, agent_dir=0, tile_size=8, subdivs=3)
    assert not np.array_equal(aliased, antialiased)
    np.testing.assert_array_equal(
        Grid.render_tile(None, agent_dir=0, tile_size=8, subdivs=1), aliased
    )


@pytest.mark.parametrize(
    "env_id",
    [
        # The agent starts at a tuple of Python ints
        "MiniGrid-Empty-5x5-v0",
        # The agent starts at a numpy array
        "MiniGrid-LavaGapS5-v0",
        # The agent starts at a tuple of numpy ints
        "MiniGrid-Empty-Random-6x6-v0",
    ],
)
def test_hash_same_state_after_moving_back(env_id):
    env = gym.make(env_id).unwrapped
    env.reset(seed=0)

    # Face a free cell, so the agent can step into it and back
    for _ in range(4):
        if env.grid.get(*env.front_pos) is None:
            break
        env.step(env.actions.left)
    else:
        pytest.fail("the agent has no free cell next to it")
    start_pos, start_dir = tuple(int(x) for x in env.agent_pos), env.agent_dir
    start_hash = env.hash()

    for action in ["forward", "left", "left", "forward", "left", "left"]:
        env.step(env.actions[action])

    # Same position, direction and grid as before, so the same hash
    assert tuple(int(x) for x in env.agent_pos) == start_pos
    assert env.agent_dir == start_dir
    assert env.hash() == start_hash


def test_hash_unchanged_when_nothing_is_carried():
    env = gym.make("MiniGrid-Empty-5x5-v0").unwrapped
    env.reset(seed=0)

    assert env.carrying is None
    # An empty-handed state hashes the grid, agent position and direction only
    expected = hashlib.sha256()
    agent_pos = tuple(int(x) for x in env.agent_pos)
    for item in [env.grid.encode().tolist(), agent_pos, env.agent_dir]:
        expected.update(str(item).encode("utf8"))
    assert env.hash() == expected.hexdigest()[:16]


@pytest.mark.parametrize("env_id", ["MiniGrid-Empty-5x5-v0", "BabyAI-KeyInBox-v0"])
def test_hash_differs_for_different_carried_objects(env_id):
    env = gym.make(env_id).unwrapped
    env.reset(seed=0)

    empty_hash = env.hash()
    env.carrying = Key("red")
    key_hash = env.hash()
    env.carrying = Ball("red")
    ball_hash = env.hash()
    env.carrying = Key("blue")
    blue_key_hash = env.hash()

    # Same grid, position and direction: only what the agent carries differs
    assert len({empty_hash, key_hash, ball_hash, blue_key_hash}) == 4


@pytest.mark.parametrize("goal_pos", [None, (3, 5)], ids=["random-goal", "fixed-goal"])
def test_fourrooms_goal_position(goal_pos):
    """The goal should know where it is, also when its position is passed in"""
    env = gym.make("MiniGrid-FourRooms-v0", goal_pos=goal_pos).unwrapped
    env.reset(seed=0)

    goals = [
        (i, j)
        for i in range(env.grid.width)
        for j in range(env.grid.height)
        if env.grid.get(i, j) is not None and env.grid.get(i, j).type == "goal"
    ]
    assert len(goals) == 1
    goal = env.grid.get(*goals[0])

    if goal_pos is not None:
        assert goals[0] == goal_pos
    assert tuple(goal.init_pos) == goals[0]
    assert tuple(goal.cur_pos) == goals[0]


def test_go_to_object_reward_follows_the_moved_target():
    # The agent can pick the target up and drop it elsewhere: "done" must be
    # rewarded next to where the target is now, not where it was placed.
    env = gym.make("MiniGrid-GoToObject-8x8-N2-v1").unwrapped
    env.reset(seed=1)
    old = tuple(env.target_pos)
    target = env.grid.get(*old)

    def empty_neighbours(x, y):
        cells = [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
        return [c for c in cells if env.grid.get(*c) is None]

    # an empty cell at least 3 steps from the old position, as if dropped there
    new = next(
        (x, y)
        for x in range(1, env.width - 1)
        for y in range(1, env.height - 1)
        if env.grid.get(x, y) is None
        and abs(x - old[0]) + abs(y - old[1]) >= 3
        and empty_neighbours(x, y)
    )
    env.grid.set(*old, None)
    env.grid.set(*new, target)
    target.cur_pos = np.array(new)

    def done_reward(agent_pos):
        env.agent_pos = np.array(agent_pos)
        return env.step(env.actions.done)[1]

    assert done_reward(empty_neighbours(*new)[0]) > 0
    assert done_reward(empty_neighbours(*old)[0]) == 0


@pytest.mark.parametrize(
    "base_id", ["MiniGrid-GoToObject-6x6-N2", "MiniGrid-GoToObject-8x8-N2"]
)
def test_go_to_object_version_registration(base_id):
    with pytest.warns(UserWarning, match=re.escape(f"{base_id}-v1")):
        env = gym.make(base_id)
    assert env.spec.id == f"{base_id}-v1"
    env.close()

    with (
        pytest.warns(DeprecationWarning, match=re.escape(f"{base_id}-v0")),
        pytest.raises(gym.error.DeprecatedEnv),
    ):
        gym.make(f"{base_id}-v0")


def test_memory_env_default_size():
    """MemoryEnv() should reset, with the layout of MiniGrid-MemoryS7-v0"""
    env = MemoryEnv()
    obs, _ = env.reset(seed=0)

    registered = gym.make("MiniGrid-MemoryS7-v0").unwrapped
    registered_obs, _ = registered.reset(seed=0)

    assert env.grid == registered.grid
    assert_equals(obs, registered_obs)
    env.close()
    registered.close()


@pytest.mark.parametrize("size", [4, 8, 10])
def test_memory_env_even_size(size):
    """An even size should be rejected when the environment is created"""
    with pytest.raises(ValueError, match="odd size"):
        MemoryEnv(size=size)


def test_putnear_toggled_target_box_gives_no_reward():
    env = gym.make("MiniGrid-PutNear-6x6-N2-v1")
    env.reset(seed=0)

    # Pick up the blue key, toggle away the purple target box, and drop the key
    # on the vacated target cell.
    actions = [
        Actions.left,
        Actions.forward,
        Actions.forward,
        Actions.left,
        Actions.pickup,
        Actions.left,
        Actions.forward,
        Actions.forward,
        Actions.left,
        Actions.forward,
        Actions.toggle,
        Actions.drop,
    ]
    for action in actions:
        _, reward, terminated, truncated, _ = env.step(action)

    assert reward == 0
    assert terminated is True
    assert truncated is False
    assert env.unwrapped.carrying is None
    dropped = env.unwrapped.grid.get(*env.unwrapped.target_pos)
    assert dropped is not None and dropped.type == env.unwrapped.move_type
    env.close()


def test_putnear_toggled_target_box_adjacent_drop_gives_no_reward():
    env = gym.make("MiniGrid-PutNear-6x6-N2-v1")
    env.reset(seed=0)

    # Pick up the blue key, toggle away the purple target box, then turn and
    # drop the key on a cell adjacent to the vacated target position.
    actions = [
        Actions.left,
        Actions.forward,
        Actions.forward,
        Actions.left,
        Actions.pickup,
        Actions.left,
        Actions.forward,
        Actions.forward,
        Actions.left,
        Actions.forward,
        Actions.toggle,
        Actions.left,
        Actions.drop,
    ]
    for action in actions:
        _, reward, terminated, truncated, _ = env.step(action)

    assert reward == 0
    assert terminated is True
    assert truncated is False
    assert env.unwrapped.carrying is None
    assert env.unwrapped.grid.get(*env.unwrapped.target_pos) is None
    env.close()


def test_putnear_intact_target_box_adjacent_drop_gives_reward():
    env = gym.make("MiniGrid-PutNear-6x6-N2-v1")
    env.reset(seed=0)

    # Pick up the blue key and drop it adjacent to the intact purple target box.
    actions = [
        Actions.left,
        Actions.forward,
        Actions.forward,
        Actions.left,
        Actions.pickup,
        Actions.left,
        Actions.forward,
        Actions.forward,
        Actions.left,
        Actions.forward,
        Actions.left,
        Actions.drop,
    ]
    for action in actions:
        _, reward, terminated, truncated, _ = env.step(action)

    assert reward > 0
    assert terminated is True
    assert truncated is False
    assert env.unwrapped.carrying is None
    target = env.unwrapped.grid.get(*env.unwrapped.target_pos)
    assert (
        target is not None
        and target.type == env.unwrapped.target_type
        and target.color == env.unwrapped.target_color
    )
    env.close()


@pytest.mark.parametrize(
    ("base_id", "expected_id"),
    [
        ("MiniGrid-PutNear-6x6-N2", "MiniGrid-PutNear-6x6-N2-v1"),
        ("MiniGrid-PutNear-8x8-N3", "MiniGrid-PutNear-8x8-N3-v1"),
    ],
)
def test_putnear_version_registration(base_id, expected_id):
    with pytest.warns(UserWarning, match=re.escape(expected_id)):
        env = gym.make(base_id)
    assert env.spec.id == expected_id
    env.close()

    with (
        pytest.warns(DeprecationWarning, match=re.escape(f"{base_id}-v0")),
        pytest.raises(gym.error.DeprecatedEnv),
    ):
        gym.make(f"{base_id}-v0")
