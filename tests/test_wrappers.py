from __future__ import annotations

import math
import warnings

import gymnasium as gym
import numpy as np
import pytest

from minigrid.core.actions import Actions
from minigrid.core.constants import OBJECT_TO_IDX
from minigrid.core.grid import Grid
from minigrid.core.world_object import Goal, WorldObj
from minigrid.envs import EmptyEnv
from minigrid.minigrid_env import MiniGridEnv
from minigrid.wrappers import (
    ActionBonus,
    DictObservationSpaceWrapper,
    DirectionObsWrapper,
    FlatObsWrapper,
    FullyObsWrapper,
    ImgObsWrapper,
    MoveActionWrapper,
    NoDeath,
    OneHotPartialObsWrapper,
    PositionBonus,
    ReseedWrapper,
    RGBImgObsWrapper,
    RGBImgPartialObsWrapper,
    StochasticActionWrapper,
    SymbolicObsWrapper,
    ViewSizeWrapper,
)
from tests.utils import all_testing_env_specs, assert_equals, minigrid_testing_env_specs

SEEDS = [100, 243, 500]
NUM_STEPS = 100


@pytest.mark.parametrize(
    "env_spec", all_testing_env_specs, ids=[spec.id for spec in all_testing_env_specs]
)
def test_reseed_wrapper(env_spec):
    """
    Test the ReseedWrapper with a list of SEEDS.
    """
    unwrapped_env = env_spec.make()
    env = ReseedWrapper(env_spec.make(), seeds=SEEDS)
    env.action_space.seed(0)

    for seed in SEEDS:
        env.reset()
        unwrapped_env.reset(seed=seed)
        for time_step in range(NUM_STEPS):
            action = env.action_space.sample()

            obs, rew, terminated, truncated, info = env.step(action)
            (
                unwrapped_obs,
                unwrapped_rew,
                unwrapped_terminated,
                unwrapped_truncated,
                unwrapped_info,
            ) = unwrapped_env.step(action)

            assert_equals(obs, unwrapped_obs, f"[{time_step}] ")
            assert unwrapped_env.observation_space.contains(obs)

            assert (
                rew == unwrapped_rew
            ), f"[{time_step}] reward={rew}, unwrapped reward={unwrapped_rew}"
            assert (
                terminated == unwrapped_terminated
            ), f"[{time_step}] terminated={terminated}, unwrapped terminated={unwrapped_terminated}"
            assert (
                truncated == unwrapped_truncated
            ), f"[{time_step}] truncated={truncated}, unwrapped truncated={unwrapped_truncated}"
            assert_equals(info, unwrapped_info, f"[{time_step}] ")

            # Start the next seed
            if terminated or truncated:
                break

    env.close()
    unwrapped_env.close()


@pytest.mark.parametrize("env_id", ["MiniGrid-Empty-16x16-v0"])
def test_position_bonus_wrapper(env_id):
    env = gym.make(env_id)
    wrapped_env = PositionBonus(gym.make(env_id))

    action_forward = Actions.forward
    action_left = Actions.left
    action_right = Actions.right

    for _ in range(10):
        wrapped_env.reset()
        for _ in range(5):
            wrapped_env.step(action_forward)

    # Turn lef 3 times (check that actions don't influence bonus)
    for _ in range(3):
        _, wrapped_rew, _, _, _ = wrapped_env.step(action_left)

    env.reset()
    for _ in range(5):
        env.step(action_forward)
    # Turn right 3 times
    for _ in range(3):
        _, rew, _, _, _ = env.step(action_right)

    expected_bonus_reward = rew + 1 / math.sqrt(13)

    assert expected_bonus_reward == wrapped_rew


@pytest.mark.parametrize("env_id", ["MiniGrid-Empty-16x16-v0"])
@pytest.mark.parametrize("scale", [0.5, 2, 3.0])
def test_position_bonus_wrapper_scale(env_id, scale):
    env = gym.make(env_id)
    wrapped_env = PositionBonus(gym.make(env_id), scale=scale)

    action_forward = Actions.forward
    action_left = Actions.left
    action_right = Actions.right

    for _ in range(10):
        wrapped_env.reset()
        for _ in range(5):
            wrapped_env.step(action_forward)

    # Turn left 3 times (check that actions don't influence bonus)
    for _ in range(3):
        _, wrapped_rew, _, _, _ = wrapped_env.step(action_left)

    env.reset()
    for _ in range(5):
        env.step(action_forward)
    # Turn right 3 times
    for _ in range(3):
        _, rew, _, _, _ = env.step(action_right)

    expected_bonus_reward = rew + scale * (1 / math.sqrt(13))

    assert expected_bonus_reward == wrapped_rew


@pytest.mark.parametrize("env_id", ["MiniGrid-Empty-16x16-v0"])
def test_action_bonus_wrapper(env_id):
    env = gym.make(env_id)
    wrapped_env = ActionBonus(gym.make(env_id))

    action = Actions.forward

    for _ in range(10):
        wrapped_env.reset()
        for _ in range(5):
            _, wrapped_rew, _, _, _ = wrapped_env.step(action)

    env.reset()
    for _ in range(5):
        _, rew, _, _, _ = env.step(action)

    expected_bonus_reward = rew + 1 / math.sqrt(10)

    assert expected_bonus_reward == wrapped_rew


def test_action_bonus_distinguishes_move_from_blocked_action():
    """Moving into a cell and hitting its wall are different state-action pairs."""
    env = ActionBonus(EmptyEnv(size=5))
    env.reset(seed=0)
    rewards = [env.step(Actions.forward)[1] for _ in range(4)]
    assert rewards == pytest.approx([1.0, 1.0, 1.0, 1 / math.sqrt(2)])
    assert env.counts == {
        ((1, 1), 0, Actions.forward): 1,
        ((2, 1), 0, Actions.forward): 1,
        ((3, 1), 0, Actions.forward): 2,
    }
    env.close()


@pytest.mark.parametrize("action", [Actions.left, Actions.right, Actions.forward])
def test_action_bonus_counts_source_state_across_resets(action):
    """The count belongs to the position and direction before the action."""
    env = ActionBonus(EmptyEnv(size=5))
    for count in range(1, 4):
        env.reset(seed=0)
        assert env.step(action)[1] == pytest.approx(1 / math.sqrt(count))
        assert env.counts == {((1, 1), 0, action): count}
    env.close()


def test_action_bonus_counts_array_and_integer_actions_together():
    with ActionBonus(gym.make("MiniGrid-Empty-5x5-v0")) as env:
        action = np.array(Actions.forward)
        assert env.action_space.contains(action)
        env.reset(seed=0)
        assert env.step(action)[1] == 1.0
        env.reset(seed=0)
        assert env.step(Actions.forward)[1] == pytest.approx(1 / math.sqrt(2))
        assert env.counts == {((1, 1), 0, Actions.forward): 2}


@pytest.mark.parametrize("max_steps", [1, 100])
def test_action_bonus_preserves_terminal_transition(max_steps):
    """Add the bonus without changing the underlying reward or episode flags."""
    plain = EmptyEnv(size=5, agent_start_pos=(2, 3), max_steps=max_steps)
    env = ActionBonus(EmptyEnv(size=5, agent_start_pos=(2, 3), max_steps=max_steps))
    plain.reset(seed=0)
    env.reset(seed=0)
    expected = plain.step(Actions.forward)
    actual = env.step(Actions.forward)
    assert_equals(actual[0], expected[0])
    assert actual[1] == expected[1] + 1.0
    assert actual[2:] == expected[2:]
    assert env.counts == {((2, 3), 0, Actions.forward): 1}
    plain.close()
    env.close()


@pytest.mark.parametrize(
    "env_spec",
    minigrid_testing_env_specs,
    ids=[spec.id for spec in minigrid_testing_env_specs],
)  # DictObservationSpaceWrapper is not compatible with BabyAI levels. See minigrid/wrappers.py for more details.
def test_dict_observation_space_wrapper(env_spec):
    env = env_spec.make()
    env = DictObservationSpaceWrapper(env)
    env.reset()
    mission = env.unwrapped.mission
    obs, _, _, _, _ = env.step(0)
    assert env.string_to_indices(mission) == [
        value for value in obs["mission"] if value != 0
    ]
    assert env.observation_space.contains(obs)
    env.close()


@pytest.mark.parametrize("max_words_in_mission", [6, 7])
@pytest.mark.parametrize("operation", ["reset", "step"])
def test_dict_observation_space_wrapper_mission_length(max_words_in_mission, operation):
    env = DictObservationSpaceWrapper(
        gym.make("MiniGrid-Empty-5x5-v0"),
        max_words_in_mission=max_words_in_mission,
    )
    try:
        if operation == "reset":
            obs, _ = env.reset(seed=0)
        else:
            env.env.reset(seed=0)
            obs, _, _, _, _ = env.step(Actions.left)

        # The six-word mission fits exactly or leaves one slot for padding.
        assert env.unwrapped.mission == "get to the green goal square"
        expected = env.string_to_indices(env.unwrapped.mission)
        assert obs["mission"] == expected + [0] * (max_words_in_mission - 6)
        assert env.observation_space.contains(obs)
    finally:
        env.close()


def test_dict_observation_space_wrapper_empty_mission():
    env = DictObservationSpaceWrapper(
        gym.make("MiniGrid-Playground-v0"), max_words_in_mission=1
    )
    try:
        obs, _ = env.reset(seed=0)
        assert env.unwrapped.mission == ""
        assert obs["mission"] == [0]
        assert env.observation_space.contains(obs)
        obs, _, _, _, _ = env.step(Actions.left)
        assert obs["mission"] == [0]
        assert env.observation_space.contains(obs)
    finally:
        env.close()


@pytest.mark.parametrize("operation", ["reset", "step"])
def test_dict_observation_space_wrapper_mission_too_long(operation):
    env = DictObservationSpaceWrapper(
        gym.make("MiniGrid-Empty-5x5-v0"), max_words_in_mission=5
    )
    try:
        if operation == "reset":
            with pytest.raises(AssertionError):
                env.reset(seed=0)
        else:
            env.env.reset(seed=0)
            with pytest.raises(AssertionError):
                env.step(Actions.left)
    finally:
        env.close()


def test_dict_observation_space_wrapper_mission_space_bounds():
    """
    Every word in the vocabulary must encode to a value inside the declared
    mission space (word indices are offset by 1, with 0 reserved for padding).
    """
    env = DictObservationSpaceWrapper(gym.make("MiniGrid-Empty-5x5-v0"))
    mission_space = env.observation_space["mission"]
    for word in env.word_dict:
        indices = env.string_to_indices(word)
        indices += [0] * (env.max_words_in_mission - len(indices))
        assert mission_space.contains(indices), word
    env.close()


@pytest.mark.parametrize("after_step", [False, True], ids=["reset", "step"])
@pytest.mark.parametrize(
    "word_ids",
    [(0, 1, 2, 3, 4, 5), (1, 2, 3, 4, 5, 6), (1, 3, 7, 9, 12, 15)],
    ids=["zero-based", "one-based", "sparse"],
)
def test_dict_observation_space_wrapper_custom_word_ids(word_ids, after_step):
    words = ("get", "to", "the", "green", "goal", "square")
    env = DictObservationSpaceWrapper(
        gym.make("MiniGrid-Empty-5x5-v0"),
        max_words_in_mission=16,
        word_dict=dict(zip(words, word_ids)),
    )
    try:
        obs, _ = env.reset(seed=0)
        if after_step:
            obs, _, _, _, _ = env.step(Actions.left)
        assert obs["mission"] == [idx + 1 for idx in word_ids] + [0] * 10
        assert env.observation_space.contains(obs)
    finally:
        env.close()


@pytest.mark.parametrize(
    "wrapper",
    [
        ReseedWrapper,
        ImgObsWrapper,
        FlatObsWrapper,
        ViewSizeWrapper,
        DictObservationSpaceWrapper,
        OneHotPartialObsWrapper,
        RGBImgPartialObsWrapper,
        FullyObsWrapper,
        MoveActionWrapper,
    ],
)
@pytest.mark.parametrize(
    "env_spec", all_testing_env_specs, ids=[spec.id for spec in all_testing_env_specs]
)
def test_main_wrappers(wrapper, env_spec):
    if (
        wrapper in (DictObservationSpaceWrapper, FlatObsWrapper)
        and env_spec not in minigrid_testing_env_specs
    ):
        # DictObservationSpaceWrapper and FlatObsWrapper are not compatible with BabyAI levels
        # See minigrid/wrappers.py for more details
        pytest.skip()

    env = env_spec.make()
    env = wrapper(env)

    with warnings.catch_warnings():
        env.reset(seed=123)
    env.step(0)

    env.close()


@pytest.mark.parametrize(
    "wrapper",
    [
        OneHotPartialObsWrapper,
        RGBImgPartialObsWrapper,
        FullyObsWrapper,
    ],
)
@pytest.mark.parametrize(
    "env_spec", all_testing_env_specs, ids=[spec.id for spec in all_testing_env_specs]
)
def test_observation_space_wrappers(wrapper, env_spec):
    env = wrapper(env_spec.make(disable_env_checker=True))
    obs_space, wrapper_name = env.observation_space, wrapper.__name__
    assert isinstance(
        obs_space, gym.spaces.Dict
    ), f"Observation space for {wrapper_name} is not a Dict: {obs_space}."
    # This should not fail either
    ImgObsWrapper(env)
    env.reset()
    env.step(0)
    env.close()


class EmptyEnvWithExtraObs(EmptyEnv):
    """
    Custom environment with an extra observation
    """

    def __init__(self) -> None:
        super().__init__(size=5)
        self.observation_space["size"] = gym.spaces.Box(
            low=0, high=np.iinfo(np.uint).max, shape=(2,), dtype=np.uint
        )

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        obs["size"] = np.array([self.width, self.height])
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        obs["size"] = np.array([self.width, self.height])
        return obs, reward, terminated, truncated, info


@pytest.mark.parametrize(
    "wrapper",
    [
        OneHotPartialObsWrapper,
        RGBImgObsWrapper,
        RGBImgPartialObsWrapper,
        FullyObsWrapper,
    ],
)
def test_agent_sees_method(wrapper):
    env1 = wrapper(EmptyEnvWithExtraObs())
    env2 = wrapper(gym.make("MiniGrid-Empty-5x5-v0"))

    obs1, _ = env1.reset(seed=0)
    obs2, _ = env2.reset(seed=0)
    assert "size" in obs1
    assert obs1["size"].shape == (2,)
    assert (obs1["size"] == [5, 5]).all()
    for key in obs2:
        assert np.array_equal(obs1[key], obs2[key])

    obs1, reward1, terminated1, truncated1, _ = env1.step(0)
    obs2, reward2, terminated2, truncated2, _ = env2.step(0)
    assert "size" in obs1
    assert obs1["size"].shape == (2,)
    assert (obs1["size"] == [5, 5]).all()
    for key in obs2:
        assert np.array_equal(obs1[key], obs2[key])


def test_fully_obs_decode_and_render():
    """The original #422 call must draw the agent at its encoded position."""
    with FullyObsWrapper(gym.make("MiniGrid-Empty-5x5-v0", tile_size=16)) as env:
        obs, _ = env.reset(seed=0)
        actual = env.grid.decode(obs["image"])[0].render(env.tile_size, [0, 0])
        expected = env.unwrapped.get_frame(highlight=False, tile_size=16)
        np.testing.assert_array_equal(actual, expected)


def test_fully_obs_forwards_grid_and_tile_size():
    with FullyObsWrapper(gym.make("MiniGrid-Empty-5x5-v0")) as env:
        env.reset(seed=0)
        replacement = env.grid.copy()
        env.set_wrapper_attr("grid", replacement)
        env.set_wrapper_attr("tile_size", 12)
        assert env.grid is env.unwrapped.grid is replacement
        assert env.tile_size == env.unwrapped.tile_size == 12


@pytest.mark.parametrize("turns", range(4))
def test_fully_obs_saved_agent(turns):
    with FullyObsWrapper(gym.make("MiniGrid-Empty-5x5-v0")) as env:
        env.reset(seed=0)
        obs, *_ = env.step(Actions.forward)
        for _ in range(turns):
            obs, *_ = env.step(Actions.right)
        expected = env.unwrapped.get_frame(highlight=False, tile_size=16)

    image = obs["image"]
    image.setflags(write=False)
    grid, visible = Grid.decode(image)
    np.testing.assert_array_equal(grid.encode(visible), image)
    np.testing.assert_array_equal(grid.render(16), expected)


def test_fully_obs_saved_goal():
    with FullyObsWrapper(gym.make("MiniGrid-Empty-5x5-v0")) as env:
        env.reset(seed=0)
        forward = Actions.forward
        for action in (forward, forward, Actions.right, forward, forward):
            obs, *_ = env.step(action)
        pos = tuple(env.unwrapped.agent_pos)
        tile = env.unwrapped.grid.get(*pos)
        assert isinstance(tile, Goal)
        encoded = tile.encode()
        expected = env.unwrapped.get_frame(highlight=False, tile_size=16)

    # The marker replaced the goal. Restore the separately recorded tile.
    image = obs["image"]
    grid, _ = Grid.decode(image)
    assert not np.array_equal(grid.render(16), expected)
    grid.set(*pos, WorldObj.decode(*encoded))
    np.testing.assert_array_equal(grid.render(16, pos, int(image[pos][2])), expected)


@pytest.mark.parametrize("wrapper", [None, FullyObsWrapper, ViewSizeWrapper])
@pytest.mark.parametrize("override", ["subclass", "instance"])
def test_observations_respect_custom_grid_get(wrapper, override):
    """A wrapper can hide the goal without changing the stored grid cells."""

    class HiddenGoalGrid(Grid):
        def get(self, i, j):
            cell = super().get(i, j)
            return None if isinstance(cell, Goal) else cell

    class HideGoalWrapper(gym.Wrapper):
        def reset(self, **kwargs):
            _, info = self.env.reset(**kwargs)
            base = self.unwrapped
            grid = HiddenGoalGrid(base.width, base.height)
            grid.grid = base.grid.grid
            if override == "subclass":
                base.grid = grid
            else:
                base.grid.get = grid.get
            return base.gen_obs(), info

    env = HideGoalWrapper(gym.make("MiniGrid-Empty-5x5-v0"))
    if wrapper is ViewSizeWrapper:
        env = wrapper(env, agent_view_size=5)
    elif wrapper is not None:
        env = wrapper(env)
    with env:
        obs, _ = env.reset(seed=0)
        assert isinstance(Grid.get(env.unwrapped.grid, 3, 3), Goal)
        assert env.observation_space.contains(obs)
        assert OBJECT_TO_IDX["goal"] not in obs["image"][:, :, 0]
        obs, *_ = env.step(Actions.right)
        assert OBJECT_TO_IDX["goal"] not in obs["image"][:, :, 0]


def test_half_turn_respects_custom_view_get(monkeypatch):
    """A slice can supply its own accessor even when the world grid is standard."""
    with gym.make("MiniGrid-Empty-5x5-v0") as env:
        env.reset(seed=0)
        grid = env.unwrapped.grid
        original_slice = grid.slice

        def slice_without_goals(*args):
            view = original_slice(*args)
            get = view.get

            def hide_goal(x, y):
                cell = get(x, y)
                return None if isinstance(cell, Goal) else cell

            view.get = hide_goal
            return view

        monkeypatch.setattr(grid, "slice", slice_without_goals)
        obs, *_ = env.step(Actions.right)
        assert OBJECT_TO_IDX["goal"] not in obs["image"][:, :, 0]


@pytest.mark.parametrize("view_size", [5, 7, 9])
def test_viewsize_wrapper(view_size):
    env = gym.make("MiniGrid-Empty-5x5-v0")
    env = ViewSizeWrapper(env, agent_view_size=view_size)
    env.reset()
    obs, _, _, _, _ = env.step(0)
    assert obs["image"].shape == (view_size, view_size, 3)
    env.close()


@pytest.mark.parametrize("env_id", ["MiniGrid-LavaCrossingS11N5-v0"])
@pytest.mark.parametrize("type", ["slope", "angle", "angle_atan2"])
def test_direction_obs_wrapper(env_id, type):
    env = gym.make(env_id)
    env = DirectionObsWrapper(env, type=type)
    obs, _ = env.reset()
    slope = np.divide(
        env.unwrapped.goal_position[1] - env.unwrapped.agent_pos[1],
        env.unwrapped.goal_position[0] - env.unwrapped.agent_pos[0],
    )
    if type == "slope":
        assert obs["goal_direction"] == slope
    elif type == "angle":
        assert obs["goal_direction"] == np.arctan(slope)
    elif type == "angle_atan2":
        assert obs["goal_direction"] == np.arctan2(
            env.goal_position[1] - env.unwrapped.agent_pos[1],
            env.goal_position[0] - env.unwrapped.agent_pos[0],
        )
    assert env.observation_space.contains(obs)

    obs, _, _, _, _ = env.step(0)
    slope = np.divide(
        env.unwrapped.goal_position[1] - env.unwrapped.agent_pos[1],
        env.unwrapped.goal_position[0] - env.unwrapped.agent_pos[0],
    )
    if type == "slope":
        assert obs["goal_direction"] == slope
    elif type == "angle":
        assert obs["goal_direction"] == np.arctan(slope)
    elif type == "angle_atan2":
        assert obs["goal_direction"] == np.arctan2(
            env.goal_position[1] - env.unwrapped.agent_pos[1],
            env.goal_position[0] - env.unwrapped.agent_pos[0],
        )
    assert env.observation_space.contains(obs)

    env.close()


@pytest.mark.parametrize("type", ["slope", "angle", "angle_atan2"])
@pytest.mark.parametrize(
    "agent_pos, expected_angle, expected_angle_atan2, expected_slope",
    [
        ((2, 2), np.pi / 4, np.pi / 4, 1.0),
        ((4, 2), -np.pi / 4, 3 * np.pi / 4, -1.0),
        ((4, 4), np.pi / 4, -3 * np.pi / 4, 1.0),
        ((2, 4), -np.pi / 4, -np.pi / 4, -1.0),
        ((2, 3), 0.0, 0.0, 0.0),
        ((3, 2), np.pi / 2, np.pi / 2, np.inf),
        ((4, 3), 0.0, np.pi, 0.0),
        ((3, 4), -np.pi / 2, -np.pi / 2, -np.inf),
        ((3, 3), 0.0, 0.0, 0.0),
    ],
)
def test_direction_obs_wrapper_directions(
    type, agent_pos, expected_angle, expected_angle_atan2, expected_slope
):
    """Cover all quadrants, axis-aligned directions, and the goal itself."""
    env = DirectionObsWrapper(
        gym.make("MiniGrid-FourRooms-v0", agent_pos=agent_pos, goal_pos=(3, 3)),
        type=type,
    )
    try:
        with np.errstate(divide="raise", invalid="raise"):
            obs, _ = env.reset(seed=0)
        expected = {
            "slope": expected_slope,
            "angle": expected_angle,
            "angle_atan2": expected_angle_atan2,
        }[type]
        assert obs["goal_direction"].item() == pytest.approx(expected)
        assert obs["goal_direction"].shape == ()
        assert obs["goal_direction"].dtype == np.float64
        assert env.observation_space.contains(obs)
    finally:
        env.close()


@pytest.mark.parametrize("type", ["slope", "angle", "angle_atan2"])
def test_direction_obs_wrapper_reaches_goal(type):
    env = DirectionObsWrapper(EmptyEnv(size=5, agent_start_pos=(2, 3)), type=type)
    try:
        env.reset(seed=0)
        with np.errstate(divide="raise", invalid="raise"):
            obs, reward, terminated, truncated, _ = env.step(Actions.forward)
        assert terminated and not truncated and reward > 0
        assert obs["goal_direction"].item() == 0.0
        assert env.observation_space.contains(obs)
    finally:
        env.close()


@pytest.mark.parametrize("type", ["slope", "angle", "angle_atan2"])
def test_direction_obs_wrapper_preserves_extra_observations(type):
    base = EmptyEnvWithExtraObs()
    env = DirectionObsWrapper(base, type=type)
    try:
        assert "goal_direction" not in base.observation_space.spaces
        assert env.observation_space["size"] is base.observation_space["size"]
        obs, _ = env.reset(seed=0)
        np.testing.assert_array_equal(obs["size"], [5, 5])
        obs, *_ = env.step(Actions.left)
        np.testing.assert_array_equal(obs["size"], [5, 5])
    finally:
        env.close()


def test_direction_obs_wrapper_tracks_goal_across_resets():
    """The goal is stored as (x, y) and looked up again on every reset.

    FourRooms puts the goal somewhere else in each episode. The wrapper used to
    keep the first goal it found, with x and y swapped.
    """
    env = DirectionObsWrapper(gym.make("MiniGrid-FourRooms-v0"), type="slope")
    for seed in range(5):
        obs, _ = env.reset(seed=seed)
        grid = env.unwrapped.grid
        goal = next(
            (i, j)
            for i in range(grid.width)
            for j in range(grid.height)
            if isinstance(grid.get(i, j), Goal)
        )
        assert env.goal_position == goal

        agent_x, agent_y = env.unwrapped.agent_pos
        expected = np.divide(goal[1] - agent_y, goal[0] - agent_x)
        assert obs["goal_direction"] == expected
    env.close()


def test_direction_obs_wrapper_without_goal():
    env = DirectionObsWrapper(gym.make("MiniGrid-GoToDoor-5x5-v0"))
    with pytest.raises(ValueError, match="Goal"):
        env.reset(seed=0)
    env.close()


@pytest.mark.parametrize("env_id", ["MiniGrid-MultiRoom-N2-S4-v0"])
def test_direction_obs_wrapper_seeding(env_id):
    """A seeded reset through the wrapper must reproduce the layout.

    The wrapper accepted ``seed`` and then called ``self.env.reset()`` without
    it, so the underlying environment stayed unseeded and repeated resets with
    the same seed gave different grids.
    """
    env = DirectionObsWrapper(gym.make(env_id), type="slope")

    images = []
    for _ in range(3):
        obs, _ = env.reset(seed=42)
        images.append(obs["image"].copy())
    env.close()

    for image in images[1:]:
        assert np.array_equal(images[0], image)

    # The same seed must also agree with the environment on its own.
    plain_env = gym.make(env_id)
    plain_obs, _ = plain_env.reset(seed=42)
    plain_env.close()
    assert np.array_equal(images[0], plain_obs["image"])


@pytest.mark.parametrize("env_id", ["MiniGrid-DistShift1-v0"])
def test_symbolic_obs_wrapper(env_id):
    env = gym.make(env_id)

    env = SymbolicObsWrapper(env)
    obs, _ = env.reset(seed=123)
    agent_pos = env.unwrapped.agent_pos
    goal_pos = env.unwrapped.goal_pos

    assert obs["image"].shape == (env.unwrapped.width, env.unwrapped.height, 3)
    assert np.all(
        obs["image"][agent_pos[0], agent_pos[1], :]
        == np.array([agent_pos[0], agent_pos[1], OBJECT_TO_IDX["agent"]])
    )
    assert np.all(
        obs["image"][goal_pos[0], goal_pos[1], :]
        == np.array([goal_pos[0], goal_pos[1], OBJECT_TO_IDX["goal"]])
    )

    previous_image = obs["image"]
    previous_image.fill(-1)
    obs, _, _, _, _ = env.step(2)
    assert np.all(previous_image == -1)
    x, y = np.indices((env.unwrapped.width, env.unwrapped.height))
    assert np.array_equal(obs["image"][:, :, 0], x)
    assert np.array_equal(obs["image"][:, :, 1], y)

    agent_pos = env.unwrapped.agent_pos
    goal_pos = env.unwrapped.goal_pos

    assert obs["image"].shape == (env.unwrapped.width, env.unwrapped.height, 3)
    assert np.all(
        obs["image"][agent_pos[0], agent_pos[1], :]
        == np.array([agent_pos[0], agent_pos[1], OBJECT_TO_IDX["agent"]])
    )
    assert np.all(
        obs["image"][goal_pos[0], goal_pos[1], :]
        == np.array([goal_pos[0], goal_pos[1], OBJECT_TO_IDX["goal"]])
    )
    env.close()


@pytest.mark.parametrize(
    "env_id",
    [
        "MiniGrid-DistShift1-v0",
        "MiniGrid-LavaCrossingS11N5-v0",
        "MiniGrid-FourRooms-v0",
    ],
)
def test_symbolic_obs_wrapper_observation_space(env_id):
    """The declared image space must contain every symbolic observation."""
    env = SymbolicObsWrapper(gym.make(env_id))
    image_space = env.observation_space["image"]

    obs, _ = env.reset(seed=123)
    assert image_space.contains(obs["image"])

    for _ in range(20):
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert image_space.contains(obs["image"])
        if terminated or truncated:
            obs, _ = env.reset(seed=123)
            assert image_space.contains(obs["image"])

    env.close()


@pytest.mark.parametrize("env_id", ["MiniGrid-Empty-16x16-v0"])
def test_stochastic_action_wrapper(env_id):
    env = gym.make(env_id)
    env = StochasticActionWrapper(env, prob=0.2)
    _, _ = env.reset()
    for _ in range(20):
        _, _, _, _, _ = env.step(0)
    env.close()

    env = gym.make(env_id)
    env = StochasticActionWrapper(env, prob=0.2, random_action=1)
    _, _ = env.reset()
    for _ in range(20):
        _, _, _, _, _ = env.step(0)
    env.close()


@pytest.mark.parametrize("env_id", ["MiniGrid-Empty-16x16-v0"])
def test_stochastic_action_wrapper_follows_the_env_seed(env_id):
    def sample_actions(global_seed):
        np.random.seed(global_seed)
        env = StochasticActionWrapper(gym.make(env_id), prob=0.5)
        env.reset(seed=1)
        actions = [int(env.action(Actions.left)) for _ in range(50)]
        env.close()
        return actions

    assert sample_actions(0) == sample_actions(1)


@pytest.mark.parametrize("env_id", ["MiniGrid-Empty-16x16-v0"])
def test_stochastic_action_wrapper_can_sample_every_action(env_id):
    env = StochasticActionWrapper(gym.make(env_id), prob=0.0)
    env.reset(seed=1)
    sampled = {int(env.action(Actions.left)) for _ in range(1000)}
    env.close()

    assert sampled == set(range(env.action_space.n))


def test_stochastic_action_wrapper_respects_discrete_start():
    class ShiftAction(gym.ActionWrapper):
        def __init__(self, env):
            super().__init__(env)
            self.action_space = gym.spaces.Discrete(env.action_space.n, start=10)

        def action(self, action):
            return action - self.action_space.start

    shifted = ShiftAction(gym.make("MiniGrid-Empty-16x16-v0"))
    with StochasticActionWrapper(shifted, prob=0.0) as env:
        env.reset(seed=1)
        for _ in range(10):
            env.step(10 + Actions.left)


@pytest.mark.parametrize(
    "direction, expected_pos",
    [(0, (3, 2)), (1, (2, 3)), (2, (1, 2)), (3, (2, 1))],
    ids=["right", "down", "left", "up"],
)
def test_move_action_wrapper_takes_one_step(direction, expected_pos):
    base = EmptyEnv(size=5, agent_start_pos=(2, 2), agent_start_dir=(direction + 2) % 4)
    with MoveActionWrapper(gym.wrappers.TimeLimit(base, max_episode_steps=2)) as env:
        env.reset(seed=0)
        obs, _, terminated, truncated, _ = env.step(direction)
        assert base.agent_pos == expected_pos
        assert obs["direction"] == direction
        assert base.step_count == 1
        assert not terminated and not truncated

        # A second move in the same direction hits the wall at the time limit.
        _, _, terminated, truncated, _ = env.step(direction)
        assert base.agent_pos == expected_pos
        assert base.step_count == 2
        assert not terminated and truncated


@pytest.mark.parametrize(
    "action, expected",
    [(4, Actions.pickup), (5, Actions.drop), (6, Actions.toggle), (7, Actions.done)],
)
def test_move_action_wrapper_interactions(action, expected, mocker):
    base = EmptyEnv(size=5, agent_start_dir=2)
    with MoveActionWrapper(base) as env:
        assert env.action_space == gym.spaces.Discrete(8)
        env.reset(seed=0)
        step = mocker.spy(base, "step")
        obs, *_ = env.step(action)
        step.assert_called_once_with(expected)
        assert obs["direction"] == 2


def test_move_action_wrapper_movement_only():
    with MoveActionWrapper(gym.make("MiniGrid-Dynamic-Obstacles-5x5-v0")) as env:
        assert env.action_space == gym.spaces.Discrete(4)
        env.reset(seed=0)
        for action in (-1, 4):
            with pytest.raises(ValueError):
                env.step(action)

        # Facing left from the starting cell collides with the boundary wall.
        obs, reward, terminated, truncated, _ = env.step(2)
        assert obs["direction"] == 2
        assert reward == -1 and terminated and not truncated
        assert env.unwrapped.step_count == 1


def test_dict_observation_space_doesnt_clash_with_one_hot():
    env = gym.make("MiniGrid-Empty-5x5-v0")
    env = OneHotPartialObsWrapper(env)
    env = DictObservationSpaceWrapper(env)
    env.reset()
    obs, _, _, _, _ = env.step(0)
    assert obs["image"].shape == (7, 7, 20)
    assert env.observation_space["image"].shape == (7, 7, 20)
    env.close()


def test_dict_observation_space_wrapper_keeps_extra_keys():
    env = DictObservationSpaceWrapper(
        DirectionObsWrapper(gym.make("MiniGrid-Empty-5x5-v0"))
    )
    assert "goal_direction" in env.observation_space.spaces
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    for action in (2, 0, 1):
        obs, _, _, _, _ = env.step(action)
        assert env.observation_space.contains(obs)
    env.close()


def test_dict_observation_space_wrapper_plain_env_space():
    inner = gym.make("MiniGrid-Empty-5x5-v0")
    env = DictObservationSpaceWrapper(inner)
    expected = gym.spaces.Dict(
        {
            "image": inner.observation_space["image"],
            "direction": gym.spaces.Discrete(4),
            "mission": gym.spaces.MultiDiscrete([52] * 50),
        }
    )
    assert env.observation_space == expected
    env.close()


def test_no_death_wrapper():
    death_cost = -1

    env = gym.make("MiniGrid-LavaCrossingS9N1-v0")
    _, _ = env.reset(seed=2)
    _, _, _, _, _ = env.step(1)
    _, reward, term, *_ = env.step(2)

    env_wrap = NoDeath(env, ("lava",), death_cost)
    _, _ = env_wrap.reset(seed=2)
    _, _, _, _, _ = env_wrap.step(1)
    _, reward_wrap, term_wrap, *_ = env_wrap.step(2)

    assert term and not term_wrap
    assert reward_wrap == reward + death_cost
    env.close()
    env_wrap.close()

    env = gym.make("MiniGrid-Dynamic-Obstacles-5x5-v0")
    _, _ = env.reset(seed=2)
    _, reward, term, *_ = env.step(2)

    env = NoDeath(env, ("ball",), death_cost)
    _, _ = env.reset(seed=2)
    _, reward_wrap, term_wrap, *_ = env.step(2)

    assert term and not term_wrap
    assert reward_wrap == reward + death_cost
    env.close()
    env_wrap.close()


def test_non_square_RGBIMgObsWrapper():
    """
    Add test for non-square dimensions with RGBImgObsWrapper
    (https://github.com/Farama-Foundation/Minigrid/issues/444).
    """
    env = RGBImgObsWrapper(gym.make("MiniGrid-BlockedUnlockPickup-v0"))
    obs, info = env.reset()
    assert env.observation_space["image"].shape == obs["image"].shape


@pytest.mark.parametrize("view_size", [3, 5, 7, 9])
def test_rgb_img_partial_obs_wrapper_view_size(view_size):
    """
    RGBImgPartialObsWrapper must honour the view size of the env it wraps
    (https://github.com/Farama-Foundation/Minigrid/issues/419).
    """
    env = RGBImgPartialObsWrapper(
        ViewSizeWrapper(gym.make("MiniGrid-DoorKey-8x8-v0"), agent_view_size=view_size)
    )
    side = view_size * env.tile_size

    obs, _ = env.reset(seed=10)
    assert isinstance(env.observation_space, gym.spaces.Dict)
    assert env.observation_space["image"].shape == (side, side, 3)
    assert obs["image"].shape == (side, side, 3)
    assert env.observation_space["image"].contains(obs["image"])

    obs, _, _, _, _ = env.step(0)
    assert obs["image"].shape == (side, side, 3)
    assert env.observation_space["image"].contains(obs["image"])
    env.close()


@pytest.mark.parametrize("view_size", [3, 5, 7])
def test_rgb_img_partial_obs_wrapper_matches_symbolic_obs(view_size):
    """
    The rendered image must depict exactly the cells reported by the symbolic
    observation of the wrapped env, and no others.
    """
    env_id = "MiniGrid-DoorKey-8x8-v0"
    sym_env = ViewSizeWrapper(gym.make(env_id), agent_view_size=view_size)
    rgb_env = RGBImgPartialObsWrapper(
        ViewSizeWrapper(gym.make(env_id), agent_view_size=view_size)
    )

    sym_obs, _ = sym_env.reset(seed=10)
    rgb_obs, _ = rgb_env.reset(seed=10)

    grid, vis_mask = Grid.decode(sym_obs["image"])
    expected = grid.render(
        rgb_env.tile_size,
        agent_pos=(grid.width // 2, grid.height - 1),
        agent_dir=3,
        highlight_mask=vis_mask,
    )

    assert np.array_equal(rgb_obs["image"], expected)
    sym_env.close()
    rgb_env.close()


def test_rgb_img_partial_obs_wrapper_default_view_size_unchanged():
    """
    Without ViewSizeWrapper the observation must stay identical to the agent
    POV frame rendered by the underlying environment.
    """
    env = RGBImgPartialObsWrapper(gym.make("MiniGrid-LavaCrossingS11N5-v0"))
    obs, _ = env.reset(seed=10)

    assert isinstance(env.unwrapped, MiniGridEnv)
    assert isinstance(env.observation_space, gym.spaces.Dict)
    expected = env.unwrapped.get_frame(tile_size=env.tile_size, agent_pov=True)
    assert np.array_equal(obs["image"], expected)
    assert env.observation_space["image"].shape == obs["image"].shape
    env.close()


@pytest.mark.parametrize("env_id", ["MiniGrid-DoorKey-8x8-v0", "BabyAI-GoToRedBall-v0"])
@pytest.mark.parametrize("view_size, tile_size", [(5, 8), (7, 4), (9, 6)])
def test_partial_rgb_view_size_both_orders(env_id, view_size, tile_size):
    """The outer wrapper selects the encoding for the requested view size."""
    symbolic_env = ViewSizeWrapper(
        RGBImgPartialObsWrapper(gym.make(env_id), tile_size), view_size
    )
    rgb_env = RGBImgPartialObsWrapper(
        ViewSizeWrapper(gym.make(env_id), view_size), tile_size
    )
    reference = gym.make(env_id, agent_view_size=view_size)

    def observe(env, action):
        if action is None:
            return env.reset(seed=123)[0]
        return env.step(action)[0]

    with symbolic_env, rgb_env, reference:
        assert isinstance(reference.unwrapped, MiniGridEnv)
        for action in (None, Actions.left, Actions.forward):
            expected_grid = observe(reference, action)["image"]
            expected_rgb = reference.unwrapped.get_frame(
                tile_size=tile_size, agent_pov=True
            )
            for env, expected in (
                (symbolic_env, expected_grid),
                (rgb_env, expected_rgb),
            ):
                obs = observe(env, action)
                assert env.observation_space.contains(obs)
                np.testing.assert_array_equal(obs["image"], expected)


def test_view_size_replaces_rgb_and_preserves_extra_fields():
    rgb = RGBImgPartialObsWrapper(EmptyEnvWithExtraObs())
    with ViewSizeWrapper(ActionBonus(rgb), 5) as env:
        obs, _ = env.reset(seed=0)
        assert obs["image"].shape == (5, 5, 3)
        np.testing.assert_array_equal(obs["size"], [5, 5])
        assert isinstance(env.unwrapped, MiniGridEnv)
        assert isinstance(rgb.observation_space, gym.spaces.Dict)
        assert env.unwrapped.agent_view_size == 7
        assert rgb.observation_space["image"].shape == (56, 56, 3)


def test_nested_partial_rgb_view_sizes_use_tiles():
    rgb = RGBImgPartialObsWrapper(gym.make("MiniGrid-Empty-5x5-v0"))
    resized = ViewSizeWrapper(ViewSizeWrapper(rgb, 5), 3)
    with RGBImgPartialObsWrapper(resized, tile_size=6) as env:
        obs, _ = env.reset(seed=0)
        assert isinstance(resized.observation_space, gym.spaces.Dict)
        assert resized.observation_space["image"].shape == (3, 3, 3)
        assert obs["image"].shape == (18, 18, 3)
        assert env.observation_space.contains(obs)


def test_partial_rgb_default_supports_custom_pov_render(monkeypatch):
    base = EmptyEnv()
    gen_obs_grid = base.gen_obs_grid
    render = base.get_pov_render
    monkeypatch.setattr(base, "gen_obs_grid", lambda: gen_obs_grid())
    monkeypatch.setattr(base, "get_pov_render", lambda tile_size: render(tile_size))

    with RGBImgPartialObsWrapper(base) as env:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)


def test_partial_rgb_resized_supports_legacy_pov_render(monkeypatch):
    base = EmptyEnv()
    render = base.get_pov_render
    monkeypatch.setattr(base, "get_pov_render", lambda tile_size: render(tile_size))

    with RGBImgPartialObsWrapper(ViewSizeWrapper(base, 5)) as env:
        obs, _ = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        np.testing.assert_array_equal(obs["image"], render(8, agent_view_size=5))


def test_partial_rgb_resized_uses_custom_pov_render(monkeypatch):
    base = EmptyEnv()
    frame = np.zeros((40, 40, 3), dtype=np.uint8)

    def render(tile_size, *, agent_view_size):
        assert (tile_size, agent_view_size) == (8, 5)
        return frame

    monkeypatch.setattr(base, "get_pov_render", render)
    with RGBImgPartialObsWrapper(ViewSizeWrapper(base, 5)) as env:
        obs, _ = env.reset(seed=0)
        assert obs["image"] is frame
