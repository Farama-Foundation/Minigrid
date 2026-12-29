from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pygame
import pytest
from pytest_mock import MockerFixture

from minigrid.benchmark import benchmark
from minigrid.core.actions import Actions
from minigrid.manual_control import ManualControl
from minigrid.minigrid_env import MiniGridEnv


def test_random_policy_previews(monkeypatch):
    """Keep trained previews and the Maze solution out of the random batch."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "docs" / "_scripts"))
    from gen_random_policy_gifs import random_policy_envs

    specs = [
        gym.spec("MiniGrid-DoorKey-5x5-v0"),
        gym.spec("MiniGrid-MemoryS7-v0"),
        gym.spec("MiniGrid-GoToDoor-5x5-v0"),
        gym.spec("MiniGrid-MazeS9-v0"),
        gym.spec("MiniGrid-Empty-5x5-v0"),
        gym.spec("MiniGrid-Empty-8x8-v0"),
        gym.spec("BabyAI-GoToDoor-v0"),
    ]
    assert list(random_policy_envs(specs)) == [
        (gym.spec("MiniGrid-Empty-5x5-v0"), "minigrid", "EmptyEnv"),
        (gym.spec("BabyAI-GoToDoor-v0"), "babyai", "GoToDoor"),
    ]


def test_benchmark():
    "Test that the benchmark function works for a specific environment"
    env_id = "MiniGrid-Empty-16x16-v0"
    benchmark(env_id, num_resets=10, num_frames=100)


def test_manual_control(mocker: MockerFixture):
    class FakeRandomKeyboardEvent:
        active_actions = ["left", "right", "up", "space", "page up", "page down"]
        reset_action = "backspace"
        close_action = "escape"

        def __init__(self, reset: bool = False, close: bool = False) -> None:
            if reset:
                self.key = self.reset_action
                return
            if close:
                self.key = self.close_action
                return
            self.key = np.random.choice(self.active_actions)

    env_id = "MiniGrid-Empty-16x16-v0"
    env: MiniGridEnv = gym.make(env_id, render_mode="human")
    manual_control = ManualControl(env)

    for i in range(3):  # 3 resets
        manual_control.reset()
        for j in range(20):  # Do 20 steps
            manual_control.key_handler(FakeRandomKeyboardEvent())

        fake_event = FakeRandomKeyboardEvent(reset=True)
        manual_control.key_handler(fake_event)

    # Close the environment
    mocked_quit = mocker.patch("pygame.quit")
    fake_event = FakeRandomKeyboardEvent(close=True)
    manual_control.key_handler(fake_event)
    mocked_quit.assert_called_once()
    assert manual_control.closed


@pytest.mark.parametrize(
    "close_event",
    [
        pygame.event.Event(pygame.QUIT),
        pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE),
    ],
    ids=["window-closed", "escape-pressed"],
)
def test_manual_control_start_exits_on_close(close_event):
    """Closing the window, or pressing escape, should end the `start` loop
    instead of polling pygame again after it has been shut down"""
    env = gym.make("MiniGrid-Empty-5x5-v0", render_mode="human")
    manual_control = ManualControl(env, seed=0)

    reset = manual_control.reset

    def reset_and_close(seed=None):
        reset(seed)
        # Queue a second event behind the close event, it must not be handled
        pygame.event.post(close_event)
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP))

    manual_control.reset = reset_and_close
    manual_control.start()

    assert manual_control.closed
    assert env.unwrapped.step_count == 0


@pytest.mark.parametrize(
    "key, action",
    [
        (pygame.K_LEFT, Actions.left),
        (pygame.K_RIGHT, Actions.right),
        (pygame.K_UP, Actions.forward),
        (pygame.K_SPACE, Actions.toggle),
        (pygame.K_PAGEUP, Actions.pickup),
        (pygame.K_TAB, Actions.pickup),
        (pygame.K_PAGEDOWN, Actions.drop),
        (pygame.K_LSHIFT, Actions.drop),
        (pygame.K_RETURN, Actions.done),
        (pygame.K_KP_ENTER, Actions.done),
    ],
)
def test_manual_control_key_actions(key, action, mocker: MockerFixture):
    """Each key press should reach the environment as the matching action"""
    env = gym.make("MiniGrid-Empty-5x5-v0", render_mode="human")
    manual_control = ManualControl(env, seed=0)
    step = mocker.patch.object(manual_control, "step")

    reset = manual_control.reset

    def reset_and_press(seed=None):
        reset(seed)
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
        pygame.event.post(pygame.event.Event(pygame.QUIT))

    manual_control.reset = reset_and_press
    manual_control.start()

    step.assert_called_once_with(action)
