from __future__ import annotations

import gymnasium as gym
import numpy as np
import pygame
import pytest
from pytest_mock import MockerFixture

from minigrid.benchmark import benchmark
from minigrid.manual_control import ManualControl
from minigrid.minigrid_env import MiniGridEnv


def test_benchmark():
    "Test that the benchmark function works for a specific environment"
    env_id = "MiniGrid-Empty-16x16-v0"
    benchmark(env_id, num_resets=10, num_frames=100)


def test_manual_control(mocker: MockerFixture):
    class FakeRandomKeyboardEvent:
        active_actions = ["left", "right", "up", " ", "pageup", "pagedown"]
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
