from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import numpy as np
import pygame
import pytest
from pytest_mock import MockerFixture

from minigrid.benchmark import benchmark, benchmark_manual_control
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


def test_benchmark_manual_control(mocker: MockerFixture, capsys):
    """Exercise both views without relying on the CLI's parsed arguments."""
    reset = mocker.spy(MiniGridEnv, "reset")
    close = mocker.spy(MiniGridEnv, "close")
    benchmark_manual_control(
        "MiniGrid-Empty-5x5-v0", num_resets=1, num_frames=2, tile_size=16, seed=42
    )

    assert [call.kwargs["seed"] for call in reset.call_args_list] == [42, 42]
    full, agent = (call.args[0] for call in close.call_args_list)
    assert full.render_size == (5 * 16, 5 * 16)
    assert agent.render_size == (7 * 16, 7 * 16)
    assert agent.step_count == 2
    assert "Agent view FPS:" in capsys.readouterr().out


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
