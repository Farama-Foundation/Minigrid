from __future__ import annotations

import numpy as np
import pytest

from minigrid.core.constants import COLOR_NAMES, COLOR_TO_IDX, OBJECT_TO_IDX
from minigrid.core.grid import Grid
from minigrid.core.world_object import Goal, Wall, WorldObj


def test_rectangular_grid_slice_and_rotation():
    grid = Grid(5, 4)
    goal = Goal()
    grid.set(2, 1, goal)

    view = grid.slice(-1, 1, 5, 3)
    assert view.get(3, 0) is goal
    assert isinstance(view.get(0, 0), Wall)
    assert view.get(0, 0) is not view.get(0, 1)

    rotated = view.rotate_left()
    assert (rotated.width, rotated.height) == (3, 5)
    assert rotated.get(0, 1) is goal
    assert rotated.get(1, 4) is view.get(0, 1)
    rotated.set(0, 1, None)
    assert view.get(3, 0) is goal


def test_visibility_checks_each_coordinate_before_clearing_cells():
    grid = Grid(5, 4)
    goal = Goal()
    grid.set(0, 0, goal)
    with pytest.raises(IndexError):
        grid.process_vis((grid.width, 1))
    assert grid.get(0, 0) is goal


def test_visibility_respects_custom_accessors(monkeypatch):
    grid = Grid(5, 4)
    get, set_cell = grid.get, grid.set
    cleared = []

    def get_with_wall(x, y):
        return Wall() if y == 2 else get(x, y)

    def record_set(x, y, cell):
        cleared.append((x, y, cell))
        set_cell(x, y, cell)

    monkeypatch.setattr(grid, "get", get_with_wall)
    monkeypatch.setattr(grid, "set", record_set)
    assert isinstance(grid.rotate_left().get(2, 0), Wall)
    mask = grid.process_vis((2, 3))
    assert mask[:, 2:].all()
    assert not mask[:, :2].any()
    assert cleared == [(x, y, None) for y in range(2) for x in range(5)]


def test_grid_transforms_respect_patched_set(monkeypatch):
    grid = Grid(5, 4)
    grid.set(2, 1, Goal())
    original_set = Grid.set

    def hide_goal(self, x, y, cell):
        original_set(self, x, y, None if isinstance(cell, Goal) else cell)

    monkeypatch.setattr(Grid, "set", hide_goal)
    assert grid.slice(1, 0, 3, 3).get(1, 1) is None
    assert grid.rotate_left().get(1, 2) is None


@pytest.mark.parametrize("color", COLOR_NAMES)
def test_goal_encode_decode_preserves_color(color):
    goal = Goal(color)
    decoded = WorldObj.decode(*goal.encode())

    assert isinstance(decoded, Goal)
    assert decoded.color == color
    assert decoded.encode() == goal.encode()


@pytest.mark.parametrize("direction", range(4))
def test_decode_agent_marker(direction):
    marker = (OBJECT_TO_IDX["agent"], COLOR_TO_IDX["red"], direction)
    decoded = WorldObj.decode(*marker)
    assert decoded is not None and decoded.type == "agent"
    assert decoded.encode() == marker
    np.testing.assert_array_equal(
        Grid.render_tile(decoded), Grid.render_tile(None, agent_dir=direction)
    )
    np.testing.assert_array_equal(
        Grid.render_tile(decoded, agent_dir=0), Grid.render_tile(None, agent_dir=0)
    )


@pytest.mark.parametrize("direction", [-1, 4, 1.5])
def test_decode_invalid_agent_direction(direction):
    with pytest.raises(ValueError, match="direction"):
        WorldObj.decode(OBJECT_TO_IDX["agent"], COLOR_TO_IDX["red"], direction)


def test_agent_pose_requires_position():
    with pytest.raises(ValueError, match="agent_pos"):
        Grid(5, 4).render(8, agent_dir=1)


def test_decoded_agent_can_be_overridden():
    grid = Grid(6, 4)
    encoded = grid.encode()
    encoded[4, 1] = (OBJECT_TO_IDX["agent"], COLOR_TO_IDX["red"], 2)
    encoded[0, 1] = (OBJECT_TO_IDX["unseen"], 0, 0)
    decoded, visible = Grid.decode(encoded)
    assert not visible[0, 1] and visible[4, 1]
    np.testing.assert_array_equal(decoded.encode(visible), encoded)
    for pos in ((4, 1), (2, 1)):
        np.testing.assert_array_equal(
            decoded.render(8, pos, agent_dir=1, highlight_mask=visible),
            grid.render(8, pos, agent_dir=1, highlight_mask=visible),
        )
    np.testing.assert_array_equal(decoded.render(8), grid.render(8, (4, 1), 2))


def test_rotate_decoded_agent_without_changing_the_original():
    image = Grid(6, 4).encode()
    image[4, 1] = (OBJECT_TO_IDX["agent"], COLOR_TO_IDX["blue"], 0)
    grid, _ = Grid.decode(image)
    rotated = grid.slice(1, 0, 5, 4).rotate_left()
    marker = rotated.get(1, 1)
    assert marker is not None
    assert marker.encode() == (OBJECT_TO_IDX["agent"], COLOR_TO_IDX["blue"], 3)
    np.testing.assert_array_equal(grid.encode(), image)
    for _ in range(3):
        rotated = rotated.rotate_left()
    np.testing.assert_array_equal(rotated.encode(), image[1:])


@pytest.mark.parametrize("color", COLOR_NAMES)
@pytest.mark.parametrize("partially_visible", [False, True])
def test_grid_encode_decode_preserves_goal_color(color, partially_visible):
    grid = Grid(5, 4)
    grid.set(2, 1, Goal(color))
    visibility = np.ones((5, 4), dtype=bool)
    if partially_visible:
        visibility[0, :] = False

    encoded = grid.encode(visibility)
    decoded, decoded_visibility = Grid.decode(encoded)

    np.testing.assert_array_equal(decoded_visibility, visibility)
    np.testing.assert_array_equal(decoded.encode(decoded_visibility), encoded)
    np.testing.assert_array_equal(
        decoded.render(8, (1, 2), agent_dir=0),
        grid.render(8, (1, 2), agent_dir=0),
    )
