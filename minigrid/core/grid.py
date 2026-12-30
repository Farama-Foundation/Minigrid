from __future__ import annotations

from typing import Any, Callable

import numpy as np

from minigrid.core.constants import OBJECT_TO_IDX, TILE_PIXELS
from minigrid.core.world_object import Agent, Wall, WorldObj
from minigrid.utils.rendering import (
    downsample,
    draw_agent,
    fill_coords,
    highlight_img,
    point_in_rect,
)


class Grid:
    """
    Represent a grid and operations on it
    """

    # Static cache of pre-renderer tiles
    tile_cache: dict[tuple[Any, ...], Any] = {}

    # A conservative hint keeps bulk rotations fast for ordinary grids.
    # Removing a marker can leave this true without affecting correctness.
    _may_have_agent = False

    def __init__(self, width: int, height: int):
        assert width >= 3
        assert height >= 3

        self.width: int = width
        self.height: int = height

        self.grid: list[WorldObj | None] = [None] * (width * height)

    def __contains__(self, key: Any) -> bool:
        if isinstance(key, WorldObj):
            for e in self.grid:
                if e is key:
                    return True
        elif isinstance(key, tuple):
            for e in self.grid:
                if e is None:
                    continue
                if (e.color, e.type) == key:
                    return True
                if key[0] is None and key[1] == e.type:
                    return True
        return False

    def __eq__(self, other: Grid) -> bool:
        grid1 = self.encode()
        grid2 = other.encode()
        return np.array_equal(grid2, grid1)

    def __ne__(self, other: Grid) -> bool:
        return not self == other

    def copy(self) -> Grid:
        from copy import deepcopy

        return deepcopy(self)

    def set(self, i: int, j: int, v: WorldObj | None):
        assert (
            0 <= i < self.width
        ), f"column index {i} outside of grid of width {self.width}"
        assert (
            0 <= j < self.height
        ), f"row index {j} outside of grid of height {self.height}"
        self.grid[j * self.width + i] = v
        if isinstance(v, Agent):
            self._may_have_agent = True

    def get(self, i: int, j: int) -> WorldObj | None:
        assert 0 <= i < self.width
        assert 0 <= j < self.height
        assert self.grid is not None
        return self.grid[j * self.width + i]

    def horz_wall(
        self,
        x: int,
        y: int,
        length: int | None = None,
        obj_type: Callable[[], WorldObj] = Wall,
    ):
        if length is None:
            length = self.width - x
        for i in range(0, length):
            self.set(x + i, y, obj_type())

    def vert_wall(
        self,
        x: int,
        y: int,
        length: int | None = None,
        obj_type: Callable[[], WorldObj] = Wall,
    ):
        if length is None:
            length = self.height - y
        for j in range(0, length):
            self.set(x, y + j, obj_type())

    def wall_rect(self, x: int, y: int, w: int, h: int):
        self.horz_wall(x, y, w)
        self.horz_wall(x, y + h - 1, w)
        self.vert_wall(x, y, h)
        self.vert_wall(x + w - 1, y, h)

    def rotate_left(self) -> Grid:
        """
        Rotate the grid to the left (counter-clockwise)
        """

        grid = Grid(self.height, self.width)

        if self._may_have_agent or not can_access_cells_directly(self):
            for x in range(self.width):
                for y in range(self.height):
                    cell = self.get(x, y)
                    if isinstance(cell, Agent):
                        cell = Agent(cell.color, (cell.direction - 1) % 4)
                    grid.set(y, self.width - 1 - x, cell)
            return grid

        # Read columns from right to left to form the rows of the rotated grid.
        cells = []
        for x in reversed(range(self.width)):
            cells.extend(self.grid[x :: self.width])
        grid.grid = cells

        return grid

    def slice(self, topX: int, topY: int, width: int, height: int) -> Grid:
        """
        Get a subset of the grid
        """

        grid = Grid(width, height)
        if self._may_have_agent or not can_access_cells_directly(self):
            for j in range(height):
                for i in range(width):
                    x, y = topX + i, topY + j
                    if 0 <= x < self.width and 0 <= y < self.height:
                        cell = self.get(x, y)
                    else:
                        cell = Wall()
                    grid.set(i, j, cell)
            return grid

        topX, topY = int(topX), int(topY)
        left, right = max(0, topX), min(self.width, topX + width)
        left_pad = range(left - topX)
        right_pad = range(topX + width - right)
        cells = []
        for y in range(topY, topY + height):
            if not 0 <= y < self.height or left >= right:
                for _ in range(width):
                    cells.append(Wall())
                continue

            # Copy the overlapping part of the row and pad each side with walls.
            for _ in left_pad:
                cells.append(Wall())
            offset = y * self.width
            cells.extend(self.grid[offset + left : offset + right])
            for _ in right_pad:
                cells.append(Wall())
        grid.grid = cells

        return grid

    @classmethod
    def render_tile(
        cls,
        obj: WorldObj | None,
        agent_dir: int | None = None,
        highlight: bool = False,
        tile_size: int = TILE_PIXELS,
        subdivs: int = 3,
    ) -> np.ndarray:
        """
        Render a tile and cache the result
        """

        # Hash map lookup key for the cache
        key: tuple[Any, ...] = (agent_dir, highlight, tile_size, subdivs)
        key = obj.encode() + key if obj else key

        if key in cls.tile_cache:
            return cls.tile_cache[key]

        img = np.zeros(
            shape=(tile_size * subdivs, tile_size * subdivs, 3), dtype=np.uint8
        )

        # Draw the grid lines (top and left edges)
        fill_coords(img, point_in_rect(0, 0.031, 0, 1), (100, 100, 100))
        fill_coords(img, point_in_rect(0, 1, 0, 0.031), (100, 100, 100))

        if obj is not None and (agent_dir is None or not isinstance(obj, Agent)):
            obj.render(img)

        # Overlay the agent on top
        if agent_dir is not None:
            draw_agent(img, agent_dir)

        # Highlight the cell if needed
        if highlight:
            highlight_img(img)

        # Downsample the image to perform supersampling/anti-aliasing
        img = downsample(img, subdivs)

        # Cache the rendered tile
        cls.tile_cache[key] = img

        return img

    def render(
        self,
        tile_size: int,
        agent_pos: tuple[int, int] | None = None,
        agent_dir: int | None = None,
        highlight_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Render this grid with tiles of the given size in pixels.

        By default, render agent markers decoded from a full observation.
        Pass both an agent position and direction to override those markers.
        """
        if agent_dir is not None and agent_pos is None:
            raise ValueError("agent_pos is required when specifying agent_dir")

        if highlight_mask is None:
            highlight_mask = np.zeros(shape=(self.width, self.height), dtype=bool)

        # Compute the total grid size
        width_px = self.width * tile_size
        height_px = self.height * tile_size

        img = np.zeros(shape=(height_px, width_px, 3), dtype=np.uint8)

        # Render the grid
        for j in range(0, self.height):
            for i in range(0, self.width):
                cell = self.get(i, j)

                # An explicit pose replaces the recorded agent instead of drawing two.
                if agent_dir is not None and isinstance(cell, Agent):
                    cell = None
                agent_here = agent_dir is not None and np.array_equal(agent_pos, (i, j))
                assert highlight_mask is not None
                tile_img = Grid.render_tile(
                    cell,
                    agent_dir=agent_dir if agent_here else None,
                    highlight=highlight_mask[i, j],
                    tile_size=tile_size,
                )

                ymin = j * tile_size
                ymax = (j + 1) * tile_size
                xmin = i * tile_size
                xmax = (i + 1) * tile_size
                img[ymin:ymax, xmin:xmax, :] = tile_img

        return img

    def encode(self, vis_mask: np.ndarray | None = None) -> np.ndarray:
        """
        Produce a compact numpy encoding of the grid
        """

        array = np.zeros((self.width, self.height, 3), dtype=np.uint8)
        # Initialize visible cells as empty, leaving unseen cells all zero.
        if vis_mask is None:
            array[:, :, 0] = OBJECT_TO_IDX["empty"]
        else:
            vis_mask = vis_mask[: self.width, : self.height].astype(bool, copy=False)
            array[:, :, 0][vis_mask] = OBJECT_TO_IDX["empty"]

        if not can_access_cells_directly(self):
            for i in range(self.width):
                for j in range(self.height):
                    if vis_mask is None or vis_mask[i, j]:
                        cell = self.get(i, j)
                        if cell is not None:
                            array[i, j] = cell.encode()
            return array

        for i in range(self.width):
            for j, cell in enumerate(self.grid[i :: self.width]):
                if cell is not None and (vis_mask is None or vis_mask[i, j]):
                    array[i, j] = cell.encode()

        return array

    @staticmethod
    def decode(array: np.ndarray) -> tuple[Grid, np.ndarray]:
        """
        Decode a grid and its visibility mask. Agent markers retain their
        direction but contain no information about the cell underneath.
        """

        width, height, channels = array.shape
        assert channels == 3

        vis_mask = np.ones(shape=(width, height), dtype=bool)

        grid = Grid(width, height)
        for i in range(width):
            for j in range(height):
                type_idx, color_idx, state = array[i, j]
                v = WorldObj.decode(type_idx, color_idx, state)
                grid.set(i, j, v)
                vis_mask[i, j] = type_idx != OBJECT_TO_IDX["unseen"]

        return grid, vis_mask

    def process_vis(self, agent_pos: tuple[int, int]) -> np.ndarray:
        # Use the same flat row-major indices for the mask and the grid.
        width = self.width
        cells = self.grid if can_access_cells_directly(self) else None
        mask = [False] * (width * self.height)
        # Check each axis before flattening, preserving NumPy's negative indices.
        agent_x = range(width)[agent_pos[0]]
        agent_y = range(self.height)[agent_pos[1]]
        mask[agent_y * width + agent_x] = True

        # Sweep each row left to right, then right to left. A transparent
        # cell reveals its neighbor and both cells directly above them.
        for start in range(agent_y * width, -1, -width):
            end = start + width - 1
            propagated = False
            for step, indices in ((1, range(start, end)), (-1, range(end, start, -1))):
                for i in indices:
                    if not mask[i]:
                        continue
                    if cells is None:
                        cell = self.get(i % width, i // width)
                    else:
                        cell = cells[i]
                    if cell and not cell.see_behind():
                        continue

                    mask[i + step] = True
                    if start > 0:
                        mask[i - width] = mask[i + step - width] = True
                        propagated = True
            if not propagated:
                break

        for i, visible in enumerate(mask):
            if not visible:
                if cells is None:
                    self.set(i % width, i // width, None)
                else:
                    cells[i] = None

        # Public masks are indexed by (x, y).
        return np.array(mask, dtype=bool).reshape(self.height, width).T.copy()


# Keep the originals so class-wide patches are detected too.
_DEFAULT_GET = Grid.get
_DEFAULT_SET = Grid.set


def can_access_cells_directly(grid: Grid) -> bool:
    """Only bypass get/set on an unmodified Grid. Wrappers can patch either at runtime."""
    return (
        type(grid) is Grid
        and Grid.get is _DEFAULT_GET
        and Grid.set is _DEFAULT_SET
        and "get" not in grid.__dict__
        and "set" not in grid.__dict__
    )
