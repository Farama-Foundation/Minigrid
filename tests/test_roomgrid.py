from __future__ import annotations

from minigrid.envs import KeyCorridorEnv


def test_room_rand_pos_inside_room():
    """`Room.rand_pos` should return a cell inside the room, not on its walls"""
    env = KeyCorridorEnv(num_rows=3, room_size=6)
    env.reset(seed=0)

    for row in env.room_grid:
        for room in row:
            (top_x, top_y), (size_x, size_y) = room.top, room.size
            for _ in range(20):
                x, y = room.rand_pos(env)
                assert top_x < x < top_x + size_x - 1
                assert top_y < y < top_y + size_y - 1
