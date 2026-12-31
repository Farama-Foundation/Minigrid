from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from numpy.typing import NDArray

from minigrid.envs.wfc.wfclogic import solver as wfc_solver


def test_makeWave() -> None:
    wave = wfc_solver.makeWave(3, 10, 20, ground=[-1])
    assert wave.sum() == (2 * 10 * 19) + (1 * 10 * 1)
    assert wave[2, 5, 19]
    assert not wave[1, 5, 19]


def test_entropyLocationHeuristic() -> None:
    wave = np.ones((5, 3, 4), dtype=bool)  # everything is possible
    wave[1:, 0, 0] = False  # first cell is fully observed
    wave[4, :, 2] = False
    preferences: NDArray[np.float64] = np.ones((3, 4), dtype=np.float64) * 0.5
    preferences[1, 2] = 0.3
    preferences[1, 1] = 0.1
    heu = wfc_solver.makeEntropyLocationHeuristic(preferences)
    result = heu(wave)
    assert (1, 2) == result


def test_hilbertLocationHeuristic() -> None:
    """The Hilbert cell ordering must cover grids larger than 16x16.

    Regression test: ``curve_size`` was hardcoded to ``4`` (a 16x16 curve), so
    the ordering never completed for larger grids.
    """
    pytest.importorskip("hilbertcurve")

    for dim in (20, 48):
        preferences = np.full((dim, dim), 2.0, dtype=np.float64)
        wfc_solver.makeHilbertLocationHeuristic(preferences)
        # fill_with_curve writes curve-order values in [0, 1) into every cell
        assert np.all((preferences >= 0) & (preferences < 1))


def test_observe() -> None:
    my_wave = np.ones((5, 3, 4), dtype=np.bool_)
    my_wave[0, 1, 2] = False

    def locHeu(wave: NDArray[np.bool_]) -> tuple[int, int]:
        assert np.array_equal(wave, my_wave)
        return 1, 2

    def patHeu(weights: NDArray[np.bool_], wave: NDArray[np.bool_]) -> int:
        assert np.array_equal(weights, my_wave[:, 1, 2])
        return 3

    assert wfc_solver.observe(
        my_wave, locationHeuristic=locHeu, patternHeuristic=patHeu
    ) == (
        3,
        1,
        2,
    )


def test_propagate() -> None:
    wave = np.ones((3, 3, 4), dtype=bool)
    adjLists = {}
    # checkerboard #0/#1 or solid fill #2
    adjLists[(+1, 0)] = adjLists[(-1, 0)] = adjLists[(0, +1)] = adjLists[(0, -1)] = [
        [1],
        [0],
        [2],
    ]
    wave[:, 0, 0] = False
    wave[0, 0, 0] = True
    adj = wfc_solver.makeAdj(adjLists)
    wfc_solver.propagate(wave, adj, periodic=False)
    expected_result = np.array(
        [
            [
                [True, False, True, False],
                [False, True, False, True],
                [True, False, True, False],
            ],
            [
                [False, True, False, True],
                [True, False, True, False],
                [False, True, False, True],
            ],
            [
                [False, False, False, False],
                [False, False, False, False],
                [False, False, False, False],
            ],
        ]
    )
    assert np.array_equal(wave, expected_result)


def test_run() -> None:
    wave = wfc_solver.makeWave(3, 3, 4)
    adjLists = {}
    adjLists[(+1, 0)] = adjLists[(-1, 0)] = adjLists[(0, +1)] = adjLists[(0, -1)] = [
        [1],
        [0],
        [2],
    ]
    adj = wfc_solver.makeAdj(adjLists)

    first_result = wfc_solver.run(
        wave.copy(),
        adj,
        locationHeuristic=wfc_solver.lexicalLocationHeuristic,
        patternHeuristic=wfc_solver.lexicalPatternHeuristic,
        periodic=False,
    )

    expected_first_result = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]])

    assert np.array_equal(first_result, expected_first_result)

    event_log: list = []

    def onChoice(pattern: int, i: int, j: int) -> None:
        event_log.append((pattern, i, j))

    def onBacktrack() -> None:
        event_log.append("backtrack")

    second_result = wfc_solver.run(
        wave.copy(),
        adj,
        locationHeuristic=wfc_solver.lexicalLocationHeuristic,
        patternHeuristic=wfc_solver.lexicalPatternHeuristic,
        periodic=True,
        backtracking=True,
        onChoice=onChoice,
        onBacktrack=onBacktrack,
    )

    expected_second_result = np.array([[2, 2, 2, 2], [2, 2, 2, 2], [2, 2, 2, 2]])

    assert np.array_equal(second_result, expected_second_result)
    assert event_log == [(0, 0, 0), "backtrack", (2, 0, 0)]

    class Infeasible(Exception):
        pass

    def explode(wave: NDArray[np.bool_]) -> bool:
        if wave.sum() < 20:
            raise Infeasible
        return False

    with pytest.raises(wfc_solver.Contradiction):
        wfc_solver.run(
            wave.copy(),
            adj,
            locationHeuristic=wfc_solver.lexicalLocationHeuristic,
            patternHeuristic=wfc_solver.lexicalPatternHeuristic,
            periodic=True,
            backtracking=True,
            checkFeasible=explode,
        )


def test_backtrack_propagates_last_remaining_pattern() -> None:
    # On a one-cell ring neither pattern can differ from its own neighbour.
    with pytest.raises(wfc_solver.Contradiction):
        wfc_solver.run(
            wfc_solver.makeWave(2, 1, 1),
            wfc_solver.makeAdj({(0, 1): [[1], [0]]}),
            locationHeuristic=wfc_solver.lexicalLocationHeuristic,
            patternHeuristic=wfc_solver.lexicalPatternHeuristic,
            periodic=True,
            backtracking=True,
        )


@pytest.mark.parametrize("backtracking", [False, True])
def test_all_patterns_rejects_infeasible_final_choice(backtracking: bool) -> None:
    # Either choice resolves the only cell but leaves a pattern unused.
    with pytest.raises(wfc_solver.Contradiction):
        wfc_solver.run(
            wfc_solver.makeWave(2, 1, 1),
            {},
            locationHeuristic=wfc_solver.lexicalLocationHeuristic,
            patternHeuristic=wfc_solver.lexicalPatternHeuristic,
            checkFeasible=wfc_solver.make_global_use_all_patterns(),
            backtracking=backtracking,
        )


def test_all_patterns_backtracks_past_exhausted_choice() -> None:
    # Domains are {0, 1}, {1, 2}, {0}. Both choices at the second cell
    # fail after choosing 0 at the first, so we must revisit the first.
    wave = wfc_solver.makeWave(3, 1, 3)
    wave[2, 0, 0] = False
    wave[0, 0, 1] = False
    wave[1:, 0, 2] = False
    result = wfc_solver.run(
        wave,
        {},
        locationHeuristic=wfc_solver.lexicalLocationHeuristic,
        patternHeuristic=wfc_solver.lexicalPatternHeuristic,
        checkFeasible=wfc_solver.make_global_use_all_patterns(),
        backtracking=True,
    )
    np.testing.assert_array_equal(result, [[1, 2, 0]])


@pytest.mark.parametrize(
    "make_heuristic, expected",
    [
        (wfc_solver.makeRarestPatternHeuristic, 1),
        (wfc_solver.makeMostCommonPatternHeuristic, 0),
    ],
)
def test_count_pattern_heuristics(make_heuristic, expected) -> None:
    # Patterns 0, 1 and 2 are used 3, 2 and 4 times. The cell excludes pattern 2.
    total_wave = (np.arange(4) < np.array([[3], [2], [4]])).reshape(3, 1, 4)
    cell = np.array([True, True, False])
    heu = make_heuristic(np.ones(3), np.random.default_rng(0))
    assert heu(cell, total_wave) == expected


def test_rarest_heuristic_generates_maze() -> None:
    pytest.importorskip("networkx")
    pytest.importorskip("imageio")
    from minigrid.envs.wfc import WFCEnv
    from minigrid.envs.wfc.config import WFC_PRESETS_ALL

    config = dataclasses.replace(
        WFC_PRESETS_ALL["MazeSimple"], choice_heuristic="rarest"
    )
    env = WFCEnv(wfc_config=config, size=9)
    env.reset(seed=0)
