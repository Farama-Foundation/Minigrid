# Release Notes

## Minigrid 3.4.0: 3x speed up, maze environments, bug fixes

*Released on 2026-12-29 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v3.4.0) - [PyPI](https://pypi.org/project/minigrid/3.4.0/)*

### Minigrid 3.4.0 Release Notes

This release brings significant performance improvements, as MiniGrid 3.4.0 runs about 3× as many steps per second as 3.3.0.
It also adds six maze environments with walls or lava, and introduces new versions of several MiniGrid and BabyAI tasks (`PutNear`, `GoToObject`, `MiniGrid-ObstructedMaze-2Q`, `BabyAI-SynthS5R2`, `BabyAI-UnlockPickup`, and `BabyAI-UnlockPickupDist`). MiniGrid now requires Gymnasium 1.1.0 or later and NumPy 2.0 or later.

#### Performance

* Speed up observation generation in MiniGrid by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/594](https://github.com/Farama-Foundation/Minigrid/pull/594)
* Reuse grid coordinates in `SymbolicObsWrapper` in rollout benchmarks by @dexhunter in [https://github.com/Farama-Foundation/Minigrid/pull/617](https://github.com/Farama-Foundation/Minigrid/pull/617)

#### New environments and versions

* Complete `MazeEnv` from #317 with fixes to maze generation and solvability tests for all six variants (walls or lava at 9×9, 11×11, and 15×15) by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/Minigrid/pull/530](https://github.com/Farama-Foundation/Minigrid/pull/530)
* Use a 2×2 grid of rooms with 7 distractors in `BabyAI-SynthS5R2-v1` and keep the 2×3 layout with 18 distractors in `v0` by @harshaa765 and @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/577](https://github.com/Farama-Foundation/Minigrid/pull/577) and [https://github.com/Farama-Foundation/Minigrid/pull/589](https://github.com/Farama-Foundation/Minigrid/pull/589)
* Start the agent in the middle room in `MiniGrid-ObstructedMaze-2Q-v2` and preserve the side-room start in `v0` and `v1` by @harshaa765 and @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/578](https://github.com/Farama-Foundation/Minigrid/pull/578) and [https://github.com/Farama-Foundation/Minigrid/pull/591](https://github.com/Farama-Foundation/Minigrid/pull/591)
* Raise the default episode limit from 72 steps in `v0` to 288 steps in `BabyAI-UnlockPickup-v1` and `BabyAI-UnlockPickupDist-v1` by @harshaa765 and @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/576](https://github.com/Farama-Foundation/Minigrid/pull/576) and [https://github.com/Farama-Foundation/Minigrid/pull/592](https://github.com/Farama-Foundation/Minigrid/pull/592)
* Check that the target is still present when the agent drops an object in `MiniGrid-PutNear-6x6-N2-v1` and `MiniGrid-PutNear-8x8-N3-v1` by @shengwei-peng in [https://github.com/Farama-Foundation/Minigrid/pull/634](https://github.com/Farama-Foundation/Minigrid/pull/634)
* Reward `done` next to the target’s current position in `MiniGrid-GoToObject-6x6-N2-v1` and `MiniGrid-GoToObject-8x8-N2-v1` by @matthewalberto in [https://github.com/Farama-Foundation/Minigrid/pull/584](https://github.com/Farama-Foundation/Minigrid/pull/584)
* Mark superseded MiniGrid and BabyAI environment IDs as deprecated in the documentation by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/595](https://github.com/Farama-Foundation/Minigrid/pull/595)

#### Wrapper changes

* Respect `Discrete.start` when `StochasticActionWrapper` samples a replacement action by @wenke-huang in [https://github.com/Farama-Foundation/Minigrid/pull/581](https://github.com/Farama-Foundation/Minigrid/pull/581)
* Preserve all keys from the wrapped observation space in `DictObservationSpaceWrapper` by @Yasser-Ameur in [https://github.com/Farama-Foundation/Minigrid/pull/607](https://github.com/Farama-Foundation/Minigrid/pull/607)
* Return resized RGB images when `RGBImgPartialObsWrapper` is applied last and symbolic observations when `ViewSizeWrapper` is applied last by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/596](https://github.com/Farama-Foundation/Minigrid/pull/596) and [https://github.com/Farama-Foundation/Minigrid/pull/648](https://github.com/Farama-Foundation/Minigrid/pull/648)
* Count actions passed as zero-dimensional NumPy arrays in `ActionBonus` by @labudoge in [https://github.com/Farama-Foundation/Minigrid/pull/639](https://github.com/Farama-Foundation/Minigrid/pull/639)

#### Bug fixes

* Fix `Room.rand_pos()` to call the renamed `_rand_pos()` helper by @harshaa765 in [https://github.com/Farama-Foundation/Minigrid/pull/575](https://github.com/Farama-Foundation/Minigrid/pull/575)
* Prevent a crash when closing the manual control window by @harshaa765 in [https://github.com/Farama-Foundation/Minigrid/pull/573](https://github.com/Farama-Foundation/Minigrid/pull/573)
* Preserve the goal position in `FourRooms` when `goal_pos` is set by @harshaa765 in [https://github.com/Farama-Foundation/Minigrid/pull/574](https://github.com/Farama-Foundation/Minigrid/pull/574)
* Set the default `MemoryEnv` grid size to 7×7 and reject even sizes by @n-o-t-mugen in [https://github.com/Farama-Foundation/Minigrid/pull/628](https://github.com/Farama-Foundation/Minigrid/pull/628)
* Include the object the agent is carrying in `MiniGridEnv.hash()` by @Yasser-Ameur in [https://github.com/Farama-Foundation/Minigrid/pull/608](https://github.com/Farama-Foundation/Minigrid/pull/608)
* Respect `highlight=False` when rendering the agent’s view by @M-Colley in [https://github.com/Farama-Foundation/Minigrid/pull/627](https://github.com/Farama-Foundation/Minigrid/pull/627)
* Fix the rarest and most common pattern heuristics in Wave Function Collapse (WFC) environments by @M-Colley in [https://github.com/Farama-Foundation/Minigrid/pull/626](https://github.com/Farama-Foundation/Minigrid/pull/626)
* Compare the `done` action by value in BabyAI’s `AndInstr` by @sohailshk in [https://github.com/Farama-Foundation/Minigrid/pull/580](https://github.com/Farama-Foundation/Minigrid/pull/580)
* Prevent the BabyAI bot from getting stuck in replanning loops, log mission generation retries, and limit the number of steps in bot tests by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/590](https://github.com/Farama-Foundation/Minigrid/pull/590)

#### Dependencies

* Raise the minimum versions to Gymnasium 1.1.0 and NumPy 2.0 by @jkterry1 in [https://github.com/Farama-Foundation/Minigrid/pull/642](https://github.com/Farama-Foundation/Minigrid/pull/642) and [https://github.com/Farama-Foundation/Minigrid/pull/643](https://github.com/Farama-Foundation/Minigrid/pull/643)
* Require Matplotlib 3.8.4 or later in the `testing` extra for NumPy 2 compatibility by @jkterry1 in [https://github.com/Farama-Foundation/Minigrid/pull/645](https://github.com/Farama-Foundation/Minigrid/pull/645)
* Require Sphinx 9 or later and celshast 0.0.4 or later to build the documentation by @BolunDai0216 in [https://github.com/Farama-Foundation/Minigrid/pull/614](https://github.com/Farama-Foundation/Minigrid/pull/614)

#### CI/CD

* Run tests on every pull request to `main` and reduce duplicate Python test jobs by @jkterry1 in [https://github.com/Farama-Foundation/Minigrid/pull/605](https://github.com/Farama-Foundation/Minigrid/pull/605) and [https://github.com/Farama-Foundation/Minigrid/pull/644](https://github.com/Farama-Foundation/Minigrid/pull/644)
* Remove macOS and Windows test jobs from CI by @jkterry1 in [https://github.com/Farama-Foundation/Minigrid/pull/610](https://github.com/Farama-Foundation/Minigrid/pull/610) and [https://github.com/Farama-Foundation/Minigrid/pull/611](https://github.com/Farama-Foundation/Minigrid/pull/611)
* Cancel unfinished CI runs for older commits on `main` by @jkterry1 in [https://github.com/Farama-Foundation/Minigrid/pull/612](https://github.com/Farama-Foundation/Minigrid/pull/612)
* Use the episode step limit set by `reset()` in BabyAI bot tests by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/651](https://github.com/Farama-Foundation/Minigrid/pull/651)
* Filter out Dependabot notifications for `uv.lock` by @Trenza1ore in [https://github.com/Farama-Foundation/Minigrid/pull/615](https://github.com/Farama-Foundation/Minigrid/pull/615)
* Wait for PyPI publishing to finish before reporting a missing release by @Trenza1ore in [https://github.com/Farama-Foundation/Minigrid/pull/616](https://github.com/Farama-Foundation/Minigrid/pull/616)
* Retry temporary API failures up to seven times in scheduled workflows by @Trenza1ore in [https://github.com/Farama-Foundation/Minigrid/pull/621](https://github.com/Farama-Foundation/Minigrid/pull/621) and [https://github.com/Farama-Foundation/Minigrid/pull/640](https://github.com/Farama-Foundation/Minigrid/pull/640)
* Retry failed API reads when reporting CI failures on `main` by @jkterry1 in [https://github.com/Farama-Foundation/Minigrid/pull/631](https://github.com/Farama-Foundation/Minigrid/pull/631)
* Upgrade actions versions by @dependabot[bot] in [https://github.com/Farama-Foundation/Minigrid/pull/619](https://github.com/Farama-Foundation/Minigrid/pull/619) and @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/646](https://github.com/Farama-Foundation/Minigrid/pull/646)

#### Documentation

* Show a trained agent solving different environments by @kiroqian in [https://github.com/Farama-Foundation/Minigrid/pull/570](https://github.com/Farama-Foundation/Minigrid/pull/570), @Boulea7 in [https://github.com/Farama-Foundation/Minigrid/pull/572](https://github.com/Farama-Foundation/Minigrid/pull/572), @anthonymerx in [https://github.com/Farama-Foundation/Minigrid/pull/527](https://github.com/Farama-Foundation/Minigrid/pull/527), and @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/600](https://github.com/Farama-Foundation/Minigrid/pull/600)
* Clarify that `FullyObsWrapper` encodes the agent in place of the cell it occupies by @NginxL in [https://github.com/Farama-Foundation/Minigrid/pull/582](https://github.com/Farama-Foundation/Minigrid/pull/582)
* Add a Related Projects page to the MiniGrid documentation by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/599](https://github.com/Farama-Foundation/Minigrid/pull/599)
* Add `minigrid-rs` to Related Projects by @BetaNow in [https://github.com/Farama-Foundation/Minigrid/pull/603](https://github.com/Farama-Foundation/Minigrid/pull/603)
* Publish Markdown versions of the documentation and an `llms.txt` index for agents and language models by @BolunDai0216 in [https://github.com/Farama-Foundation/Minigrid/pull/586](https://github.com/Farama-Foundation/Minigrid/pull/586)
* Add `AGENTS.md` with development and environment versioning guidelines by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/598](https://github.com/Farama-Foundation/Minigrid/pull/598)
* Fix broken documentation links and schedule regular link checks by @BolunDai0216 in [https://github.com/Farama-Foundation/Minigrid/pull/587](https://github.com/Farama-Foundation/Minigrid/pull/587)
* Fix spelling and grammar in the documentation and environment docstrings by @oysters76 in [https://github.com/Farama-Foundation/Minigrid/pull/585](https://github.com/Farama-Foundation/Minigrid/pull/585)
* Include WFC environments in the overview and correct the sample action by @jkterry1 in [https://github.com/Farama-Foundation/Minigrid/pull/632](https://github.com/Farama-Foundation/Minigrid/pull/632)
* Update the README logo for light and dark modes by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/Minigrid/pull/571](https://github.com/Farama-Foundation/Minigrid/pull/571) and [https://github.com/Farama-Foundation/Minigrid/pull/588](https://github.com/Farama-Foundation/Minigrid/pull/588) and @jkterry1 in [https://github.com/Farama-Foundation/Minigrid/pull/636](https://github.com/Farama-Foundation/Minigrid/pull/636) and [https://github.com/Farama-Foundation/Minigrid/pull/637](https://github.com/Farama-Foundation/Minigrid/pull/637)
* Update README by @jkterry1 in [https://github.com/Farama-Foundation/Minigrid/pull/633](https://github.com/Farama-Foundation/Minigrid/pull/633) and [https://github.com/Farama-Foundation/Minigrid/pull/604](https://github.com/Farama-Foundation/Minigrid/pull/604) and [https://github.com/Farama-Foundation/Minigrid/pull/638](https://github.com/Farama-Foundation/Minigrid/pull/638)
* Remove unused environment figures from the old gallery by @jkterry1 in [https://github.com/Farama-Foundation/Minigrid/pull/635](https://github.com/Farama-Foundation/Minigrid/pull/635)

#### New Contributors

* @oysters76 made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/585](https://github.com/Farama-Foundation/Minigrid/pull/585)
* @sohailshk made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/580](https://github.com/Farama-Foundation/Minigrid/pull/580)
* @kiroqian made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/570](https://github.com/Farama-Foundation/Minigrid/pull/570)
* @Boulea7 made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/572](https://github.com/Farama-Foundation/Minigrid/pull/572)
* @wenke-huang made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/581](https://github.com/Farama-Foundation/Minigrid/pull/581)
* @jkterry1 made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/605](https://github.com/Farama-Foundation/Minigrid/pull/605)
* @Yasser-Ameur made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/607](https://github.com/Farama-Foundation/Minigrid/pull/607)
* @BetaNow made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/603](https://github.com/Farama-Foundation/Minigrid/pull/603)
* @NginxL made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/582](https://github.com/Farama-Foundation/Minigrid/pull/582)
* @M-Colley made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/626](https://github.com/Farama-Foundation/Minigrid/pull/626)
* @n-o-t-mugen made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/628](https://github.com/Farama-Foundation/Minigrid/pull/628)
* @dexhunter made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/617](https://github.com/Farama-Foundation/Minigrid/pull/617)
* @labudoge made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/639](https://github.com/Farama-Foundation/Minigrid/pull/639)
* @shengwei-peng made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/634](https://github.com/Farama-Foundation/Minigrid/pull/634)

**Full Changelog** [v3.3.0…v3.4.0](https://github.com/Farama-Foundation/Minigrid/compare/v3.3.0...v3.4.0)

## Minigrid 3.3.0: Python 3.15 support, MoveActionWrapper, bug fixes

*Released on 2026-12-01 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v3.3.0) - [PyPI](https://pypi.org/project/minigrid/3.3.0/)*

### Minigrid 3.3.0 Release Notes

This release includes official support for Python 3.15, a new `MoveActionWrapper`, and multiple bug fixes, mainly for BabyAI, where multiple environments received new versions (`BabyAI-GoToImpUnlock`, `BabyAI-Unlock`, `BabyAI-PutNextS5N2Carrying`, `BabyAI-PutNextS6N3Carrying`, `BabyAI-PutNextS7N4Carrying`, `BabyAI-OpenDoorsOrderN2Debug`, `BabyAI-OpenDoorsOrderN4Debug`).

#### Wrappers changes

* Count ActionBonus visits from the source state by @jadenfix in [https://github.com/Farama-Foundation/Minigrid/pull/529](https://github.com/Farama-Foundation/Minigrid/pull/529)
* Add MoveActionWrapper for single-step cardinal movement by @yunyv and @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/569](https://github.com/Farama-Foundation/Minigrid/pull/569)

#### Bug fixes

* Fix Hilbert location heuristic hanging on grids larger than 16x16 by @Sivadheeraj5356 in [https://github.com/Farama-Foundation/Minigrid/pull/548](https://github.com/Farama-Foundation/Minigrid/pull/548)
* Fix max words check by @mrp5623 in [https://github.com/Farama-Foundation/Minigrid/pull/547](https://github.com/Farama-Foundation/Minigrid/pull/547)
* Preserve goal colors when decoding observations by @yunyv in [https://github.com/Farama-Foundation/Minigrid/pull/542](https://github.com/Farama-Foundation/Minigrid/pull/542)
* Give the same state the same hash in MiniGridEnv.hash() by @matthewalberto in [https://github.com/Farama-Foundation/Minigrid/pull/562](https://github.com/Farama-Foundation/Minigrid/pull/562)
* Fix initial observations and first-drop rewards in PutNext carrying tasks by @antonsoo in [https://github.com/Farama-Foundation/Minigrid/pull/531](https://github.com/Farama-Foundation/Minigrid/pull/531)
* Fix BabyAI sequence instructions failing when the first one is completed by @plox-sumit in [https://github.com/Farama-Foundation/Minigrid/pull/533](https://github.com/Farama-Foundation/Minigrid/pull/533)
* Fix strict PutNext rejecting the requested object by @Yushu-Li in [https://github.com/Farama-Foundation/Minigrid/pull/545](https://github.com/Farama-Foundation/Minigrid/pull/545)
* Compare room indices by value in the BabyAI Unlock levels by @harshaa765 in [https://github.com/Farama-Foundation/Minigrid/pull/543](https://github.com/Farama-Foundation/Minigrid/pull/543)
* Fix MissionSpace rejecting placeholders that overlap by one character by @abhishekcpp007 in [https://github.com/Farama-Foundation/Minigrid/pull/551](https://github.com/Farama-Foundation/Minigrid/pull/551)
* Handle mixed placeholder modes in MissionSpace equality by @DebuG6290 in [https://github.com/Farama-Foundation/Minigrid/pull/544](https://github.com/Farama-Foundation/Minigrid/pull/544)
* Fix MiniGrid mission space bounds for custom vocabulary IDs by @DebuG6290 in [https://github.com/Farama-Foundation/Minigrid/pull/563](https://github.com/Farama-Foundation/Minigrid/pull/563)
* Cache rendered tiles separately for each supersampling factor by @justavibedev in [https://github.com/Farama-Foundation/Minigrid/pull/552](https://github.com/Farama-Foundation/Minigrid/pull/552)
* Return False for non-string mission membership queries by @jadenfix in [https://github.com/Farama-Foundation/Minigrid/pull/541](https://github.com/Farama-Foundation/Minigrid/pull/541)
* Fix inclusive mission capacity in DictObservationSpaceWrapper by @yunyv in [https://github.com/Farama-Foundation/Minigrid/pull/540](https://github.com/Farama-Foundation/Minigrid/pull/540)
* Bump BabyAI environment versions by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/568](https://github.com/Farama-Foundation/Minigrid/pull/568)

#### CI/CD

* Read README.md as UTF-8 in setup.py (fixes pip install -e . on Windows) by @Sivadheeraj5356 in [https://github.com/Farama-Foundation/Minigrid/pull/546](https://github.com/Farama-Foundation/Minigrid/pull/546)
* Bump pyupgrade version to v3.21.2 by @Trenza1ore in [https://github.com/Farama-Foundation/Minigrid/pull/555](https://github.com/Farama-Foundation/Minigrid/pull/555)
* Add Python 3.15 to workflows, tests workflow without Docker for Linux, macOS, and Windows by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/557](https://github.com/Farama-Foundation/Minigrid/pull/557) and [https://github.com/Farama-Foundation/Minigrid/pull/564](https://github.com/Farama-Foundation/Minigrid/pull/564)
* Reorganize babyai tests by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/565](https://github.com/Farama-Foundation/Minigrid/pull/565)
* Add tests timeout by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/566](https://github.com/Farama-Foundation/Minigrid/pull/566)
* Consolidate tests by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/568](https://github.com/Farama-Foundation/Minigrid/pull/568)

#### Documentation

* Add GridWM-Judge paper to publications list by @Lucas-Jin-Qh in [https://github.com/Farama-Foundation/Minigrid/pull/556](https://github.com/Farama-Foundation/Minigrid/pull/556)
* Introduce the BabyAI and WFC environment pages by @qwist1233-cpu in [https://github.com/Farama-Foundation/Minigrid/pull/554](https://github.com/Farama-Foundation/Minigrid/pull/554)
* Fix homepage logo visibility in dark mode by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/Minigrid/pull/560](https://github.com/Farama-Foundation/Minigrid/pull/560)
* Use SVG favicon so it stays sharp on high-DPI screens by @BolunDai0216 in [https://github.com/Farama-Foundation/Minigrid/pull/559](https://github.com/Farama-Foundation/Minigrid/pull/559)
* Remove the black box around the homepage logo by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/Minigrid/pull/567](https://github.com/Farama-Foundation/Minigrid/pull/567)

#### New Contributors

* @Sivadheeraj5356 made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/548](https://github.com/Farama-Foundation/Minigrid/pull/548)
* @mrp5623 made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/547](https://github.com/Farama-Foundation/Minigrid/pull/547)
* @Lucas-Jin-Qh made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/556](https://github.com/Farama-Foundation/Minigrid/pull/556)
* @qwist1233-cpu made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/554](https://github.com/Farama-Foundation/Minigrid/pull/554)
* @yunyv made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/542](https://github.com/Farama-Foundation/Minigrid/pull/542)
* @matthewalberto made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/562](https://github.com/Farama-Foundation/Minigrid/pull/562)
* @antonsoo made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/531](https://github.com/Farama-Foundation/Minigrid/pull/531)
* @plox-sumit made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/533](https://github.com/Farama-Foundation/Minigrid/pull/533)
* @Yushu-Li made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/545](https://github.com/Farama-Foundation/Minigrid/pull/545)
* @harshaa765 made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/543](https://github.com/Farama-Foundation/Minigrid/pull/543)
* @abhishekcpp007 made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/551](https://github.com/Farama-Foundation/Minigrid/pull/551)
* @DebuG6290 made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/544](https://github.com/Farama-Foundation/Minigrid/pull/544)
* @justavibedev made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/552](https://github.com/Farama-Foundation/Minigrid/pull/552)

**Full Changelog**: [https://github.com/Farama-Foundation/Minigrid/compare/v3.2.0…v3.3.0](https://github.com/Farama-Foundation/Minigrid/compare/v3.2.0...v3.3.0)

## Minigrid 3.2.0

*Released on 2026-10-15 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v3.2.0) - [PyPI](https://pypi.org/project/minigrid/3.2.0/)*

### Minigrid 3.2.0 Release Notes

This release includes minor improvements and multiple bug fixes.

#### Improvements

* Avoid full pygame.init() when rendering in human mode by @RewardGuard in [https://github.com/Farama-Foundation/Minigrid/pull/504](https://github.com/Farama-Foundation/Minigrid/pull/504)
* Add angle_atan2 mode and observation_space to DirectionObsWrapper  by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/539](https://github.com/Farama-Foundation/Minigrid/pull/539)

#### Bug fixes

* Fix doc “Create Custom Feature Extractor”, normalized_images by @riiswa in [https://github.com/Farama-Foundation/Minigrid/pull/401](https://github.com/Farama-Foundation/Minigrid/pull/401)
* Fix doc site title casing and non-deterministic seeded reset in BabyAI LevelGen envs by @BolunDai0216 in [https://github.com/Farama-Foundation/Minigrid/pull/503](https://github.com/Farama-Foundation/Minigrid/pull/503)
* Pass seed and options through DirectionObsWrapper.reset by @DenisDrobyshev in [https://github.com/Farama-Foundation/Minigrid/pull/509](https://github.com/Farama-Foundation/Minigrid/pull/509)
* Fix PositionBonus wrapper ignoring the `scale` parameter (issue #473) by @teddytennant in [https://github.com/Farama-Foundation/Minigrid/pull/505](https://github.com/Farama-Foundation/Minigrid/pull/505)
* Declare the space SymbolicObsWrapper actually returns by @DenisDrobyshev in [https://github.com/Farama-Foundation/Minigrid/pull/510](https://github.com/Farama-Foundation/Minigrid/pull/510)
* Fix MissionSpace validation with overlapping placeholders by @jadenfix in [https://github.com/Farama-Foundation/Minigrid/pull/525](https://github.com/Farama-Foundation/Minigrid/pull/525)
* Draw the substituted action from the env RNG, over the whole action space by @DenisDrobyshev in [https://github.com/Farama-Foundation/Minigrid/pull/519](https://github.com/Farama-Foundation/Minigrid/pull/519)
* Fix WFC generation stopping after the first failed attempt by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/Minigrid/pull/532](https://github.com/Farama-Foundation/Minigrid/pull/532)
* Fix DictObservationSpaceWrapper mission space upper bound by @yurekami in [https://github.com/Farama-Foundation/Minigrid/pull/512](https://github.com/Farama-Foundation/Minigrid/pull/512)
* Fix the goal position DirectionObsWrapper uses for its direction by @raashish1601 in [https://github.com/Farama-Foundation/Minigrid/pull/526](https://github.com/Farama-Foundation/Minigrid/pull/526)

#### Documentation updates

* Change master branch references to main by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/499](https://github.com/Farama-Foundation/Minigrid/pull/499)
* Add Python version badge to README by @Trenza1ore in [https://github.com/Farama-Foundation/Minigrid/pull/502](https://github.com/Farama-Foundation/Minigrid/pull/502)
* Update docs theme to use celshast by @Trenza1ore in [https://github.com/Farama-Foundation/Minigrid/pull/506](https://github.com/Farama-Foundation/Minigrid/pull/506)
* Add WFC algorithm and implementation citation links by @quinnarnold in [https://github.com/Farama-Foundation/Minigrid/pull/522](https://github.com/Farama-Foundation/Minigrid/pull/522)

#### Other

* Drop Python 3.10 support by @jyotirmaypaliwal in [https://github.com/Farama-Foundation/Minigrid/pull/528](https://github.com/Farama-Foundation/Minigrid/pull/528)

#### New Contributors

* @Trenza1ore made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/502](https://github.com/Farama-Foundation/Minigrid/pull/502)
* @RewardGuard made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/504](https://github.com/Farama-Foundation/Minigrid/pull/504)
* @riiswa made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/401](https://github.com/Farama-Foundation/Minigrid/pull/401)
* @DenisDrobyshev made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/509](https://github.com/Farama-Foundation/Minigrid/pull/509)
* @teddytennant made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/505](https://github.com/Farama-Foundation/Minigrid/pull/505)
* @jadenfix made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/525](https://github.com/Farama-Foundation/Minigrid/pull/525)
* @jyotirmaypaliwal made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/528](https://github.com/Farama-Foundation/Minigrid/pull/528)
* @quinnarnold made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/522](https://github.com/Farama-Foundation/Minigrid/pull/522)
* @yurekami made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/512](https://github.com/Farama-Foundation/Minigrid/pull/512)
* @raashish1601 made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/526](https://github.com/Farama-Foundation/Minigrid/pull/526)

**Full Changelog**: [https://github.com/Farama-Foundation/Minigrid/compare/v3.1.0…v3.2.0](https://github.com/Farama-Foundation/Minigrid/compare/v3.1.0...v3.2.0)

## Minigrid 3.1.0

*Released on 2026-05-11 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v3.1.0) - [PyPI](https://pypi.org/project/minigrid/3.1.0/)*

### Minigrid 3.1.0 Release Notes

This is a maintenance release aiming to introduce official support for Python 3.13 and 3.14 versions.

#### New features

* Add Room Size Customization to MiniGrid MultiRoom Environment by @BartekCupial in [https://github.com/Farama-Foundation/Minigrid/pull/457](https://github.com/Farama-Foundation/Minigrid/pull/457)
* Add scaling for PositionBonus by @Mahrkeenerh in [https://github.com/Farama-Foundation/Minigrid/pull/433](https://github.com/Farama-Foundation/Minigrid/pull/433)

#### Bug fixes

* Fix for spec.to_json() for CrossingEnv (issue #396) by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/483](https://github.com/Farama-Foundation/Minigrid/pull/483)
* Fix MiniGrid-MultiRoom-N4-S5 (issue #471) by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/487](https://github.com/Farama-Foundation/Minigrid/pull/487)

#### Documentation and examples

* Updated action documentation for relevant environments by @Martin36 in [https://github.com/Farama-Foundation/Minigrid/pull/464](https://github.com/Farama-Foundation/Minigrid/pull/464)
* Add ‘import minigrid’ to example in docs/index.md. by @carlosgmartin in [https://github.com/Farama-Foundation/Minigrid/pull/458](https://github.com/Farama-Foundation/Minigrid/pull/458)
* Update README.md by @Tanmay692004 in [https://github.com/Farama-Foundation/Minigrid/pull/463](https://github.com/Farama-Foundation/Minigrid/pull/463), and @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/494](https://github.com/Farama-Foundation/Minigrid/pull/494)
* Update publications.md by @Pascalson in [https://github.com/Farama-Foundation/Minigrid/pull/470](https://github.com/Farama-Foundation/Minigrid/pull/470), @aklein1995 in [https://github.com/Farama-Foundation/Minigrid/pull/472](https://github.com/Farama-Foundation/Minigrid/pull/472), and @MuvvalaKaran in [https://github.com/Farama-Foundation/Minigrid/pull/476](https://github.com/Farama-Foundation/Minigrid/pull/476)
* Fix incorrect links to Python modules in docs by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/486](https://github.com/Farama-Foundation/Minigrid/pull/486)
* Fix gen_env_docs when canonical_wfc_env_name is not in wfc_envs by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/492](https://github.com/Farama-Foundation/Minigrid/pull/492)
* Update WFC docs by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/495](https://github.com/Farama-Foundation/Minigrid/pull/495)
* Fix list.html generation by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/496](https://github.com/Farama-Foundation/Minigrid/pull/496)

#### Workflows and CI/CD

* Update Minigrid with pre-commit, fix ci, and clean up by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Minigrid/pull/465](https://github.com/Farama-Foundation/Minigrid/pull/465)
* Update workflows by @mwydmuch in [https://github.com/Farama-Foundation/Minigrid/pull/490](https://github.com/Farama-Foundation/Minigrid/pull/490), [https://github.com/Farama-Foundation/Minigrid/pull/493](https://github.com/Farama-Foundation/Minigrid/pull/493)

#### New Contributors

* @carlosgmartin made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/458](https://github.com/Farama-Foundation/Minigrid/pull/458)
* @Tanmay692004 made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/463](https://github.com/Farama-Foundation/Minigrid/pull/463)
* @BartekCupial made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/457](https://github.com/Farama-Foundation/Minigrid/pull/457)
* @Martin36 made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/464](https://github.com/Farama-Foundation/Minigrid/pull/464)
* @Mahrkeenerh made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/433](https://github.com/Farama-Foundation/Minigrid/pull/433)
* @Pascalson made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/470](https://github.com/Farama-Foundation/Minigrid/pull/470)
* @MuvvalaKaran made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/476](https://github.com/Farama-Foundation/Minigrid/pull/476)
* @mwydmuch made their first contribution in [https://github.com/Farama-Foundation/Minigrid/pull/483](https://github.com/Farama-Foundation/Minigrid/pull/483)

**Full Changelog**: [https://github.com/Farama-Foundation/Minigrid/compare/v2.5.0…v3.1.0](https://github.com/Farama-Foundation/Minigrid/compare/v2.5.0...v3.1.0)

## Minigrid 2.5.0 / 3.0.0

*Released on 2024-11-17 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v2.5.0) - [PyPI](https://pypi.org/project/minigrid/2.5.0/)*

### Minigrid 2.5.0 / 3.0.0 Release Notes

#### WARNING
Due to mistake v.2.5.0 and v3.0.0 on PyPI are exactly the same version.

In this release, we added support for Gymnasium 1.0.0 and NumPy 2.0.0+ and made many bug fixes.

#### New Features

- Allow custom goal colors by @m-barker in [https://github.com/Farama-Foundation/Minigrid/pull/451](https://github.com/Farama-Foundation/Minigrid/pull/451)
- Added support of Gymnasium to 1.0.0 and NumPy to 2.0.0+ by @BolunDai0216 in [https://github.com/Farama-Foundation/Minigrid/pull/453](https://github.com/Farama-Foundation/Minigrid/pull/453)

#### Bug Fixes

- Fixed the issue when generating non-square DoorKey environments by @rbankosegger in [https://github.com/Farama-Foundation/Minigrid/pull/429](https://github.com/Farama-Foundation/Minigrid/pull/429)
- Fixed the documentation `env-id` parameter by @turbotimon in [https://github.com/Farama-Foundation/Minigrid/pull/430](https://github.com/Farama-Foundation/Minigrid/pull/430)
- Corrected the registered configuration for UnlockPickupEnv  by @MarcSpeckmann in [https://github.com/Farama-Foundation/Minigrid/pull/437](https://github.com/Farama-Foundation/Minigrid/pull/437)
- Fixed`FlatObsWrapper` observation `dtype` by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Minigrid/pull/435](https://github.com/Farama-Foundation/Minigrid/pull/435)
- Swapped the width and height in RGBImgObsWrapper @catanzaromj in [https://github.com/Farama-Foundation/Minigrid/pull/445](https://github.com/Farama-Foundation/Minigrid/pull/445)

#### Contributors

This release includes contributions from @VioIchigo, @rbankosegger, @turbotimon, @SimonOuellette35, @MarcSpeckmann, @pseudo-rnd-thoughts, @RaghuSpaceRajan, @jysdoran, @BolunDai0216, @catanzaromj, @m-barker

## Minigrid 2.4.0

*Released on 2024-01-27 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v2.4.0) - [PyPI](https://pypi.org/project/minigrid/2.4.0/)*

### Minigrid 2.4.0 Release Notes

In this release, we added new procedurally generated environments using the wave function collapse environment,  the original BabyAI bot, and dynamically determined `highlighting` in `RGBImgObsWrapper`.

#### New Features

* Added procedural generation of environments using the [Wave Function Collapse algorithm](https://github.com/mxgmn/WaveFunctionCollapse) (adapted from [this python implementation](https://github.com/ikarth/wfc_2019f)). By @jysdoran in [https://github.com/Farama-Foundation/Minigrid/pull/371](https://github.com/Farama-Foundation/Minigrid/pull/371)
* Changes the `observation` method of `RGBImgObsWrapper` such that the agent field-of-view (FOV) highlight is rendered only when the underlying environment has this enabled with the `highlight` bool, by default is True. By @thesofakillers in [https://github.com/Farama-Foundation/Minigrid/pull/388](https://github.com/Farama-Foundation/Minigrid/pull/388)
* Added the BabyAI bot from the original BabyAI repo: [https://github.com/mila-iqia/babyai/blob/master/babyai/bot.py](https://github.com/mila-iqia/babyai/blob/master/babyai/bot.py)
  This bot can be used to generate expert demonstrations in all BabyAI environments. By @thesofakillers in [https://github.com/Farama-Foundation/Minigrid/pull/381](https://github.com/Farama-Foundation/Minigrid/pull/381)

#### Contributors

This release includes contributions from @ thesofakillers, @pseudo-rnd-thoughts, @BolunDai0216, @mansicer, @JupiLogy, @AdamJelley, @timoklein, @jysdoran, @mschweizer, and @Camel-light.

## Minigrid 2.3.1

*Released on 2023-07-22 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v2.3.1) - [PyPI](https://pypi.org/project/minigrid/2.3.1/)*

### Minigrid 2.3.1 Release Notes

This release includes two new features:

- Added a new wrapper that prevents death in states like obstacles or lava, and gives an optional negative reward instead by @sparisi in #374
- Added a tutorial on how to train RL agent on Minigrid environments by @BolunDai0216 in #379

#### Contributors

This release includes contributions from: @mgoulao, @ertsiger, @BolunDai0216, @sparisi, @elliottower.

## Minigrid 2.3.0

*Released on 2023-06-09 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v2.3.0) - [PyPI](https://pypi.org/project/minigrid/2.3.0/)*

### Minigrid 2.3.0 Release notes

New release with a couple of small changes that shouldn’t affect users along with a new tutorial and python 3.11 support. Let us know if anything new breaks

#### Breaking changes

* Fix unintended observation space “image” size change in DictObservationWrapper by @jbloomAus in [https://github.com/Farama-Foundation/Minigrid/pull/345](https://github.com/Farama-Foundation/Minigrid/pull/345)
* Fix assertion error message in Grid.set() by @drmeerkat in [https://github.com/Farama-Foundation/Minigrid/pull/347](https://github.com/Farama-Foundation/Minigrid/pull/347)

#### New Features

* Added Tutorial for Environment Creation by @BolunDai0216 in [https://github.com/Farama-Foundation/Minigrid/pull/348](https://github.com/Farama-Foundation/Minigrid/pull/348)
* Added a stochastic action wrapper by @BolunDai0216 in [https://github.com/Farama-Foundation/Minigrid/pull/355](https://github.com/Farama-Foundation/Minigrid/pull/355)
* Adds python 3.11 support and updates pygame to 2.4.0 by @pseudo-rnd-thoughts in [https://github.com/Farama-Foundation/Minigrid/pull/361](https://github.com/Farama-Foundation/Minigrid/pull/361)

#### Documentation changes

* Update home page to use new style, add view code sphinx extension, update copyright and improve SEO by @mgoulao in [https://github.com/Farama-Foundation/Minigrid/pull/352](https://github.com/Farama-Foundation/Minigrid/pull/352)
* Adds DEIR: Efficient and Robust Exploration through Discriminative-Model-Based Episodic Intrinsic Rewards (U-Tokyo, Google Brain, IJCAI 2023) in publications by @alpc104 in [https://github.com/Farama-Foundation/Minigrid/pull/350](https://github.com/Farama-Foundation/Minigrid/pull/350)
* Adds “Minimal Value-Equivalent Partial Models for Scalable and Robust Planning in Lifelong Reinforcement Learning” by Alver and Precup, CoLLAs 2023 to publications by @alversafa in [https://github.com/Farama-Foundation/Minigrid/pull/359](https://github.com/Farama-Foundation/Minigrid/pull/359)

**Full Changelog**: [https://github.com/Farama-Foundation/Minigrid/compare/v2.2.1…v2.3.0](https://github.com/Farama-Foundation/Minigrid/compare/v2.2.1...v2.3.0)

## Minigrid 2.2.1: Change the default screen size

*Released on 2023-03-27 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v2.2.1) - [PyPI](https://pypi.org/project/minigrid/2.2.1/)*

### Minigrid 2.2.1 Release Notes

This release is a minor bugfix:

- Change the default screen size from 1 to 640 by @BolunDai0216 in [https://github.com/Farama-Foundation/Minigrid/pull/340](https://github.com/Farama-Foundation/Minigrid/pull/340)

## Minigrid 2.2.0: added Pygame rendering support, fixed bug in wrappers and environments

*Released on 2023-03-23 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v2.2.0) - [PyPI](https://pypi.org/project/minigrid/2.2.0/)*

### Minigrid 2.2.0 Release Notes

In this release, we added support for rendering using Pygame, which improves the previously Matplotlib-based rendering procedure, this is a breaking change that removes `minigrid.utils.window.Window`. A bug in the SymbolicObsWrapper that results in the wrong observation has been fixed. An error in the documentation regarding the reward function has been corrected. The `ObstructedMaze` environments are now ensured to be solvable. The class `minigrid_env.MiniGridEnv.Actions` is removed since it is the same as `minigrid.core.actions.Actions`.

#### Bug Fixes and Documentation Updates

- For the `MiniGrid-DoorKey-6x6-v0` environment, a hidden variable determining the size was wrong at 5x5, this is updated to 6x6.
  [https://github.com/Farama-Foundation/Minigrid/pull/322](https://github.com/Farama-Foundation/Minigrid/pull/322)
- Since the class `minigrid_env.MiniGridEnv.Actions` is the same as `minigrid.core.actions.Actions`, to make the codebase cleaner, we have deleted the class `minigrid_env.MiniGridEnv.Actions`. This is a breaking change. For any code that relies on `minigrid_env.MiniGridEnv.Actions`, you can simply replace it with `minigrid.core.actions.Actions`.
  [https://github.com/Farama-Foundation/Minigrid/pull/328](https://github.com/Farama-Foundation/Minigrid/pull/328)
- In `SymbolicObsWrapper`, the grid that records the content of each tile is formatted as `[x, y, item]`, which corresponds to `[col, row, item]`, this causes a mismatch in the observation. This mismatch is now resolved.
  [https://github.com/Farama-Foundation/Minigrid/pull/331](https://github.com/Farama-Foundation/Minigrid/pull/331)
- The documentation for the rewards has previously incorrectly stated that the reward is 1 when the environment is solved, while it is actually `1 - 0.9 * (step_count / max_steps)`. Additionally, in `GoToObjectEnv`, there was an error in detecting whether the agent is next to the target. These issues have now been resolved.
  [https://github.com/Farama-Foundation/Minigrid/pull/333](https://github.com/Farama-Foundation/Minigrid/pull/333)
- Previously Minigrid relied on a Matplotlib-based rendering backend. We have added a Pygame-based rendering backend that is faster and more consistent with other Farama libraries. As a result, `minigrid.utils.window.Window` has been removed.
  [https://github.com/Farama-Foundation/Minigrid/pull/313](https://github.com/Farama-Foundation/Minigrid/pull/313)
- In the `ObstructedMaze` environments, the blocking ball placed by `add_door` may cover the box placed on the map by the previous `add_door`, causing the agent to be unable to open certain doors and complete the task. We have updated several of the `ObstructedMaze` environments to be always solvable and are registered as `v1` versions of the environment.
  [https://github.com/Farama-Foundation/Minigrid/pull/334](https://github.com/Farama-Foundation/Minigrid/pull/334)

## Minigrid 2.1.1

*Released on 2023-02-27 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v2.1.1) - [PyPI](https://pypi.org/project/minigrid/2.1.1/)*

### Minigrid 2.1.1 Release Notes

#### Bug Fixes and Documentation Updates

* Added Docstrings to the BabyAI environments by @BolunDai0216 in [https://github.com/Farama-Foundation/Minigrid/pull/302](https://github.com/Farama-Foundation/Minigrid/pull/302)
* Fixed entry point typo for MiniGrid-SimpleCrossingS11N5-v0 by @jbloomAus in [https://github.com/Farama-Foundation/Minigrid/pull/306](https://github.com/Farama-Foundation/Minigrid/pull/306)
* Fixed not changing view size bug in ViewSizeWrapper @jbloomAus in [https://github.com/Farama-Foundation/Minigrid/pull/305](https://github.com/Farama-Foundation/Minigrid/pull/305)

**Full Changelog**: [https://github.com/Farama-Foundation/minigrid/compare/v2.1.0…v2.1.1](https://github.com/Farama-Foundation/minigrid/compare/v2.1.0...v2.1.1)

## Version 2.1.0

*Released on 2022-11-13 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v2.1.0) - [PyPI](https://pypi.org/project/minigrid/2.1.0/)*

### What’s Changed

* Added new [BabyAI](https://github.com/mila-iqia/babyai) level environments. @saleml
* New documentation website at [https://minigrid.farama.org/](https://minigrid.farama.org/) @SiddarGu @mgoulao. @jjshoots
* Update security permissions for GitHub workflows. #252 @andrewtanJS
* Refactor `manual_control.py`. @MathisFederico
* Fix issue with making all environments pickable #269. @MathisFederico
* Include `max_steps` argument in all of the environments. Fix [https://github.com/Farama-Foundation/Minigrid/issues/264](https://github.com/Farama-Foundation/Minigrid/issues/264). @rodrigodelazcano
* Include agent’s position in the `SymbolicObsWrapper` observation. Fix #278. @rodrigodelazcano

#### Type Hinting

* Add type hint to core API. @arjun-kg
* Improve type hint in `MinigridEnv` @micimize
* Add `py.typed` marker to use minigrid’s type annotations in external tooling such as mypy

### New Publications

* [Composition Generalization in Grounded Language Learning via Induced Model Sparsity](https://aclanthology.org/2022.naacl-srw.19/). @smspillaz

## Version 2.0.0

*Released on 2022-09-28 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v2.0.0) - [PyPI](https://pypi.org/project/minigrid/2.0.0/)*

This release transitions the repository dependency from `gym` to `gymnasium`. `gymnasium` is a fork of OpenAI’s Gym library by the maintainers, and is where future maintenance will occur going forward. [gymnasium.farama.org](https://gymnasium.farama.org/)

### What’s Changed

- Migration from `gym` to `gymnasium` v0.26. @rodrigodelazcano
- Package name change from `gym_minigrid` to `minigrid`. @rodrigodelazcano
- Change file structure for better comprehension. @pseudo-rnd-thoughts . The new file structure looks as follows:
  * Divide `minigrid.py` into sub-files for easier comprehension and keep them under `core` directory:
    - `actions.py`: class structure with the actions encodings
    - `constants.py`: constants in the environments such as object colors
    - `grid.py`: the grid class
    - `mission.py`: the mission space implementation
    - `roomgrid.py`: class for environments with rooms
    - `world_object`: object classes (Wall, Ball, Goal, Floor, …)
  * New `utils` directory for rendering files `rendering.py` and `window.py`
- Add automatic doc generation for website, available at [https://farama-foundation.github.io/MiniGrid/](https://farama-foundation.github.io/MiniGrid/). @SiddarGu

### Minor Changes

- Change file name `minigrid.py` to `minigrid_env.py`. Fixes issue #243  @rodrigodelazcano

## V1.2.2: Version 1.2.2

*Released on 2022-09-15 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/V1.2.2) - [PyPI](https://pypi.org/project/minigrid/V1.2.2/)*

### Deprecated package naming (`gym_minigrid` -> `minigrid`)

The PyPi package name for this repository will be changed in future releases and integration with [Gymnasium](https://github.com/Farama-Foundation/Gymnasium). The new name will be `minigrid` and installation will be done with `pip install minigrid` instead of `pip install gym_minigrid`.

This release adds a deprecation warning when importing or installing `gym_minigrid`.

## Version 1.2.1

*Released on 2022-09-11 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v1.2.1) - [PyPI](https://pypi.org/project/minigrid/1.2.1/)*

### Bug Fix

- Fix [#232](https://github.com/Farama-Foundation/MiniGrid/issues/232). Removed `new_step_api=True` argument in `manual_control.py`.  Latest 1.2.0 MiniGrid release is not backward compatible with gym releases previous to v0.26. Thus every minigrid environment has a hard constraint on using new step API and the option to set the argument `new_step_api=True` in the environments was removed. @rodrigodelazcano

## Version 1.2.0

*Released on 2022-09-09 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v1.2.0) - [PyPI](https://pypi.org/project/minigrid/1.2.0/)*

### Release notes for v1.2.0

The changes in this release allow for compatibility with the latest Gym release v0.26. For more information on the API changes in Gym v0.26 see the release notes in [https://github.com/openai/gym/releases](https://github.com/openai/gym/releases).

Previous Gym versions such as v0.22, v0.23, v0.24, and v0.25 are no longer compatible.

The aim of this version is primarily bug fixing, if you find that this does not work, please make an issue or put a message on the Gym discord server in the gym-minigrid channel ([https://discord.gg/nHg2JRN489](https://discord.gg/nHg2JRN489)).

If you are interested in working on gym-minigrid then message PseudoRnd or Rodridelaz on discord.

#### Major Changes

* Support of new step API. The `Env.step` function returns 5 values instead of 4 previously `(observations, reward, termination, truncation, info)`.  . @saleml
* Support of new reset API. The `Env.reset` function returns two values `(obs and info)`. @rodrigodelazcano
* Support of new rendering API. More information about the rendering API can be found in this [blog post](https://younis.dev/blog/render-api/) @rodrigodelazcano
* Add new test files for `window.py`, `benchmark.py` and `manual_control.py` under `test_scripts.py`.@saleml

#### Minor Changes

* Add docstrings to environments @vairodp
* Add paper [“History Compression via Language Models in Reinforcement Learning”](https://proceedings.mlr.press/v162/paischer22a.html)  to README. @pseudo-rnd-thoughts
* Fix import issue #215 @rodrigodelazcano

## Version 1.1.0

*Released on 2022-08-10 - [GitHub](https://github.com/Farama-Foundation/Minigrid/releases/tag/v1.1.0) - [PyPI](https://pypi.org/project/minigrid/1.1.0/)*

This release is compatible with Gym versions, v0.22, v0.23, v0.24 and v0.25.
Incompatible Gym version with v0.21 due to `Env.reset(seed)`

The aim of this version is primarily bug fixing, if you find that this does not work, please make an issue or put a message on the Gym discord server in the gym-minigrid channel ([https://discord.gg/nHg2JRN489](https://discord.gg/nHg2JRN489)).

If you are interested in working on gym-minigrid then message me on discord, PseudoRnd

### Changes

- Removes compatibility with python 3.6 due to python foundation no longer supporting it @rodrigodelazcano
- Moved `benchmark.py` and `manual_control.py` to `gym_minigrid` folder @rodrigodelazcano
- Added `MissionSpace` that is similar to the Gym `Text` space to specify the space for all environments @rodrigodelazcano
- Fixed `benchmark.py` and `manual_control.py` to work @rodrigodelazcano
- Updated the metadata keys of environment `“render.mode”` to `“render_mode”` and `“render.fps”` to `“render_fps”` @saleml #194
- Fixed the wrappers that updated the environment observation space rather than the wrapper observation space @saleml #194
- Added wrapper `DictObservationSpaceWrapper` for changing the mission text to an embedding array. @saleml #194
- Added support for setting a custom max_steps value in door key environment @zeionara #193
- Removed all cases of `from XYZ import *` and `from .XYZ import ABC` in favor of absolute imports. This could cause issues for users that use `from gym_minigrid import *` @pseudo-rnd-thoughts #201
- Rename environments and files for consistency and removed unnecessary environment classes in favor of kwargs in `gym.make` @pseudo-rnd-thoughts #202
  - `BlockedUnlockPickup` -> `BlockedUnlockPickupEnv`
  - `KeyCorridor` -> `KeyCorridorEnv`
  - `LockedRoom` -> `LockedRoomEnv` and `Room` -> `LockedRoom` (this is as multiroom also contains a Room to prevent conflict changed both of their names)
  - `Room` -> `MultiRoom` in multiroom.py
  - `playground_v0.py` -> `playground` and `PlaygroundV0` -> `PlaygroundEnv`
  - `Unlock` -> `UnlockEnv`
  - `UnlockPickup` -> `UnlockPickupEnv`
- Added minimal type checking with pyright @rodrigodelazcano
- Register environments with entrypoint @rodrigodelazcano

```default
# Old
import gym_minigrid
import gym
env = gym.make('MiniGrid-PutNear-6x6-N2-v0')
# or
import gym
env = gym.make('gym_minigrid:MiniGrid-PutNear-6x6-N2-v0')
    
# New
import gym
env = gym.make('MiniGrid-PutNear-6x6-N2-v0')
```

- Fixed `FlatObsWrapper` to contain “,” and increase the `numCharCodes=28` @saleml #207
