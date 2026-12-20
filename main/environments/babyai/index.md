# BabyAI Environments

The environments listed below are implemented in the [minigrid/envs/babyai](/minigrid/envs/babyai)
directory. They were imported from the [BabyAI](https://github.com/mila-iqia/babyai) project and
are the levels described in its ICLR 2019 paper. Each level is a Minigrid grid-world paired with an
instruction drawn from the *Baby Language* grammar - “go to the red ball”, “pick up the grey box
behind you, then open a door” - which the agent reads from the `mission` field of the observation,
and with a verifier that decides when that instruction has been carried out. The levels isolate
different competencies, from a single room with grey distractors and no language (`GoToRedBallGrey`)
up to `BossLevel`, a superset of all the others whose instruction can be any sentence of the
grammar. The purpose of the collection is research on grounded language learning.


<div class="env-grid">
    
            <a href="GoToRedBallGrey">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/GoToRedBallGrey.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Go To Red Ball Grey</span>
                    </div>
                </div>
            </a>
    

            <a href="GoToRedBall">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/GoToRedBall.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Go To Red Ball</span>
                    </div>
                </div>
            </a>
    

            <a href="GoToRedBallNoDists">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/GoToRedBallNoDists.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Go To Red Ball No Dists</span>
                    </div>
                </div>
            </a>
    

            <a href="GoToObj">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/GoToObj.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Go To Obj</span>
                    </div>
                </div>
            </a>
    

            <a href="GoToLocal">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/GoToLocal.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Go To Local</span>
                    </div>
                </div>
            </a>
    

            <a href="GoTo">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/GoTo.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Go To</span>
                    </div>
                </div>
            </a>
    

            <a href="GoToImpUnlock">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/GoToImpUnlock.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Go To Imp Unlock</span>
                    </div>
                </div>
            </a>
    

            <a href="GoToSeq">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/GoToSeq.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Go To Seq</span>
                    </div>
                </div>
            </a>
    

            <a href="GoToRedBlueBall">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/GoToRedBlueBall.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Go To Red Blue Ball</span>
                    </div>
                </div>
            </a>
    

            <a href="GoToDoor">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/GoToDoor.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Go To Door</span>
                    </div>
                </div>
            </a>
    

            <a href="GoToObjDoor">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/GoToObjDoor.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Go To Obj Door</span>
                    </div>
                </div>
            </a>
    

            <a href="Open">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/Open.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Open</span>
                    </div>
                </div>
            </a>
    

            <a href="OpenRedDoor">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/OpenRedDoor.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Open Red Door</span>
                    </div>
                </div>
            </a>
    

            <a href="OpenDoor">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/OpenDoor.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Open Door</span>
                    </div>
                </div>
            </a>
    

            <a href="OpenTwoDoors">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/OpenTwoDoors.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Open Two Doors</span>
                    </div>
                </div>
            </a>
    

            <a href="OpenDoorsOrder">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/OpenDoorsOrder.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Open Doors Order</span>
                    </div>
                </div>
            </a>
    

            <a href="Pickup">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/Pickup.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Pickup</span>
                    </div>
                </div>
            </a>
    

            <a href="UnblockPickup">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/UnblockPickup.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Unblock Pickup</span>
                    </div>
                </div>
            </a>
    

            <a href="PickupLoc">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/PickupLoc.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Pickup Loc</span>
                    </div>
                </div>
            </a>
    

            <a href="PickupDist">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/PickupDist.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Pickup Dist</span>
                    </div>
                </div>
            </a>
    

            <a href="PickupAbove">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/PickupAbove.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Pickup Above</span>
                    </div>
                </div>
            </a>
    

            <a href="PutNextLocal">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/PutNextLocal.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Put Next Local</span>
                    </div>
                </div>
            </a>
    

            <a href="PutNext">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/PutNext.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Put Next</span>
                    </div>
                </div>
            </a>
    

            <a href="Unlock">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/Unlock.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Unlock</span>
                    </div>
                </div>
            </a>
    

            <a href="UnlockLocal">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/UnlockLocal.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Unlock Local</span>
                    </div>
                </div>
            </a>
    

            <a href="KeyInBox">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/KeyInBox.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Key In Box</span>
                    </div>
                </div>
            </a>
    

            <a href="UnlockPickup">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/UnlockPickup.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Unlock Pickup</span>
                    </div>
                </div>
            </a>
    

            <a href="BlockedUnlockPickup">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/BlockedUnlockPickup.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Blocked Unlock Pickup</span>
                    </div>
                </div>
            </a>
    

            <a href="UnlockToUnlock">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/UnlockToUnlock.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Unlock To Unlock</span>
                    </div>
                </div>
            </a>
    

            <a href="ActionObjDoor">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/ActionObjDoor.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Action Obj Door</span>
                    </div>
                </div>
            </a>
    

            <a href="FindObjS5">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/FindObjS5.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Find Obj S5</span>
                    </div>
                </div>
            </a>
    

            <a href="KeyCorridor">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/KeyCorridor.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Key Corridor</span>
                    </div>
                </div>
            </a>
    

            <a href="OneRoomS8">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/OneRoomS8.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>One Room S8</span>
                    </div>
                </div>
            </a>
    

            <a href="MoveTwoAcross">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/MoveTwoAcross.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Move Two Across</span>
                    </div>
                </div>
            </a>
    

            <a href="Synth">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/Synth.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Synth</span>
                    </div>
                </div>
            </a>
    

            <a href="SynthLoc">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/SynthLoc.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Synth Loc</span>
                    </div>
                </div>
            </a>
    

            <a href="SynthSeq">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/SynthSeq.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Synth Seq</span>
                    </div>
                </div>
            </a>
    

            <a href="MiniBossLevel">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/MiniBossLevel.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Mini Boss Level</span>
                    </div>
                </div>
            </a>
    

            <a href="BossLevel">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/BossLevel.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Boss Level</span>
                    </div>
                </div>
            </a>
    

            <a href="BossLevelNoUnlock">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/babyai/BossLevelNoUnlock.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Boss Level No Unlock</span>
                    </div>
                </div>
            </a>
    
</div>
