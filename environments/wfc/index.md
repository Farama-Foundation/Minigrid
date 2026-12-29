# WFC Environments

The environments listed below are implemented in the [minigrid/envs/wfc](/minigrid/envs/wfc)
directory. Instead of laying out a level from fixed rules, each one generates it with the
[Wave Function Collapse algorithm](https://github.com/mxgmn/WaveFunctionCollapse) - adapted from the
[Python implementation by Isaac Karth](https://github.com/ikarth/wfc_2019f) - which samples a new
grid that is locally similar to a small example image, so every `reset()` gives a different level of
the same character. The mission is always to traverse the level to the goal; what changes between
the environments is the pattern they sample from, one per preset, giving mazes, dungeons, rooms and
scattered obstacles. These environments need the optional dependencies, installed with
`pip install minigrid[wfc]`.


<div class="env-grid">
    
            <a href="WFCMazeSimpleEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCMazeSimpleEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Maze Simple</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCDungeonMazeScaledEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCDungeonMazeScaledEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Dungeon Maze Scaled</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCRoomsFabricEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCRoomsFabricEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Rooms Fabric</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCObstaclesBlackdotsEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCObstaclesBlackdotsEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Obstacles Blackdots</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCObstaclesAngularEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCObstaclesAngularEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Obstacles Angular</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCObstaclesHogs3Env">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCObstaclesHogs3Env.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Obstacles Hogs3</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCMazeKnotEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCMazeKnotEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Maze Knot</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCMazeWallEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCMazeWallEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Maze Wall</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCRoomsOfficeEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCRoomsOfficeEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Rooms Office</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCObstaclesHogs2Env">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCObstaclesHogs2Env.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Obstacles Hogs2</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCSkew2Env">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCSkew2Env.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Skew2</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCMazeEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCMazeEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Maze</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCMazeSpiralsEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCMazeSpiralsEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Maze Spirals</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCMazePathsEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCMazePathsEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Maze Paths</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCMazelikeEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCMazelikeEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Mazelike</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCDungeonEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCDungeonEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Dungeon</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCDungeonRoomsEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCDungeonRoomsEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Dungeon Rooms</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCDungeonLessRoomsEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCDungeonLessRoomsEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Dungeon Less Rooms</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCDungeonSpiralsEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCDungeonSpiralsEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Dungeon Spirals</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCRoomsMagicOfficeEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCRoomsMagicOfficeEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Rooms Magic Office</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCSkewCaveEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCSkewCaveEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Skew Cave</span>
                    </div>
                </div>
            </a>
    

            <a href="WFCSkewLakeEnv">
                <div class="env-grid_\_cell">
                    <div class="cell_\_image-container">
                        <img src="../../_static/videos/wfc/WFCSkewLakeEnv.gif">
                    </div>
                    <div class="cell_\_title">
                        <span>Wfc Skew Lake</span>
                    </div>
                </div>
            </a>
    
</div>
