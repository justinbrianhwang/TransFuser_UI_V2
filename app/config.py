"""
Central configuration constants for the TransFuser-on-CARLA UI.

All numbers that match TransFuser's expected sensor rig come from
team_code_transfuser/submission_agent.py and team_code_transfuser/config.py
(commits in this repo). Do not change those without updating the model side.
"""

# ---------------------------------------------------------------------------
# CARLA server connection
# ---------------------------------------------------------------------------
CARLA_HOST = "127.0.0.1"
CARLA_PORT = 2000
CARLA_TM_PORT = 8000
CARLA_TIMEOUT_S = 10.0

# Map and simulation tick.
# action_repeat=2 in TransFuser config => simulation ticks at 20 Hz, model
# inference at 10 Hz. We mirror that here.
TOWN = "Town10HD_Opt"
SIM_DT = 0.05  # seconds, fixed-step synchronous tick (20 Hz)
ACTION_REPEAT = 2

# ---------------------------------------------------------------------------
# TransFuser sensor rig
#   Source: team_code_transfuser/submission_agent.py:122-182
#   Source: team_code_transfuser/config.py:14-18
# Tuple format: (x, y, z, roll, pitch, yaw)  — meters / degrees, ego frame.
# ---------------------------------------------------------------------------
CAM_W = 960
CAM_H = 480
CAM_FOV = 120.0

CAM_FRONT_TF = (1.3, 0.0, 2.3, 0.0, 0.0,   0.0)
CAM_LEFT_TF  = (1.3, 0.0, 2.3, 0.0, 0.0, -60.0)
CAM_RIGHT_TF = (1.3, 0.0, 2.3, 0.0, 0.0,  60.0)

LIDAR_TF = (1.3, 0.0, 2.5, 0.0, 0.0, -90.0)
# These must match the dataset-collection rig in
# transfuser/team_code_transfuser/data_agent.py:113-118. The released
# ensemble was trained on this exact LiDAR distribution; using CARLA defaults
# (10 Hz, 600k pps) halves point density per frame and makes the model
# under-confident at junctions.
LIDAR_CHANNELS         = 64
LIDAR_RANGE            = 85.0     # meters  (leaderboard/autoagents/agent_wrapper_local.py:126)
LIDAR_PPS              = 1200000  # points per second  (data_agent.py:117)
LIDAR_ROT_HZ           = 20.0     # Hz  (data_agent.py:116) — one full rotation per sim tick
LIDAR_UPPER_FOV        = 10.0     # leaderboard agent_wrapper_local.py:134
LIDAR_LOWER_FOV        = -30.0    # CARLA default (leaderboard does not override)

# LiDAR -> BEV histogram parameters (TransFuser data.py:446-470).
LIDAR_BEV_RES          = 256      # square grid
LIDAR_BEV_PIXELS_PER_M = 8.0
LIDAR_BEV_X_RANGE      = (-16.0, 16.0)   # meters
LIDAR_BEV_Y_RANGE      = (-32.0,  0.0)   # meters
LIDAR_BEV_Z_SPLIT      = -2.3            # meters, ground / above-ground split

# ---------------------------------------------------------------------------
# UI-only chase camera (NOT fed to the model).
# Mounted behind the ego, slightly above, looking forward — so the rear plate
# of the ego is visible at the bottom of the frame.
# ---------------------------------------------------------------------------
CHASE_CAM_TF = (-6.0, 0.0, 3.0, 0.0, -10.0, 0.0)
CHASE_CAM_W  = 800
CHASE_CAM_H  = 600
CHASE_CAM_FOV = 90.0

# ---------------------------------------------------------------------------
# UI window layout
# ---------------------------------------------------------------------------
WINDOW_W = 1600
WINDOW_H = 900
FPS_CAP  = 30

LEFT_RECT       = (0,    0, 280,  900)
CENTER_RECT     = (280,  0, 800,  900)
RIGHT_TOP_RECT  = (1080, 0, 520,  450)
RIGHT_BOT_RECT  = (1080, 450, 520, 450)

BG_COLOR        = (12, 14, 18)
PANEL_BG        = (22, 26, 32)
PANEL_BORDER    = (60, 70, 84)
TEXT_PRIMARY    = (235, 240, 248)
TEXT_DIM        = (140, 150, 165)
ACCENT_THROTTLE = (80, 200, 120)
ACCENT_BRAKE    = (220, 80, 80)

# ---------------------------------------------------------------------------
# NPC traffic to spawn at startup
# ---------------------------------------------------------------------------
NUM_VEHICLES   = 30
NUM_PEDESTRIANS = 20

# ---------------------------------------------------------------------------
# TransFuser checkpoint
# ---------------------------------------------------------------------------
# Directory containing one or more .pth files. The agent loads them as an
# ensemble (submission_agent.py:84-99). Override via env var TRANSFUSER_CKPT.
TRANSFUSER_CKPT_DIR = None  # set at runtime

# Path to the team_code_transfuser source tree (so we can `import` it).
# The TransFuser repo now lives INSIDE transfuser_ui/, so paths are relative
# to this file (transfuser_ui/app/config.py).
import os
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(os.path.join(_THIS_DIR, ".."))
TRANSFUSER_REPO_DIR  = os.path.join(_PROJECT_ROOT, "transfuser")
TRANSFUSER_SRC_DIR   = os.path.join(TRANSFUSER_REPO_DIR, "team_code_transfuser")
LEADERBOARD_DIR      = os.path.join(TRANSFUSER_REPO_DIR, "leaderboard")
SCENARIO_RUNNER_DIR  = os.path.join(TRANSFUSER_REPO_DIR, "scenario_runner")
