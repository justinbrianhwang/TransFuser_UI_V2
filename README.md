# TransFuser UI V2

![demo](docs/demo.gif)

A Pygame dashboard that runs the released
[TransFuser](https://github.com/autonomousvision/transfuser) ensemble on a
live CARLA **0.9.16** server (Windows / RTX 5090 / Python 3.12) and
visualises everything the model sees and decides in real time.

The model side (architecture, training, pretrained weights) is **unchanged**;
this repo adds the CARLA glue code, the inference loop, the visualisation,
and a small number of compatibility patches to make the upstream code load
on a modern stack. Every patch is documented in [CHANGES.md](CHANGES.md).

## Layout

```
+----------------------+----------------------------------+----------------------+
|                      |                                  |                      |
|   EGO SPEED          |                                  |   LIDAR  BEV         |
|   THROTTLE           |                                  |   (32 x 32 m,        |
|   BRAKE              |        CHASE  VIEW  +  HUD       |    height-coloured)  |
|   STEER              |        (3rd-person rear)         |                      |
|   WORLD COUNTS       |                                  +----------------------+
|                      |                                  |                      |
|                      |                                  |   FRONT  RGB         |
|   t=  s   FPS        |                                  |   (model input)      |
|                      |                                  |                      |
+----------------------+----------------------------------+----------------------+
       280 px wide               800 px wide                       520 px wide
```

The four panels are driven by a single `state` dict assembled each tick
from `CarlaClient` and `TransFuserInference`.

## Prerequisites

- Windows 11
- NVIDIA GPU with a driver supporting **CUDA 12.8** (RTX 5090 / Blackwell
  needs this — earlier CUDA wheels miss the `sm_120` binaries)
- [Miniconda / Anaconda](https://docs.conda.io/en/latest/miniconda.html)
- **CARLA 0.9.16** extracted somewhere on disk (e.g. `..\CARLA_0.9.16\`).
  This repo does *not* redistribute CARLA — download it from
  [carla.org](https://carla.org) yourself.

## Setup

All paths below are **relative to `transfuser_ui/`** — `cd` there first.

```powershell
cd transfuser_ui

# 1. Create the env (Python 3.12 — pinned by the CARLA wheel)
conda env create -f environment.yml
conda activate transfuser_ui

# 2. Install the CARLA Python wheel (cp312 win_amd64). Adjust the path to
#    point at YOUR CARLA install:
pip install "..\CARLA_0.9.16\PythonAPI\carla\dist\carla-0.9.16-cp312-cp312-win_amd64.whl"

# 3. Make CARLA's navigation agents (BasicAgent, GlobalRoutePlanner)
#    importable. Re-run this every new shell, or persist into your env vars:
$env:PYTHONPATH = "$env:PYTHONPATH;..\CARLA_0.9.16\PythonAPI\carla"

# 4. Download the pretrained TransFuser ensemble (~ several hundred MB).
#    These weights ship from the upstream authors via AWS S3 and are NOT
#    redistributed by this repo.
mkdir checkpoints
Invoke-WebRequest `
  -Uri "https://s3.eu-central-1.amazonaws.com/avg-projects/transfuser/models_2022.zip" `
  -OutFile "checkpoints\models_2022.zip"
Expand-Archive -Path "checkpoints\models_2022.zip" -DestinationPath "checkpoints"
Remove-Item "checkpoints\models_2022.zip"
```

The zip ships four model variants — `transfuser/`, `latentTF/`,
`geometric_fusion/`, `late_fusion/` — each a folder of `model_*.pth`
checkpoints plus `args.txt`. You pass that whole folder to `--ckpt-dir`.

In practice the **`latentTF`** variant has been the most robust on the
0.9.16 stack (its camera-dominant fusion is less sensitive to the LiDAR
distribution drift between CARLA versions).

## Run

```powershell
# Terminal 1 — start the simulator
cd ..\CARLA_0.9.16
.\CarlaUE4.exe -quality-level=Epic

# Terminal 2 — launch the UI
cd ..\transfuser_ui
python main.py --ckpt-dir ".\checkpoints\models_2022\latentTF"

# Or, no model — drive with CARLA's BasicAgent so you can sanity-check the UI
python main.py
```

The agent auto-reroutes when it reaches the current destination, so the
session continues indefinitely until you close the window.

CLI flags:

| flag | default | meaning |
|---|---|---|
| `--host`        | `127.0.0.1`        | CARLA RPC host |
| `--port`        | `2000`             | CARLA RPC port |
| `--town`        | `Town10HD_Opt`     | map to load |
| `--ckpt-dir`    | *(none)*           | one of the four `models_2022/<variant>` folders; omit for BasicAgent fallback |
| `--no-traffic`  | off                | skip NPC vehicle/pedestrian spawn |
| `--seed`        | `0`                | seed for traffic / spawn picks |

## What this project is (and isn't)

✅ A working live-inference harness for the released TransFuser ensemble on
CARLA 0.9.16.
✅ A four-panel real-time UI showing what the model sees and what it
decides.
✅ A documented set of small compatibility patches against the upstream
TransFuser repo so it loads on Py 3.12 / torch 2.7 / cu128 / RTX 5090.

❌ A retraining / fine-tuning pipeline. Training-side files in
`transfuser/team_code_transfuser/` are vendored unchanged but unused at
runtime here.
❌ A drop-in benchmarking entrypoint for the CARLA leaderboard. This is
a *demo* harness, not an evaluation harness.

## What was changed in the vendored `transfuser/` tree

A handful of small patches keep the inference path alive on the modern
stack. They fall into three buckets:

1. **Compatibility** — `np.float` / `np.object` removed in NumPy 1.24+;
   `mmcv` / `mmdet` / `torch_scatter` are very hard to build for
   Py 3.12 + cu128, so unused-at-inference imports are wrapped in
   try / except with tiny inline fallbacks. CARLA 0.9.13+ removed
   `GlobalRoutePlannerDAO`; the leaderboard helper that used it is
   rewritten to call the new `GlobalRoutePlanner(map, hop_resolution)`
   directly.

2. **Inference tuning** — `brake_ratio` raised from `1.1` to `1.4` to
   suppress false-positive PID brakes in turns; the PID's `aim` selector
   in `model.py:control_pid` is rewritten to a distance-based lookahead
   with a lateral-softening factor so the agent stops cutting the corner
   onto the sidewalk during right turns.

3. **Instrumentation** — three blocks of `print` statements in
   `submission_agent.py:run_step` emit `[DBG]` / `[EMG]` / `[FRM]` lines
   every ~0.5 s with `target_point`, predicted waypoints, brake source,
   safety-box bounds, etc. These do not affect control; they exist to
   make the system debuggable from console output alone.

Every patch site has an inline comment explaining the rationale. The full
per-file change list with evidence-of-need is in [CHANGES.md](CHANGES.md).

## File map

```
transfuser_ui/
├── environment.yml             # conda env (Py 3.12 + torch 2.7 + cu128)
├── main.py                     # entry point — argparse, lifecycle, main loop, reroute
├── README.md                   # this file
├── CHANGES.md                  # per-file diff vs upstream TransFuser
├── LICENSE                     # MIT
├── app/
│   ├── config.py               # all constants (sensor rig, layout, paths…)
│   ├── carla_client.py         # CarlaClient — connect, spawn, sensors, traffic, tick
│   ├── inference.py            # TransFuserInference — HybridAgent wrapper
│   └── ui/
│       ├── window.py           # MainWindow — Pygame shell + 3-panel grid
│       ├── widgets.py          # shared draw helpers
│       └── panels/
│           ├── left.py         # speed / throttle / brake / steer / counts
│           ├── center.py       # 3rd-person chase view + HUD
│           ├── lidar.py        # LiDAR BEV (32×32 m)
│           └── front_rgb.py    # ego front RGB (model input)
└── transfuser/                 # vendored upstream — see CHANGES.md
    ├── LICENSE                 # upstream's MIT license, preserved
    ├── team_code_transfuser/   # model + inference path (patched, see CHANGES)
    ├── leaderboard/            # AutonomousAgent base + utils (one file patched)
    └── scenario_runner/        # route helpers (unmodified)
```

The simulator (`CarlaUE4.exe`) and its Python wheel live outside this repo
at `..\CARLA_0.9.16\`.

## Troubleshooting

- **`torch.cuda.is_available()` returns False** — driver too old for
  `sm_120` (RTX 5090). Update to a CUDA 12.8-capable driver, or re-install
  torch from the cu128 wheel index.
- **`ImportError: No module named carla`** — the CARLA wheel isn't in the
  active env. Re-run Setup step 2 with the env activated.
- **`ImportError: No module named agents.navigation`** — `PYTHONPATH` not
  set to include `CARLA_0.9.16/PythonAPI/carla`. Re-run Setup step 3.
- **Black panels for the first ~1 s** — CARLA sensors are still booting.
  The UI renders "NO SIGNAL" until the first frame arrives.
- **`HybridAgent` route-planner errors** — the global plan was not pushed
  before the first `step()`. `main.py` already calls `set_global_plan`
  before the loop; if you skip it, run with no `--ckpt-dir` first to
  verify the rest of the stack works.
- **Pygame window opens but freezes** — CARLA tick is blocking. Make sure
  the simulator is running and that you only have ONE client at port 2000.

## License

MIT, see [LICENSE](LICENSE). The vendored `transfuser/` subtree retains
its own MIT license at `transfuser/LICENSE`
(Copyright © 2022 Autonomous Vision Group). CARLA itself is **not**
redistributed by this repo — install it separately from
[carla.org](https://carla.org).

## Credits

- Chitta et al., *TransFuser: Imitation with Transformer-Based
  Sensor Fusion for Autonomous Driving*, PAMI 2022 / CVPR 2021.
  Upstream repo: <https://github.com/autonomousvision/transfuser>
- CARLA Team, *CARLA: An Open Urban Driving Simulator*, CoRL 2017.
  <https://carla.org>

Compatibility patching, UI, and live-inference harness in this repo by
**sunjun7559**.
