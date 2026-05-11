# Upstream Changes

This document lists every file under `transfuser/` that has been modified
relative to the upstream
[autonomousvision/transfuser](https://github.com/autonomousvision/transfuser)
repository, along with why each change was made. All other files in
`transfuser/` are vendored unchanged.

The new code (everything outside `transfuser/`) is original to this project
and not derived from upstream; see [README.md](README.md) for layout.

---

## Why these patches exist

Upstream TransFuser was trained and evaluated on **CARLA 0.9.10.1**.
This project runs the released ensemble on **CARLA 0.9.16** on a Windows /
RTX 5090 / Python 3.12 stack. Several deprecated CARLA APIs, missing
imports on modern Python, and a small number of inference-time tuning
constants needed adjustment for the agent to load and drive at all. Every
patch is explained at its site with a `PM-applied` / `Reverted` comment
referencing the empirical evidence (live log analysis) that motivated it.

No model weights or training-time code is altered — the released
checkpoints in `checkpoints/models_2022/` are loaded as-is.

---

## File-by-file change list

### `transfuser/team_code_transfuser/model.py`

- **`from point_pillar import PointPillarNet`** wrapped in `try/except`.
  PointPillar branch needs `torch_scatter`, which has no Py3.12 + cu128
  pre-built wheel. The released TransFuser ensemble uses
  `lidar_architecture=regnety_032`, so `PointPillarNet` is never
  instantiated and a missing import is harmless.

- **`from mmcv.cnn import bias_init_with_prob, normal_init`** replaced
  with try/except + 4-line fallback definitions. mmcv has no easy
  Py3.12 + cu128 build path; the helpers are tiny enough to inline.

- **`from mmcv.ops import batched_nms`** replaced with try/except +
  `torchvision.ops.batched_nms` adapter. NMS is only used by the
  detection branch (unused in waypoint-only inference).

- **`from mmcv.runner import force_fp32`** replaced with try/except +
  no-op decorator (we run fp32 inference anyway).

- **`from mmdet.core import multi_apply ...`** (six imports) replaced
  with try/except block + stub class hierarchy. Lets the
  detection-head class `LidarCenterNetHead` still be defined; its
  forward path is reached but try/excepted in `forward_ego` (next
  bullet).

- **`forward_ego(...)` detection-head call** wrapped in
  `try / except (NotImplementedError, AttributeError, ImportError)`,
  returning `rotated_bboxes = []`. The waypoint output `pred_wp` is
  already produced before this try, so waypoint-only inference works
  even when mmdet is absent.

- **`control_pid(...)` aim selection** rewritten:
  - Original: `aim = (waypoints[0] + waypoints[1]) / 2`
  - Patched : distance-based selection of the first waypoint whose
    `||wp||` ≥ a target lookahead, with lateral aim softening
    (`aim_y *= 0.7`) to prevent sidewalk-cutting on tight right turns.
    See the in-source comment for the lookahead value and the run-log
    evidence behind it.

### `transfuser/team_code_transfuser/submission_agent.py`

- **`np.object` → `object`** (single occurrence). NumPy 1.24+ removed
  the alias.

- **Safety / emergency-stop block** (around `self.use_lidar_safe_check`):
  - Original gated `emergency_stop` braking on `is_stuck == True`, so the
    agent only checked the safety box during creep mode. In live driving
    that let it plow through crossing cyclists.
  - Patched: gate removed, but a `SAFETY_BOX_MIN_POINTS = 30` threshold
    added so single stray points / own-bumper reflections don't trigger
    full-stop. Numeric value tuned against captured run logs.

- **Instrumentation `[DBG]` / `[EMG]` / `[FRM]` `print` blocks** added at
  the end of `run_step`. Emit one line every ~0.5 s of sim time with
  the values of `target_point`, `wp[0..3]`, `steer`, `brake`,
  `compass`, `safety_box` point bounds, and the raw next-waypoint /
  ego-pos delta. None of these affect control; they're purely
  diagnostic. Wrapping the print blocks in `if (self.step % N) == 0`
  guards against console flooding.

### `transfuser/team_code_transfuser/config.py`

- **`brake_ratio`** raised from `1.1` → `1.4`. Cruising routinely sits a
  hair above the model's predicted `desired_speed`, so `1.1` triggered
  a brake on ~30 % of frames mid-corner. `1.4` keeps the over-speed
  protection but removes the false-positives. (Pure inference-time
  loosening; training is unaffected.)

### `transfuser/team_code_transfuser/data.py`

- **`np.float` → `float`** (single occurrence). NumPy 1.24+ removed the
  alias.

### `transfuser/leaderboard/leaderboard/utils/route_manipulation.py`

- **`GlobalRoutePlannerDAO` import removed** and its constructor-style
  call rewritten as a direct `GlobalRoutePlanner(world.get_map(),
  hop_resolution)`. CARLA 0.9.13+ removed `GlobalRoutePlannerDAO`; the
  new `GlobalRoutePlanner` takes the map directly.

---

## Not modified, but worth knowing

- `team_code_transfuser/requirements.txt`: pinned to Py 3.7 / torch 1.12;
  ignored at runtime. See `environment.yml` for the Py 3.12 / torch 2.7 /
  cu128 stack that actually runs.
- `team_code_autopilot/`: unmodified. Used only as the source of
  training-data conventions referenced in this project's diagnoses.
- `leaderboard/`, `scenario_runner/`: unmodified except for the single
  file noted above.

If you want a clean diff against upstream, the easiest way is:

```bash
git clone https://github.com/autonomousvision/transfuser upstream
diff -ruN upstream transfuser/ \
  | grep -E '^diff' \
  | grep -v -E '/(__pycache__|\.git)/'
```
