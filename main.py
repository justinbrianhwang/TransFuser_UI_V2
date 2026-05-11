"""Entry point: drives TransFuser on CARLA and renders the live UI.

Usage:
    python main.py --ckpt-dir <path-to-pth-folder>
    python main.py                            # no model -> BasicAgent autopilot
"""
from __future__ import annotations

import argparse
import logging
import random
import sys
import time
from typing import Any

import pygame

from app.config import (
    CARLA_HOST, CARLA_PORT, TOWN, SIM_DT, FPS_CAP,
    LEFT_RECT, CENTER_RECT, RIGHT_TOP_RECT, RIGHT_BOT_RECT,
)
from app.carla_client import CarlaClient
from app.ui.window import MainWindow
from app.ui.panels.left import LeftPanel
from app.ui.panels.center import CenterPanel
from app.ui.panels.lidar import LidarPanel
from app.ui.panels.front_rgb import FrontRgbPanel

log = logging.getLogger("transfuser_ui")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="TransFuser × CARLA live UI")
    p.add_argument("--host", default=CARLA_HOST)
    p.add_argument("--port", type=int, default=CARLA_PORT)
    p.add_argument("--town", default=TOWN)
    p.add_argument(
        "--ckpt-dir",
        default=None,
        help="directory containing TransFuser .pth checkpoint(s); "
             "if omitted the ego is driven by CARLA's BasicAgent.",
    )
    p.add_argument("--no-traffic", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Global plan helpers
# ---------------------------------------------------------------------------
def _pick_destination(world: Any, ego: Any, min_dist: float = 80.0,
                       max_dist: float = 400.0) -> Any:
    """Pick a destination that lies IN FRONT OF the ego (forward dot > 0).

    Picking by raw distance only is bad: if the farthest spawn point is behind
    the ego, GlobalRoutePlanner returns a U-turn / detour and the model tries
    to drive in reverse from frame one. We score candidates by forward-distance
    along the ego's heading and pick the best.
    """
    ego_tf = ego.get_transform()
    ego_loc = ego_tf.location
    fwd = ego_tf.get_forward_vector()
    candidates: list[tuple[float, Any]] = []
    for sp in world.get_map().get_spawn_points():
        dx = sp.location.x - ego_loc.x
        dy = sp.location.y - ego_loc.y
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < min_dist or dist > max_dist:
            continue
        fwd_proj = dx * fwd.x + dy * fwd.y      # how far ahead along ego heading
        if fwd_proj <= 0:                        # spawn is behind ego — skip
            continue
        candidates.append((fwd_proj, sp.location))
    if candidates:
        candidates.sort(key=lambda c: c[0], reverse=True)
        return candidates[0][1]
    # Last resort: still try to avoid backward goals, but accept the smallest
    # backward projection if absolutely nothing forward exists.
    spawn_points = list(world.get_map().get_spawn_points())
    spawn_points.sort(key=lambda sp: sp.location.distance(ego_loc), reverse=True)
    return spawn_points[0].location


def _ensure_transfuser_paths_on_syspath() -> None:
    """Make leaderboard / scenario_runner / team_code_transfuser importable.

    Normally TransFuserInference.__init__ does this, but build_global_plan
    runs BEFORE we instantiate the inference wrapper, so we have to set up
    the same paths here too.
    """
    from app.config import LEADERBOARD_DIR, SCENARIO_RUNNER_DIR, TRANSFUSER_SRC_DIR
    for p in (TRANSFUSER_SRC_DIR, LEADERBOARD_DIR, SCENARIO_RUNNER_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)


def build_global_plan(world: Any, ego: Any) -> tuple[list, list, Any]:
    """Plan a route from ego's current location to a far spawn point.

    Returns (gps_plan, world_plan, end_location) in exactly the format
    AutonomousAgent.set_global_plan expects. Uses leaderboard's own
    interpolate_trajectory so the lat/lon values are computed with the same
    Mercator projection + map lat_ref/lon_ref that CARLA's GnssSensor uses.
    Hand-rolling this with transform_to_geolocation gives a different origin
    and immediately confuses the route planner (=> ego U-turns at start).
    """
    _ensure_transfuser_paths_on_syspath()
    from leaderboard.utils.route_manipulation import interpolate_trajectory
    from agents.navigation.local_planner import RoadOption

    start = ego.get_location()
    end = _pick_destination(world, ego)
    # hop_resolution=1.0 matches leaderboard's default (route_manipulation.py:133).
    gps_plan, world_route = interpolate_trajectory(
        world, [start, end], hop_resolution=1.0
    )

    # FORCE every RoadOption to LANEFOLLOW (=4). Evidence from three
    # instrumented runs: CARLA 0.9.16's GlobalRoutePlanner emits
    # CHANGELANERIGHT (=6) for 100% of waypoints (361/361, 236/236, 102/102).
    # The released TransFuser ensemble was trained almost exclusively on
    # LANEFOLLOW + LEFT/RIGHT/STRAIGHT at junctions, with essentially no
    # CHANGELANE examples. Feeding cmd=6 every frame is out-of-distribution
    # and the model responds with backwards waypoints (-> desired_speed≈0
    # -> PID brake every tick). Overriding the command to LANEFOLLOW
    # returns the model to its trained input distribution.
    lf = RoadOption.LANEFOLLOW
    gps_plan = [(pos, lf) for (pos, _opt) in gps_plan]
    world_route = [(transform, lf) for (transform, _opt) in world_route]

    log.info(
        "global plan: %d waypoints, start=(%.1f, %.1f), end=(%.1f, %.1f) "
        "(all RoadOption forced to LANEFOLLOW)",
        len(world_route), start.x, start.y, end.x, end.y,
    )
    return gps_plan, world_route, end


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    random.seed(args.seed)

    has_model = args.ckpt_dir is not None
    print(
        "\n=== TransFuser × CARLA Live UI ===\n"
        f"  host        : {args.host}:{args.port}\n"
        f"  town        : {args.town}\n"
        f"  model ckpt  : {args.ckpt_dir or '(none — BasicAgent fallback)'}\n"
        f"  npc traffic : {'off' if args.no_traffic else 'on'}\n"
        f"  seed        : {args.seed}\n"
        "===================================\n"
    )

    client = CarlaClient(seed=args.seed)
    inf = None
    basic = None
    window = None
    try:
        log.info("connecting to CARLA…")
        client.connect()
        log.info("spawning ego")
        client.spawn_ego()
        log.info("attaching TransFuser sensor rig")
        client.attach_transfuser_sensors()
        log.info("attaching chase camera")
        client.attach_chase_camera()
        if not args.no_traffic:
            log.info("spawning traffic")
            client.spawn_traffic()

        gps_plan, world_plan, end_loc = build_global_plan(client.world, client.ego)

        if has_model:
            from app.inference import TransFuserInference
            log.info("loading TransFuser ensemble from %s", args.ckpt_dir)
            inf = TransFuserInference(args.ckpt_dir)
            inf.set_global_plan(gps_plan, world_plan)
        else:
            from agents.navigation.basic_agent import BasicAgent
            log.info("using BasicAgent autopilot fallback")
            basic = BasicAgent(client.ego)
            basic.set_destination(end_loc)

        log.info("opening UI window")
        window = MainWindow()
        panels = {
            "left":   LeftPanel(window.panel_surface(LEFT_RECT)),
            "center": CenterPanel(window.panel_surface(CENTER_RECT)),
            "lidar":  LidarPanel(window.panel_surface(RIGHT_TOP_RECT)),
            "front":  FrontRgbPanel(window.panel_surface(RIGHT_BOT_RECT)),
        }
        clock = pygame.time.Clock()
        last_rgb_arrival = 0.0

        log.info("entering main loop")
        running = True
        # Prime the simulation with one tick so the first iteration has
        # synced sensors to read. This matches leaderboard's scenario_manager
        # ordering: read sensors -> infer -> apply_control -> world.tick().
        # Doing apply_control AFTER world.tick (the naive ordering) introduces
        # a one-tick (50ms) latency the model wasn't trained on.
        frame = client.tick()
        while running and window.pump_events():
            timestamp = frame * SIM_DT
            tf_in = client.latest_transfuser_input()

            # === Auto-reroute when ego reaches the current destination ===
            # Without this, RoutePlanner.is_last fires once the route deque
            # drops below 2 waypoints, the model then outputs near-zero
            # waypoints (stops the ego), and the simulation effectively ends.
            # Re-plan a fresh forward destination so driving continues indef-
            # initely.
            if (frame % 100) == 0 and client.ego is not None:
                ego_loc = client.ego.get_location()
                if ego_loc.distance(end_loc) < 30.0:
                    try:
                        log.info("destination reached — rerouting")
                        new_gps_plan, new_world_plan, new_end = build_global_plan(
                            client.world, client.ego
                        )
                        if inf is not None:
                            inf.set_global_plan(new_gps_plan, new_world_plan)
                            # The HybridAgent's RoutePlanner has its own deque
                            # that doesn't auto-refresh — repopulate it and
                            # clear is_last so the agent treats the new route
                            # as active again.
                            try:
                                rp = inf.agent._route_planner
                                rp.set_route(new_gps_plan, True)
                                rp.is_last = False
                            except Exception:
                                pass
                        elif basic is not None:
                            basic.set_destination(new_end)
                        end_loc = new_end
                    except Exception as exc:
                        log.warning("reroute failed: %r", exc)

            # === ENV ground-truth logging (every ~0.5s) ===
            # Emits the actual CARLA traffic-light state and distance for
            # the lane the ego is on. Compare against the model's brake
            # decisions in submission_agent's [DBG] lines: if 'brk=PID' or
            # 'brk=EMG' fires while tl=GREEN or tl=NONE, that's a clear
            # false-positive brake.
            if (frame % 10) == 0 and client.ego is not None:
                try:
                    tl = client.ego.get_traffic_light()
                    if tl is not None:
                        tl_state = str(tl.get_state()).split('.')[-1]
                        tl_dist = client.ego.get_location().distance(tl.get_location())
                        tl_line = f"tl={tl_state} dist={tl_dist:5.1f}m"
                    else:
                        tl_line = "tl=NONE"
                    ego_tf = client.ego.get_transform()
                    # GPS sensor reading vs world coord — for frame-mismatch
                    # verification. If GPS sensor and world don't agree on
                    # which way is north, all downstream math is wrong.
                    tf_in_now = client.latest_transfuser_input()
                    if tf_in_now is not None and 'gps' in tf_in_now:
                        lat, lon = float(tf_in_now['gps'][1][0]), float(tf_in_now['gps'][1][1])
                        gps_str = f"gps_sensor=(lat={lat:+.6f},lon={lon:+.6f})"
                    else:
                        gps_str = "gps_sensor=?"
                    print(
                        f"[ENV f={frame:5d} t={timestamp:6.1f}s] "
                        f"{tl_line} "
                        f"ego_yaw={ego_tf.rotation.yaw:+6.1f}° "
                        f"ego_xy=({ego_tf.location.x:+7.1f},{ego_tf.location.y:+7.1f}) "
                        f"{gps_str}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[ENV f={frame:5d}] err={exc!r}", flush=True)

            if inf is not None and tf_in is not None:
                ctrl = inf.step(tf_in, timestamp)
                client.apply_control(ctrl["raw"])
                control_dict = {
                    "throttle": ctrl["throttle"],
                    "brake":    ctrl["brake"],
                    "steer":    ctrl["steer"],
                }
            elif basic is not None:
                vc = basic.run_step()
                client.apply_control(vc)
                control_dict = {
                    "throttle": vc.throttle,
                    "brake":    vc.brake,
                    "steer":    vc.steer,
                }
            else:
                # Model requested but sensors not ready yet — hold still.
                import carla
                client.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
                control_dict = {"throttle": 0.0, "brake": 1.0, "steer": 0.0}

            nv, npd = client.actor_counts()
            now = time.monotonic()
            if tf_in is not None and "rgb_front" in tf_in:
                last_rgb_arrival = now

            state: dict[str, Any] = {
                "control":         control_dict,
                "speed_kmh":       client.ego_speed_kmh(),
                "speed_limit":     None,
                "num_vehicles":    nv,
                "num_pedestrians": npd,
                "chase_image":     client.latest_chase_image(),
                "rgb_front":       tf_in["rgb_front"][1] if tf_in else None,
                "rgb_front_age_s": now - last_rgb_arrival if tf_in else 999.0,
                "lidar":           tf_in["lidar"][1] if tf_in else None,
            }

            window.clear_panels()
            for p in panels.values():
                p.render(state)
            window.blit_status_bar(
                f"t={timestamp:6.1f}s  frame={frame}  v={nv}  p={npd}",
                clock.get_fps(),
            )
            window.flip()
            clock.tick(FPS_CAP)

            # Advance the world AFTER apply_control so the control we just
            # computed is what physics steps on. This is the second half of
            # the leaderboard ordering (apply -> tick).
            frame = client.tick()

    except KeyboardInterrupt:
        log.info("interrupted by user")
    except Exception:
        log.exception("fatal error in main loop")
        return 1
    finally:
        log.info("cleaning up")
        try:
            client.cleanup()
        except Exception:
            log.exception("error during CarlaClient.cleanup")
        if window is not None:
            try:
                window.quit()
            except Exception:
                log.exception("error during MainWindow.quit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
