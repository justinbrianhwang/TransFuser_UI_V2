"""CARLA 0.9.16 client wrapper for the TransFuser UI."""

from __future__ import annotations

import math
import random
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

try:
    import carla
except ImportError:
    _PYTHON_API = Path(__file__).resolve().parents[2] / "CARLA_0.9.16" / "PythonAPI"
    _CARLA_WHL = _PYTHON_API / "carla" / "dist" / "carla-0.9.16-cp312-cp312-win_amd64.whl"
    sys.path.insert(0, str(_PYTHON_API))
    if _CARLA_WHL.exists():
        sys.path.insert(0, str(_CARLA_WHL))
    import carla

from carla.command import DestroyActor, FutureActor, SetAutopilot, SpawnActor

try:
    from app.config import (
        CAM_FOV,
        CAM_FRONT_TF,
        CAM_H,
        CAM_LEFT_TF,
        CAM_RIGHT_TF,
        CAM_W,
        CARLA_HOST,
        CARLA_PORT,
        CARLA_TIMEOUT_S,
        CARLA_TM_PORT,
        CHASE_CAM_FOV,
        CHASE_CAM_H,
        CHASE_CAM_TF,
        CHASE_CAM_W,
        LIDAR_CHANNELS,
        LIDAR_LOWER_FOV,
        LIDAR_PPS,
        LIDAR_RANGE,
        LIDAR_ROT_HZ,
        LIDAR_TF,
        LIDAR_UPPER_FOV,
        NUM_PEDESTRIANS,
        NUM_VEHICLES,
        SIM_DT,
        TOWN,
    )
except ImportError:
    from config import (
        CAM_FOV,
        CAM_FRONT_TF,
        CAM_H,
        CAM_LEFT_TF,
        CAM_RIGHT_TF,
        CAM_W,
        CARLA_HOST,
        CARLA_PORT,
        CARLA_TIMEOUT_S,
        CARLA_TM_PORT,
        CHASE_CAM_FOV,
        CHASE_CAM_H,
        CHASE_CAM_TF,
        CHASE_CAM_W,
        LIDAR_CHANNELS,
        LIDAR_LOWER_FOV,
        LIDAR_PPS,
        LIDAR_RANGE,
        LIDAR_ROT_HZ,
        LIDAR_TF,
        LIDAR_UPPER_FOV,
        NUM_PEDESTRIANS,
        NUM_VEHICLES,
        SIM_DT,
        TOWN,
    )


_TRANSFUSER_KEYS = ("rgb_front", "rgb_left", "rgb_right", "lidar", "imu", "gps")
_WORLD_SETTING_ATTRS = (
    "synchronous_mode",
    "fixed_delta_seconds",
    "no_rendering_mode",
    "substepping",
    "max_substep_delta_time",
    "max_substeps",
    "max_culling_distance",
    "deterministic_ragdolls",
    "tile_stream_distance",
    "actor_active_distance",
    "spectator_as_ego",
)


class CarlaClient:
    """Owns a synchronous CARLA world, ego vehicle, sensors, and NPC traffic."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.client: carla.Client | None = None
        self.world: carla.World | None = None
        self.traffic_manager: Any | None = None
        self.ego: carla.Vehicle | None = None

        self._rng = random.Random(seed)
        self._settings_before_sync: dict[str, Any] | None = None
        self._sensor_lock = threading.Lock()
        self._latest_transfuser: dict[str, tuple[int, Any]] = {}
        self._latest_chase: tuple[int, np.ndarray] | None = None
        self._last_frame: int | None = None

        self._sensor_actors: list[carla.Sensor] = []
        self._chase_camera: carla.Sensor | None = None
        self._traffic_vehicle_ids: list[int] = []
        self._walker_ids: list[int] = []
        self._walker_controller_ids: list[int] = []

        # GPS reference for re-projecting ego world coord into leaderboard's
        # _location_to_gps frame (filled in by connect()).
        self._lat_ref: float | None = None
        self._lon_ref: float | None = None

    def connect(self) -> None:
        """Connect to CARLA, load the configured town, and enable synchronous mode."""
        self.client = carla.Client(CARLA_HOST, CARLA_PORT)
        self.client.set_timeout(CARLA_TIMEOUT_S)
        self.world = self.client.load_world(TOWN)
        self.traffic_manager = self.client.get_trafficmanager(CARLA_TM_PORT)
        self.traffic_manager.set_synchronous_mode(True)
        self.traffic_manager.set_random_device_seed(self.seed)
        self.traffic_manager.set_global_distance_to_leading_vehicle(2.5)

        settings = self.world.get_settings()
        self._settings_before_sync = self._capture_settings(settings)
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = SIM_DT
        # PhysX is unstable at 50ms steering deltas — tire lateral forces snap
        # and produce wrong-direction flicks at turn onset. Substep at 100 Hz
        # internally (CARLA-recommended pattern for sync mode).
        if hasattr(settings, "substepping"):
            settings.substepping = True
            settings.max_substep_delta_time = 0.01
            settings.max_substeps = 10
        self.world.apply_settings(settings)

        # Read the map's lat_ref / lon_ref from the OpenDrive header so we can
        # re-project the ego's actual world coord into the SAME frame that
        # leaderboard's _location_to_gps uses. The CARLA 0.9.16 GnssSensor's
        # raw measurement is in a DIFFERENT frame (verified via run5.log:
        # ego_world=(-48.6,+60.6) but GPS-projected=(+60.7,-48.6) — x/y swap +
        # different baseline). Bypassing the GnssSensor with this manual
        # projection keeps ego's reported GPS aligned with the route waypoints.
        self._lat_ref, self._lon_ref = self._read_latlon_ref(self.world)
        print(
            f"[info] map lat_ref={self._lat_ref:.4f} lon_ref={self._lon_ref:.4f}",
            flush=True,
        )

    def spawn_ego(self, blueprint_filter: str = "vehicle.lincoln.mkz_2017") -> carla.Vehicle:
        """Spawn one ego vehicle from the requested blueprint filter."""
        world = self._require_world()
        blueprint_library = world.get_blueprint_library()
        blueprints = list(blueprint_library.filter(blueprint_filter))
        if not blueprints:
            raise ValueError(f"No ego blueprint matches {blueprint_filter!r}")

        blueprint = blueprints[0]
        if blueprint.has_attribute("role_name"):
            blueprint.set_attribute("role_name", "hero")

        spawn_points = list(world.get_map().get_spawn_points())
        if not spawn_points:
            raise RuntimeError("CARLA map has no vehicle spawn points")
        self._rng.shuffle(spawn_points)

        # Pick a spawn point that sits on a normal right-hand-traffic driving
        # lane (positive lane_id). Some CARLA spawn points land on lane_id=-1
        # (oncoming / left lane), which breaks the global route planner: the
        # planner picks a path in lane +1 (the conventional driving lane), so
        # the very first RoadOption emitted is CHANGELANERIGHT (=6) — a
        # command the released TransFuser was barely trained on. Log evidence:
        # cmd=6 was emitted on 361/361 frames of a 3-minute run.
        carla_map = world.get_map()
        chosen_sp = None
        chosen_lane_id = None
        for sp in spawn_points:
            wp = carla_map.get_waypoint(
                sp.location, project_to_road=True, lane_type=carla.LaneType.Driving
            )
            if wp is None:
                continue
            if wp.lane_id > 0:                       # right-hand driving lane
                chosen_sp = sp
                chosen_lane_id = wp.lane_id
                break
        if chosen_sp is None:
            chosen_sp = spawn_points[0]
            wp = carla_map.get_waypoint(chosen_sp.location)
            chosen_lane_id = wp.lane_id if wp is not None else "?"
            print(
                f"[warn] no positive-lane spawn found; using spawn_points[0] "
                f"with lane_id={chosen_lane_id}",
                flush=True,
            )
        else:
            print(
                f"[info] ego spawned on lane_id={chosen_lane_id} (right-hand "
                f"driving lane)",
                flush=True,
            )

        self.ego = world.spawn_actor(blueprint, chosen_sp)
        return self.ego

    def attach_transfuser_sensors(self) -> None:
        """Attach the three RGB cameras, LiDAR, IMU, and GNSS sensors to the ego."""
        world = self._require_world()
        ego = self._require_ego()

        camera_specs = (
            ("rgb_front", CAM_FRONT_TF),
            ("rgb_left", CAM_LEFT_TF),
            ("rgb_right", CAM_RIGHT_TF),
        )
        for sensor_id, tf_values in camera_specs:
            camera = self._spawn_rgb_camera(
                world=world,
                attach_to=ego,
                transform=self._transform_from_tuple(tf_values),
                width=CAM_W,
                height=CAM_H,
                fov=CAM_FOV,
            )
            camera.listen(self._make_camera_callback(sensor_id))
            self._sensor_actors.append(camera)

        lidar_bp = world.get_blueprint_library().find("sensor.lidar.ray_cast")
        lidar_bp.set_attribute("channels", str(LIDAR_CHANNELS))
        lidar_bp.set_attribute("range", str(LIDAR_RANGE))
        lidar_bp.set_attribute("points_per_second", str(LIDAR_PPS))
        lidar_bp.set_attribute("rotation_frequency", str(LIDAR_ROT_HZ))
        lidar_bp.set_attribute("upper_fov", str(LIDAR_UPPER_FOV))
        lidar_bp.set_attribute("lower_fov", str(LIDAR_LOWER_FOV))
        lidar = world.spawn_actor(lidar_bp, self._transform_from_tuple(LIDAR_TF), attach_to=ego)
        lidar.listen(self._lidar_callback)
        self._sensor_actors.append(lidar)

        imu_bp = world.get_blueprint_library().find("sensor.other.imu")
        if imu_bp.has_attribute("sensor_tick"):
            imu_bp.set_attribute("sensor_tick", str(SIM_DT))
        imu = world.spawn_actor(imu_bp, carla.Transform(), attach_to=ego)
        imu.listen(self._imu_callback)
        self._sensor_actors.append(imu)

        gnss_bp = world.get_blueprint_library().find("sensor.other.gnss")
        gnss = world.spawn_actor(gnss_bp, carla.Transform(), attach_to=ego)
        gnss.listen(self._gnss_callback)
        self._sensor_actors.append(gnss)

    def attach_chase_camera(self) -> None:
        """Attach the UI-only chase RGB camera to the ego vehicle."""
        world = self._require_world()
        ego = self._require_ego()

        chase = self._spawn_rgb_camera(
            world=world,
            attach_to=ego,
            transform=self._transform_from_tuple(CHASE_CAM_TF),
            width=CHASE_CAM_W,
            height=CHASE_CAM_H,
            fov=CHASE_CAM_FOV,
        )
        chase.listen(self._chase_camera_callback)
        self._chase_camera = chase
        self._sensor_actors.append(chase)

    def spawn_traffic(self) -> None:
        """Spawn configured autopilot vehicles and AI pedestrians."""
        client = self._require_client()
        world = self._require_world()
        traffic_manager = self._require_traffic_manager()
        traffic_manager.set_synchronous_mode(True)
        traffic_manager.set_random_device_seed(self.seed)

        self._spawn_traffic_vehicles(client, world, traffic_manager)
        self._spawn_walkers(client, world)
        traffic_manager.global_percentage_speed_difference(30.0)

    def tick(self, *, wait_sensors: bool = True, sensor_timeout_s: float = 2.0) -> int:
        """Advance the synchronous world by one fixed step and return its frame.

        With wait_sensors=True (default) we busy-wait until every TransFuser
        sensor callback has delivered a sample tagged with the new frame. CARLA
        sensor callbacks fire on their own thread, so without this barrier
        ``latest_transfuser_input`` can hand the model a mixed pack of frame-N
        and frame-(N-1) measurements — that desync is what makes the controller
        oscillate even when every other piece of the pipeline is correct.
        """
        world = self._require_world()
        frame = int(world.tick())
        self._last_frame = frame
        if wait_sensors:
            self._wait_for_synced_sensors(frame, sensor_timeout_s)
        return frame

    def _wait_for_synced_sensors(self, frame: int, timeout_s: float) -> None:
        """Block until every TransFuser sensor has reported `frame`, or timeout."""
        import time
        deadline = time.monotonic() + timeout_s
        while True:
            with self._sensor_lock:
                synced = all(
                    key in self._latest_transfuser
                    and self._latest_transfuser[key][0] >= frame
                    for key in _TRANSFUSER_KEYS
                )
            if synced:
                return
            if time.monotonic() >= deadline:
                # Don't crash — just proceed; the next tick will catch up.
                return
            time.sleep(0.001)

    def latest_transfuser_input(self) -> dict[str, tuple[int, Any]] | None:
        """Return the latest TransFuser input dict, but ONLY if every sensor's
        latest sample is from the current world frame. Mixed-frame returns
        cause controller oscillation, so we return None until things align.
        """
        frame = self._last_frame
        with self._sensor_lock:
            if any(key not in self._latest_transfuser for key in _TRANSFUSER_KEYS):
                return None
            if frame is not None and any(
                self._latest_transfuser[key][0] < frame for key in _TRANSFUSER_KEYS
            ):
                # At least one sensor hasn't delivered the current frame yet.
                return None
            data = {key: self._latest_transfuser[key] for key in _TRANSFUSER_KEYS}

        if frame is None:
            frame = max(sample_frame for sample_frame, _ in data.values())
        data["speed"] = (frame, {"speed": self._ego_speed_mps()})
        return data

    def latest_chase_image(self) -> np.ndarray | None:
        """Return the latest UI chase-camera image as HxWx3 BGR, or None."""
        with self._sensor_lock:
            if self._latest_chase is None:
                return None
            return self._latest_chase[1]

    def actor_counts(self) -> tuple[int, int]:
        """Return current vehicle count excluding ego and pedestrian count."""
        world = self._require_world()
        vehicles = world.get_actors().filter("vehicle.*")
        walkers = world.get_actors().filter("walker.pedestrian.*")
        ego_id = self.ego.id if self.ego is not None else None
        vehicle_count = sum(1 for vehicle in vehicles if vehicle.id != ego_id)
        return vehicle_count, len(walkers)

    def ego_speed_kmh(self) -> float:
        """Return the ego vehicle speed in kilometers per hour."""
        return self._ego_speed_mps() * 3.6

    def apply_control(self, control: "carla.VehicleControl") -> None:
        """Apply a CARLA vehicle control command to the ego vehicle."""
        self._require_ego().apply_control(control)

    def cleanup(self) -> None:
        """Stop sensors, destroy owned actors, and return CARLA to async mode."""
        errors: list[BaseException] = []
        batch_errors: list[str] = []

        if self.traffic_manager is not None:
            try:
                self.traffic_manager.set_synchronous_mode(False)
            except Exception as exc:
                errors.append(exc)

        for sensor in reversed(self._sensor_actors):
            try:
                if self._actor_is_alive(sensor):
                    sensor.stop()
            except Exception as exc:
                errors.append(exc)

        if self.world is not None:
            try:
                controllers = self.world.get_actors(self._walker_controller_ids)
                for controller in controllers:
                    if self._actor_is_alive(controller):
                        controller.stop()
            except Exception as exc:
                errors.append(exc)

        destroy_ids = self._owned_actor_ids()
        if self.client is not None and destroy_ids:
            try:
                responses = self.client.apply_batch_sync(
                    [DestroyActor(actor_id) for actor_id in destroy_ids],
                    True,
                )
                batch_errors.extend(response.error for response in responses if response.error)
            except Exception as exc:
                errors.append(exc)

        if self.world is not None:
            try:
                settings = self.world.get_settings()
                if self._settings_before_sync is not None:
                    self._apply_captured_settings(settings, self._settings_before_sync)
                settings.synchronous_mode = False
                settings.fixed_delta_seconds = None
                self.world.apply_settings(settings)
            except Exception as exc:
                errors.append(exc)

        self._sensor_actors.clear()
        self._chase_camera = None
        self.ego = None
        self._traffic_vehicle_ids.clear()
        self._walker_ids.clear()
        self._walker_controller_ids.clear()
        with self._sensor_lock:
            self._latest_transfuser.clear()
            self._latest_chase = None
        self._last_frame = None

        if batch_errors:
            errors.append(RuntimeError("CARLA destroy batch failed: " + "; ".join(batch_errors)))
        if errors:
            messages = "; ".join(str(error) for error in errors)
            raise RuntimeError(f"CARLA cleanup failed: {messages}") from errors[0]

    def _spawn_traffic_vehicles(
        self,
        client: carla.Client,
        world: carla.World,
        traffic_manager: Any,
    ) -> None:
        blueprints = sorted(world.get_blueprint_library().filter("vehicle.*"), key=lambda bp: bp.id)
        if not blueprints:
            raise ValueError("No vehicle blueprints available for NPC traffic")

        spawn_points = list(world.get_map().get_spawn_points())
        self._rng.shuffle(spawn_points)
        spawn_points = self._filter_spawn_points_away_from_ego(spawn_points)

        batch = []
        for transform in spawn_points[:NUM_VEHICLES]:
            blueprint = self._rng.choice(blueprints)
            self._set_random_recommended_attribute(blueprint, "color")
            self._set_random_recommended_attribute(blueprint, "driver_id")
            if blueprint.has_attribute("role_name"):
                blueprint.set_attribute("role_name", "autopilot")
            batch.append(
                SpawnActor(blueprint, transform).then(
                    SetAutopilot(FutureActor, True, traffic_manager.get_port())
                )
            )

        if not batch:
            return

        responses = client.apply_batch_sync(batch, True)
        errors = []
        for response in responses:
            if response.error:
                errors.append(response.error)
            else:
                self._traffic_vehicle_ids.append(response.actor_id)
        if errors and not self._traffic_vehicle_ids:
            raise RuntimeError(
                f"CARLA vehicle spawn batch fully failed (0/{len(batch)}): "
                + "; ".join(errors)
            )
        if errors:
            print(
                f"[warn] {len(errors)}/{len(batch)} NPC vehicles failed to spawn "
                f"(usually pose collisions); kept {len(self._traffic_vehicle_ids)}",
                flush=True,
            )

    def _spawn_walkers(self, client: carla.Client, world: carla.World) -> None:
        walker_blueprints = list(world.get_blueprint_library().filter("walker.pedestrian.*"))
        if not walker_blueprints:
            raise ValueError("No pedestrian blueprints available for NPC traffic")

        world.set_pedestrians_seed(self.seed)
        world.set_pedestrians_cross_factor(0.0)

        walker_spawn_points = []
        walker_speeds: list[float] = []
        for _ in range(NUM_PEDESTRIANS):
            location = world.get_random_location_from_navigation()
            if location is None:
                continue
            walker_bp = self._rng.choice(walker_blueprints)
            if walker_bp.has_attribute("is_invincible"):
                walker_bp.set_attribute("is_invincible", "false")
            walker_speeds.append(self._walker_speed(walker_bp))
            walker_spawn_points.append((walker_bp, carla.Transform(location)))

        walker_batch = [SpawnActor(bp, transform) for bp, transform in walker_spawn_points]
        walker_responses = client.apply_batch_sync(walker_batch, True) if walker_batch else []
        walker_errors = []
        successful_walker_speeds = []
        for response, speed in zip(walker_responses, walker_speeds):
            if response.error:
                walker_errors.append(response.error)
            else:
                self._walker_ids.append(response.actor_id)
                successful_walker_speeds.append(speed)
        if walker_errors and not self._walker_ids:
            raise RuntimeError(
                f"CARLA pedestrian spawn batch fully failed (0/{len(walker_batch)}): "
                + "; ".join(walker_errors)
            )
        if walker_errors:
            print(
                f"[warn] {len(walker_errors)}/{len(walker_batch)} pedestrians failed "
                f"to spawn (pose collisions); kept {len(self._walker_ids)}",
                flush=True,
            )
        if not self._walker_ids:
            return

        controller_bp = world.get_blueprint_library().find("controller.ai.walker")
        controller_batch = [
            SpawnActor(controller_bp, carla.Transform(), walker_id)
            for walker_id in self._walker_ids
        ]
        controller_responses = client.apply_batch_sync(controller_batch, True)
        controller_errors = []
        for response in controller_responses:
            if response.error:
                controller_errors.append(response.error)
            else:
                self._walker_controller_ids.append(response.actor_id)
        if controller_errors and not self._walker_controller_ids:
            raise RuntimeError(
                f"CARLA walker-controller spawn batch fully failed (0/{len(controller_batch)}): "
                + "; ".join(controller_errors)
            )
        if controller_errors:
            print(
                f"[warn] {len(controller_errors)}/{len(controller_batch)} walker "
                f"controllers failed; kept {len(self._walker_controller_ids)}",
                flush=True,
            )

        self.tick()
        controllers = world.get_actors(self._walker_controller_ids)
        for controller, speed in zip(controllers, successful_walker_speeds):
            controller.start()
            target = world.get_random_location_from_navigation()
            if target is not None:
                controller.go_to_location(target)
            controller.set_max_speed(float(speed))

    def _spawn_rgb_camera(
        self,
        world: carla.World,
        attach_to: carla.Actor,
        transform: carla.Transform,
        width: int,
        height: int,
        fov: float,
    ) -> carla.Sensor:
        camera_bp = world.get_blueprint_library().find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(width))
        camera_bp.set_attribute("image_size_y", str(height))
        camera_bp.set_attribute("fov", str(fov))
        return world.spawn_actor(camera_bp, transform, attach_to=attach_to)

    def _make_camera_callback(self, sensor_id: str) -> Any:
        def _callback(image: carla.Image) -> None:
            array = np.frombuffer(image.raw_data, dtype=np.uint8)
            bgr = array.reshape((image.height, image.width, 4))[:, :, :3].copy()
            with self._sensor_lock:
                self._latest_transfuser[sensor_id] = (image.frame, bgr)

        return _callback

    def _chase_camera_callback(self, image: carla.Image) -> None:
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        bgr = array.reshape((image.height, image.width, 4))[:, :, :3].copy()
        with self._sensor_lock:
            self._latest_chase = (image.frame, bgr)

    def _lidar_callback(self, measurement: carla.LidarMeasurement) -> None:
        points = np.frombuffer(measurement.raw_data, dtype=np.float32).reshape((-1, 4)).copy()
        with self._sensor_lock:
            self._latest_transfuser["lidar"] = (measurement.frame, points)

    def _imu_callback(self, measurement: carla.IMUMeasurement) -> None:
        accel = measurement.accelerometer
        gyro = measurement.gyroscope
        # Reverted compass −π/2 fix: even after that fix made tp normal
        # (forward 51m / lateral 3.6m), the model still output backwards
        # waypoints. Means the OOD is in image/LiDAR distribution, not
        # in target_point. Don't double-touch compass.
        imu = [
            float(accel.x),
            float(accel.y),
            float(accel.z),
            float(gyro.x),
            float(gyro.y),
            float(measurement.compass),
        ]
        with self._sensor_lock:
            self._latest_transfuser["imu"] = (measurement.frame, imu)

    def _gnss_callback(self, measurement: carla.GnssMeasurement) -> None:
        # Bypass the CARLA 0.9.16 GnssSensor's raw measurement (which is in a
        # different coordinate frame than leaderboard's _location_to_gps used
        # at training time) and synthesize the GPS reading from ego's actual
        # world location using the SAME projection leaderboard uses for the
        # route. This is what keeps ego_gps and route_gps in the same frame.
        if self.ego is not None and self._lat_ref is not None:
            ego_loc = self.ego.get_location()
            lat, lon = self._world_xy_to_latlon(ego_loc.x, ego_loc.y)
            gps = [lat, lon, float(ego_loc.z)]
        else:
            gps = [
                float(measurement.latitude),
                float(measurement.longitude),
                float(getattr(measurement, "altitude", 0.0)),
            ]
        with self._sensor_lock:
            self._latest_transfuser["gps"] = (measurement.frame, gps)

    def _world_xy_to_latlon(self, world_x: float, world_y: float) -> tuple[float, float]:
        """Re-implementation of leaderboard.utils.route_manipulation._location_to_gps
        (Mercator projection with the map's lat_ref/lon_ref). Inputs are
        CARLA world coords (UE: x=east, y=south)."""
        EARTH_RADIUS = 6378137.0
        scale = math.cos(self._lat_ref * math.pi / 180.0)
        mx = scale * self._lon_ref * math.pi * EARTH_RADIUS / 180.0
        my = scale * EARTH_RADIUS * math.log(math.tan((90.0 + self._lat_ref) * math.pi / 360.0))
        mx += world_x
        my -= world_y
        lon = mx * 180.0 / (math.pi * EARTH_RADIUS * scale)
        lat = 360.0 * math.atan(math.exp(my / (EARTH_RADIUS * scale))) / math.pi - 90.0
        return lat, lon

    def _read_latlon_ref(self, world: carla.World) -> tuple[float, float]:
        """Extract lat_ref / lon_ref from the loaded map's OpenDrive header.
        Mirrors leaderboard.utils.route_manipulation._get_latlon_ref so the
        ego-side GPS reprojection uses identical reference values."""
        import xml.etree.ElementTree as ET
        lat_ref, lon_ref = 42.0, 2.0  # leaderboard defaults if unset
        try:
            xodr = world.get_map().to_opendrive()
            tree = ET.fromstring(xodr)
            for opendrive in tree.iter():
                if opendrive.tag.endswith('header'):
                    for georef in opendrive:
                        if georef.tag.endswith('geoReference') and georef.text:
                            for item in georef.text.split():
                                if '+lat_0' in item:
                                    lat_ref = float(item.split('=')[1])
                                elif '+lon_0' in item:
                                    lon_ref = float(item.split('=')[1])
        except Exception as exc:
            print(f"[warn] could not parse map geoReference; using leaderboard defaults: {exc!r}", flush=True)
        return lat_ref, lon_ref

    def _ego_speed_mps(self) -> float:
        ego = self._require_ego()
        velocity = ego.get_velocity()
        return math.sqrt(velocity.x * velocity.x + velocity.y * velocity.y + velocity.z * velocity.z)

    def _filter_spawn_points_away_from_ego(
        self,
        spawn_points: list[carla.Transform],
    ) -> list[carla.Transform]:
        if self.ego is None:
            return spawn_points
        ego_location = self.ego.get_location()
        return [
            transform
            for transform in spawn_points
            if transform.location.distance(ego_location) > 8.0
        ]

    def _owned_actor_ids(self) -> list[int]:
        ids: list[int] = []
        ids.extend(actor.id for actor in self._sensor_actors if actor is not None)
        ids.extend(self._walker_controller_ids)
        ids.extend(self._walker_ids)
        ids.extend(self._traffic_vehicle_ids)
        if self.ego is not None:
            ids.append(self.ego.id)
        return list(dict.fromkeys(ids))

    def _require_client(self) -> carla.Client:
        if self.client is None:
            raise RuntimeError("connect() must be called before using the CARLA client")
        return self.client

    def _require_world(self) -> carla.World:
        if self.world is None:
            raise RuntimeError("connect() must be called before using the CARLA world")
        return self.world

    def _require_traffic_manager(self) -> Any:
        if self.traffic_manager is None:
            raise RuntimeError("connect() must be called before using the traffic manager")
        return self.traffic_manager

    def _require_ego(self) -> carla.Vehicle:
        if self.ego is None:
            raise RuntimeError("spawn_ego() must be called before using the ego vehicle")
        return self.ego

    def _set_random_recommended_attribute(self, blueprint: carla.ActorBlueprint, name: str) -> None:
        if not blueprint.has_attribute(name):
            return
        values = list(blueprint.get_attribute(name).recommended_values)
        if values:
            blueprint.set_attribute(name, self._rng.choice(values))

    def _walker_speed(self, blueprint: carla.ActorBlueprint) -> float:
        if not blueprint.has_attribute("speed"):
            return 0.0
        values = list(blueprint.get_attribute("speed").recommended_values)
        if len(values) > 1:
            return float(values[1])
        if values:
            return float(values[0])
        return 0.0

    @staticmethod
    def _transform_from_tuple(values: tuple[float, float, float, float, float, float]) -> carla.Transform:
        x, y, z, roll, pitch, yaw = values
        return carla.Transform(
            carla.Location(x=float(x), y=float(y), z=float(z)),
            carla.Rotation(roll=float(roll), pitch=float(pitch), yaw=float(yaw)),
        )

    @staticmethod
    def _capture_settings(settings: carla.WorldSettings) -> dict[str, Any]:
        return {
            attr: getattr(settings, attr)
            for attr in _WORLD_SETTING_ATTRS
            if hasattr(settings, attr)
        }

    @staticmethod
    def _apply_captured_settings(
        settings: carla.WorldSettings,
        captured: dict[str, Any],
    ) -> None:
        for attr, value in captured.items():
            if hasattr(settings, attr):
                setattr(settings, attr, value)

    @staticmethod
    def _actor_is_alive(actor: carla.Actor) -> bool:
        return bool(getattr(actor, "is_alive", True))


if __name__ == "__main__":
    carla_client = CarlaClient()
    try:
        carla_client.connect()
        carla_client.spawn_ego()
        carla_client.attach_transfuser_sensors()
        frame = None
        for _ in range(50):
            frame = carla_client.tick()

        latest = carla_client.latest_transfuser_input()
        print(f"last_frame: {frame}")
        if latest is None:
            print("latest_transfuser_input: None")
        else:
            print(f"latest_transfuser_input keys: {list(latest.keys())}")
            for key, (sample_frame, value) in latest.items():
                if isinstance(value, np.ndarray):
                    print(f"{key}: frame={sample_frame}, shape={value.shape}, dtype={value.dtype}")
                else:
                    print(f"{key}: frame={sample_frame}, value={value}")
    finally:
        carla_client.cleanup()
