from __future__ import annotations

import importlib
import inspect
import os
import pprint
import sys
from types import ModuleType
from typing import Any


# Pull defaults from app.config so the locations move with the project.
from app.config import (
    TRANSFUSER_SRC_DIR as DEFAULT_TRANSFUSER_SRC,
    LEADERBOARD_DIR as DEFAULT_LEADERBOARD_ROOT,
    SCENARIO_RUNNER_DIR as DEFAULT_SCENARIO_RUNNER_ROOT,
)


def _path_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.normpath(path)))


def _same_path(left: str | os.PathLike[str], right: str | os.PathLike[str]) -> bool:
    return _path_key(os.fspath(left)) == _path_key(os.fspath(right))


def _insert_sys_paths(paths: list[str]) -> None:
    existing = {_path_key(path) for path in sys.path if path}
    normalized_paths = [os.path.abspath(os.path.normpath(path)) for path in paths]

    for path in reversed(normalized_paths):
        key = _path_key(path)
        if key in existing:
            continue
        sys.path.insert(0, path)
        existing.add(key)


def _module_is_under(module: ModuleType, root: str) -> bool:
    module_file = getattr(module, "__file__", None)
    if not module_file:
        return False

    try:
        common = os.path.commonpath([_path_key(module_file), _path_key(root)])
    except ValueError:
        return False
    return common == _path_key(root)


def _drop_conflicting_transfuser_modules(transfuser_src: str) -> None:
    # submission_agent imports these as top-level modules, so make sure an app
    # module with the same short name cannot be reused from sys.modules.
    for module_name in ("submission_agent", "config", "model", "data"):
        module = sys.modules.get(module_name)
        if module is not None and not _module_is_under(module, transfuser_src):
            sys.modules.pop(module_name, None)


def _load_hybrid_agent(transfuser_src: str) -> type[Any]:
    _drop_conflicting_transfuser_modules(transfuser_src)
    module = importlib.import_module("submission_agent")
    return getattr(module, "HybridAgent")


def _path_parameter(signature: inspect.Signature) -> inspect.Parameter | None:
    for parameter in signature.parameters.values():
        if parameter.name not in {"path_to_conf_file", "path", "config_path", "ckpt_dir"}:
            continue
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return parameter
    return None


def _can_bind(signature: inspect.Signature, *args: Any, **kwargs: Any) -> bool:
    try:
        signature.bind(*args, **kwargs)
    except TypeError:
        return False
    return True


def _construct_hybrid_agent(hybrid_agent_cls: type[Any], ckpt_dir: str) -> tuple[Any, bool]:
    signature = inspect.signature(hybrid_agent_cls)

    path_parameter = _path_parameter(signature)
    if path_parameter is not None:
        if path_parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            return hybrid_agent_cls(ckpt_dir), True
        return hybrid_agent_cls(**{path_parameter.name: ckpt_dir}), True

    carla_kwargs = {"carla_host": None, "carla_port": None, "debug": False}
    if _can_bind(signature, **carla_kwargs):
        return hybrid_agent_cls(**carla_kwargs), False

    # Last-resort fallbacks keep the wrapper tolerant of minor constructor drift.
    try:
        return hybrid_agent_cls(ckpt_dir), True
    except TypeError:
        return hybrid_agent_cls(**carla_kwargs), False


def _setup_done(agent: Any, ckpt_dir: str, constructor_loaded_config: bool) -> bool:
    config_path = getattr(agent, "config_path", None)
    if config_path is not None:
        return _same_path(os.fspath(config_path), ckpt_dir)
    return constructor_loaded_config


class TransFuserInference:
    def __init__(
        self,
        ckpt_dir: str,
        *,
        leaderboard_root: str | None = None,
        transfuser_src: str | None = None,
        scenario_runner_root: str | None = None,
    ) -> None:
        """
        ckpt_dir: directory containing one or more *.pth checkpoints, loaded as
        an ensemble by HybridAgent.
        """
        self.ckpt_dir = os.path.abspath(os.path.normpath(ckpt_dir))
        self.transfuser_src = os.path.abspath(
            os.path.normpath(transfuser_src or DEFAULT_TRANSFUSER_SRC)
        )
        self.leaderboard_root = os.path.abspath(
            os.path.normpath(leaderboard_root or DEFAULT_LEADERBOARD_ROOT)
        )
        self.scenario_runner_root = os.path.abspath(
            os.path.normpath(scenario_runner_root or DEFAULT_SCENARIO_RUNNER_ROOT)
        )

        _insert_sys_paths(
            [
                self.transfuser_src,
                self.leaderboard_root,
                self.scenario_runner_root,
            ]
        )

        hybrid_agent_cls = _load_hybrid_agent(self.transfuser_src)
        agent, constructor_loaded_config = _construct_hybrid_agent(
            hybrid_agent_cls, self.ckpt_dir
        )

        if not _setup_done(agent, self.ckpt_dir, constructor_loaded_config):
            setup = getattr(agent, "setup", None)
            if not callable(setup):
                raise AttributeError("HybridAgent does not expose a callable setup().")
            setup(self.ckpt_dir)

        self.agent = agent

    def set_global_plan(self, global_plan_gps: Any, global_plan_world: Any) -> Any:
        """
        Forward both required global plan forms to AutonomousAgent.set_global_plan.

        global_plan_gps: list of (gnss_dict, RoadOption) tuples.
        global_plan_world: list of (carla.Location, RoadOption) tuples.
        """
        set_global_plan = getattr(self.agent, "set_global_plan", None)
        if not callable(set_global_plan):
            raise AttributeError("HybridAgent does not expose set_global_plan().")
        return set_global_plan(global_plan_gps, global_plan_world)

    def step(self, transfuser_input: dict[str, Any], timestamp: float) -> dict[str, Any]:
        """
        transfuser_input: same dict produced by CarlaClient.latest_transfuser_input().
        Expected keys are rgb_front, rgb_left, rgb_right, lidar, imu, gps, speed.
        Each value is (frame_int, np.ndarray or list).
        """
        run_step = getattr(self.agent, "run_step", None)
        if not callable(run_step):
            raise AttributeError("HybridAgent does not expose run_step().")

        control = run_step(transfuser_input, timestamp)
        return {
            "throttle": float(getattr(control, "throttle", 0.0)),
            "brake": float(getattr(control, "brake", 0.0)),
            "steer": float(getattr(control, "steer", 0.0)),
            "raw": control,
        }


if __name__ == "__main__":
    ckpt_dir = os.environ.get("TRANSFUSER_CKPT_DIR")
    if not ckpt_dir:
        print("TRANSFUSER_CKPT_DIR is not set; skipping TransFuserInference startup.")
    else:
        wrapper = TransFuserInference(ckpt_dir)
        agent = wrapper.agent
        sensors = getattr(agent, "sensors", None)
        sensor_list = sensors() if callable(sensors) else None
        print(f"agent_class={agent.__class__.__module__}.{agent.__class__.__name__}")
        print("sensors=")
        pprint.pp(sensor_list)
