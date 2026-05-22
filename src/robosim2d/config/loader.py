"""YAML設定ファイルの読み込み"""

from pathlib import Path

import numpy as np
import yaml

from robosim2d.core.kinematics import (
    AckermannKinematics,
    DiffDriveKinematics,
    Kinematics,
)
from robosim2d.core.lidar import Lidar2D
from robosim2d.core.obstacle import DynamicObstacle, create_obstacle
from robosim2d.core.robot import Robot
from robosim2d.core.simulator import Simulator
from robosim2d.core.world import World


def load_robot(filepath: str | Path) -> Robot:
    """robot.yamlからRobotインスタンスを生成

    Args:
        filepath: robot.yamlのパス

    Returns:
        Robotインスタンス
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # 運動学モデル
    kin_data = data["kinematics"]
    kinematics = _create_kinematics(kin_data, data.get("shape", {}))

    # 形状
    shape_data = data.get("shape", {"name": "circle", "radius": 0.5})
    shape_name = shape_data["name"]
    shape_params = {k: v for k, v in shape_data.items() if k != "name"}

    # 状態
    state = np.array(data.get("state", [0.0, 0.0, 0.0]), dtype=float)

    # 制御最大値
    vel_max = np.array(data.get("vel_max", [1.0, 1.0]), dtype=float)

    # センサー
    sensors = []
    for sensor_data in data.get("sensors", []):
        if sensor_data.get("type") == "lidar2d":
            sensors.append(Lidar2D(
                num_rays=sensor_data.get("number", 1081),
                max_range=sensor_data.get("range_max", 30.0),
                min_range=sensor_data.get("range_min", 0.1),
                fov=sensor_data.get("angle_range", 2 * np.pi),
            ))

    return Robot(
        kinematics=kinematics,
        state=state,
        vel_max=vel_max,
        shape_name=shape_name,
        shape_params=shape_params,
        sensors=sensors,
    )


def load_world(filepath: str | Path) -> World:
    """world.yamlからWorldインスタンスを生成

    Args:
        filepath: world.yamlのパス

    Returns:
        Worldインスタンス
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # ワールドサイズ
    world_data = data.get("world", {})
    world = World(
        width=world_data.get("width", 100.0),
        height=world_data.get("height", 100.0),
    )

    # 静的障害物
    for obs_data in data.get("obstacle", []):
        shape = obs_data["shape"]
        state = obs_data.get("state", [0.0, 0.0, 0.0])
        obstacle = create_obstacle(shape, state)
        world.add_obstacle(obstacle)

    # 動的障害物
    for dyn_data in data.get("dynamic_obstacle", []):
        shape = dyn_data["shape"]
        state = dyn_data.get("state", [0.0, 0.0, 0.0])
        obstacle = create_obstacle(shape, state)

        velocity = dyn_data.get("velocity", {})
        bounds = dyn_data.get("bounds", {})

        dyn_obs = DynamicObstacle(
            obstacle=obstacle,
            vx=velocity.get("vx", 0.0),
            vy=velocity.get("vy", 0.0),
            x_min=bounds.get("x_min"),
            x_max=bounds.get("x_max"),
            y_min=bounds.get("y_min"),
            y_max=bounds.get("y_max"),
        )
        world.add_dynamic_obstacle(dyn_obs)

    return world


def load(
    robot_file: str | Path,
    world_file: str | Path,
    *,
    dt: float = 0.1,
    collision_mode: str = "stop",
) -> Simulator:
    """robot.yaml + world.yamlからSimulatorを生成

    Args:
        robot_file: robot.yamlのパス
        world_file: world.yamlのパス
        dt: 時間刻み [s]
        collision_mode: 衝突モード ('stop')

    Returns:
        Simulatorインスタンス
    """
    robot = load_robot(robot_file)
    world = load_world(world_file)
    return Simulator(
        world=world,
        robot=robot,
        dt=dt,
        collision_mode=collision_mode,
    )


def _create_kinematics(kin_data: dict, shape_data: dict) -> Kinematics:
    """運動学モデルを生成"""
    name = kin_data["name"]
    if name == "diff":
        return DiffDriveKinematics()
    elif name == "acker":
        wheelbase = shape_data.get("wheelbase", 2.5)
        return AckermannKinematics(wheelbase=wheelbase)
    else:
        raise ValueError(f"Unsupported kinematics model: {name}")
