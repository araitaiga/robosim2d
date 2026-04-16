"""robosim2d: 軽量2Dロボットシミュレーター"""

from pathlib import Path

from robosim2d.config.loader import load, load_robot, load_world
from robosim2d.core import (
    AckermannKinematics,
    CircleObstacle,
    DiffDriveKinematics,
    DynamicObstacle,
    Kinematics,
    Lidar2D,
    LinestringObstacle,
    ObstacleBase,
    RectangleObstacle,
    Robot,
    RobotState,
    SimulationRecord,
    SimulationStep,
    Simulator,
    World,
    create_obstacle,
)

__version__ = "0.1.0"


def make(
    robot_file: str | Path,
    world_file: str | Path,
    *,
    dt: float = 0.1,
    collision_mode: str = "stop",
) -> Simulator:
    """YAMLファイルからSimulatorを生成するファクトリ関数

    Args:
        robot_file: robot.yamlのパス
        world_file: world.yamlのパス
        dt: 時間刻み [s]
        collision_mode: 衝突モード ('stop')

    Returns:
        Simulatorインスタンス
    """
    return load(robot_file, world_file, dt=dt, collision_mode=collision_mode)


# 可視化モジュール（matplotlib必須）
try:
    from robosim2d.viz import RealtimeVisualizer

    HAS_VIZ = True
except ImportError:
    HAS_VIZ = False

__all__ = [
    # Factory
    "make",
    "load",
    "load_robot",
    "load_world",
    # Kinematics
    "Kinematics",
    "DiffDriveKinematics",
    "AckermannKinematics",
    # Core
    "Lidar2D",
    "ObstacleBase",
    "RectangleObstacle",
    "CircleObstacle",
    "LinestringObstacle",
    "DynamicObstacle",
    "create_obstacle",
    "Robot",
    "RobotState",
    "World",
    "Simulator",
    "SimulationStep",
    "SimulationRecord",
    # Viz
    "RealtimeVisualizer",
]
