"""シミュレーター統合テスト"""

from pathlib import Path

import numpy as np
import pytest

from robosim2d.core.kinematics import AckermannKinematics, DiffDriveKinematics
from robosim2d.core.lidar import Lidar2D
from robosim2d.core.obstacle import RectangleObstacle
from robosim2d.core.robot import Robot
from robosim2d.core.simulator import Simulator
from robosim2d.core.world import World


EXAMPLES_DIR = Path(__file__).parent.parent / "examples"


class TestSimulator:
    def _make_sim(self) -> Simulator:
        world = World(width=20.0, height=20.0)
        world.add_obstacle(
            RectangleObstacle(x=15.0, y=10.0, length=4.0, width=4.0)
        )
        robot = Robot(
            kinematics=DiffDriveKinematics(),
            state=np.array([5.0, 10.0, 0.0]),
            vel_max=np.array([3.0, 1.5]),
            shape_name="circle",
            shape_params={"radius": 0.5},
            sensors=[Lidar2D(num_rays=100, max_range=20.0)],
        )
        return Simulator(world=world, robot=robot, dt=0.1)

    def test_step(self):
        sim = self._make_sim()
        scan, collision, info = sim.step(np.array([1.0, 0.0]))
        assert scan.shape == (100,)
        assert isinstance(collision, bool)
        assert "time" in info
        assert np.isclose(info["time"], 0.1)

    def test_reset(self):
        sim = self._make_sim()
        sim.step(np.array([1.0, 0.0]))
        scan = sim.reset()
        assert scan.shape == (100,)
        assert np.isclose(sim.robot.x, 5.0)
        assert np.isclose(sim.time, 0.0)

    def test_collision_stops_movement(self):
        sim = self._make_sim()
        # ロボットを壁にぶつける
        sim.robot.set_state(np.array([0.5, 10.0, np.pi]))
        scan, collision, info = sim.step(np.array([3.0, 0.0]))
        assert collision
        # stopモードなので位置は変わらない
        assert np.isclose(sim.robot.x, 0.5)

    def test_recording(self):
        sim = self._make_sim()
        sim.start_recording()
        for _ in range(5):
            sim.step(np.array([1.0, 0.0]))
        record = sim.stop_recording()
        assert len(record.steps) == 5
        X, y = record.to_training_data()
        assert X.shape == (5, 100)
        assert y.shape == (5, 2)


class TestSimulatorWithAckermann:
    def test_acker_step(self):
        world = World(width=100.0, height=60.0)
        robot = Robot(
            kinematics=AckermannKinematics(wheelbase=2.5),
            state=np.array([10.0, 50.0, 0.0, 0.0]),
            vel_max=np.array([10.0, 0.7854]),
            shape_name="rectangle",
            shape_params={"length": 4.0, "width": 1.8, "wheelbase": 2.5},
            sensors=[Lidar2D(num_rays=100, max_range=30.0)],
        )
        sim = Simulator(world=world, robot=robot, dt=0.1)
        scan, collision, info = sim.step(np.array([5.0, 0.1]))
        assert scan.shape == (100,)
        assert sim.robot.x > 10.0


class TestYAMLLoading:
    def test_load_diff(self):
        import robosim2d

        sim = robosim2d.make(
            robot_file=EXAMPLES_DIR / "robot_diff.yaml",
            world_file=EXAMPLES_DIR / "world_circuit.yaml",
        )
        assert isinstance(sim.robot.kinematics, DiffDriveKinematics)
        assert sim.robot.sensors[0].num_rays == 1081
        assert sim.world.width == 100.0
        assert sim.world.height == 60.0
        assert len(sim.world.obstacles) == 2

    def test_load_acker(self):
        import robosim2d

        sim = robosim2d.make(
            robot_file=EXAMPLES_DIR / "robot_acker.yaml",
            world_file=EXAMPLES_DIR / "world_circuit.yaml",
        )
        assert isinstance(sim.robot.kinematics, AckermannKinematics)
        assert np.isclose(sim.robot.kinematics.wheelbase, 2.5)

    def test_make_and_step(self):
        import robosim2d

        sim = robosim2d.make(
            robot_file=EXAMPLES_DIR / "robot_diff.yaml",
            world_file=EXAMPLES_DIR / "world_circuit.yaml",
            dt=0.1,
        )
        scan = sim.reset()
        assert scan.shape == (1081,)
        scan, collision, info = sim.step(np.array([1.0, 0.0]))
        assert scan.shape == (1081,)
