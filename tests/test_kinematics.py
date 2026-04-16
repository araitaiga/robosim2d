"""運動学モデルのテスト"""

import numpy as np
import pytest

from robosim2d.core.kinematics import AckermannKinematics, DiffDriveKinematics


class TestDiffDriveKinematics:
    def test_straight(self):
        """直進: theta=0で(v,0)を入力すると+X方向に進む"""
        kin = DiffDriveKinematics()
        state = np.array([0.0, 0.0, 0.0])
        control = np.array([1.0, 0.0])
        new_state = kin.step(state, control, dt=1.0)
        assert np.isclose(new_state[0], 1.0)
        assert np.isclose(new_state[1], 0.0)
        assert np.isclose(new_state[2], 0.0)

    def test_rotation(self):
        """その場回転: v=0, omega=1.0"""
        kin = DiffDriveKinematics()
        state = np.array([5.0, 5.0, 0.0])
        control = np.array([0.0, 1.0])
        new_state = kin.step(state, control, dt=0.1)
        assert np.isclose(new_state[0], 5.0)
        assert np.isclose(new_state[1], 5.0)
        assert np.isclose(new_state[2], 0.1)

    def test_clip_control(self):
        kin = DiffDriveKinematics()
        control = np.array([10.0, 5.0])
        vel_max = np.array([3.0, 1.5])
        clipped = kin.clip_control(control, vel_max)
        assert np.isclose(clipped[0], 3.0)
        assert np.isclose(clipped[1], 1.5)

    def test_compute_next_state_does_not_mutate(self):
        kin = DiffDriveKinematics()
        state = np.array([0.0, 0.0, 0.0])
        original = state.copy()
        kin.compute_next_state(state, np.array([1.0, 0.0]), dt=1.0)
        np.testing.assert_array_equal(state, original)


class TestAckermannKinematics:
    def test_straight(self):
        """直進: steer=0で+X方向に進む"""
        kin = AckermannKinematics(wheelbase=2.5)
        state = np.array([0.0, 0.0, 0.0, 0.0])
        control = np.array([1.0, 0.0])
        new_state = kin.step(state, control, dt=1.0)
        assert np.isclose(new_state[0], 1.0)
        assert np.isclose(new_state[1], 0.0)
        assert np.isclose(new_state[2], 0.0)

    def test_turn(self):
        """ステアリングありで曲がる"""
        kin = AckermannKinematics(wheelbase=2.5)
        state = np.array([0.0, 0.0, 0.0, 0.0])
        control = np.array([1.0, 0.3])
        new_state = kin.step(state, control, dt=1.0)
        assert new_state[0] > 0
        assert new_state[2] != 0  # yawが変化

    def test_clip_control(self):
        kin = AckermannKinematics(wheelbase=2.5)
        control = np.array([20.0, 2.0])
        vel_max = np.array([10.0, 0.7854])
        clipped = kin.clip_control(control, vel_max)
        assert np.isclose(clipped[0], 10.0)
        assert np.isclose(clipped[1], 0.7854)
