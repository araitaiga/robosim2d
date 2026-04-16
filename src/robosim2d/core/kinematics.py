"""運動学モデル（DiffDrive / Ackermann）"""

from abc import ABC, abstractmethod

import numpy as np


class Kinematics(ABC):
    """運動学モデルの基底クラス

    サブクラスはstep()とclip_control()を実装する。
    状態・制御はnumpy配列で表現し、運動学モデルごとに意味が異なる。
    """

    name: str

    @abstractmethod
    def step(
        self, state: np.ndarray, control: np.ndarray, dt: float
    ) -> np.ndarray:
        """状態を1ステップ更新

        Args:
            state: 現在の状態ベクトル
            control: 制御入力ベクトル
            dt: 時間刻み [s]

        Returns:
            更新後の状態ベクトル
        """
        ...

    @abstractmethod
    def clip_control(
        self, control: np.ndarray, vel_max: np.ndarray
    ) -> np.ndarray:
        """制御入力を制限値でクリップ

        Args:
            control: 制御入力ベクトル
            vel_max: 制限値ベクトル

        Returns:
            クリップ後の制御入力
        """
        ...

    def compute_next_state(
        self, state: np.ndarray, control: np.ndarray, dt: float
    ) -> np.ndarray:
        """次の状態を計算（元の状態は変更しない）

        Args:
            state: 現在の状態ベクトル
            control: 制御入力ベクトル
            dt: 時間刻み [s]

        Returns:
            次の状態ベクトル
        """
        return self.step(state.copy(), control, dt)


class DiffDriveKinematics(Kinematics):
    """差動二輪モデル

    状態: [x, y, theta]
    制御: [v, omega]（線速度、角速度）
    vel_max: [max_v, max_omega]

    運動方程式:
        dx/dt = v * cos(theta)
        dy/dt = v * sin(theta)
        dtheta/dt = omega
    """

    name = "diff"

    def step(
        self, state: np.ndarray, control: np.ndarray, dt: float
    ) -> np.ndarray:
        x, y, theta = state[0], state[1], state[2]
        v, omega = control[0], control[1]

        x += v * np.cos(theta) * dt
        y += v * np.sin(theta) * dt
        theta += omega * dt
        theta = np.arctan2(np.sin(theta), np.cos(theta))

        return np.array([x, y, theta])

    def clip_control(
        self, control: np.ndarray, vel_max: np.ndarray
    ) -> np.ndarray:
        return np.array([
            np.clip(control[0], -vel_max[0], vel_max[0]),
            np.clip(control[1], -vel_max[1], vel_max[1]),
        ])


class AckermannKinematics(Kinematics):
    """アッカーマン（自転車）モデル

    状態: [x, y, theta, steer]
    制御: [speed, steering_angle]
    vel_max: [max_speed, max_steering]

    運動方程式:
        dx/dt = v * cos(theta)
        dy/dt = v * sin(theta)
        dtheta/dt = v / L * tan(steer)
        steer = steering_angle（即時反映）
    """

    name = "acker"

    def __init__(self, wheelbase: float = 2.5):
        self.wheelbase = wheelbase

    def step(
        self, state: np.ndarray, control: np.ndarray, dt: float
    ) -> np.ndarray:
        x, y, theta = state[0], state[1], state[2]
        v = control[0]
        steer = control[1]

        x += v * np.cos(theta) * dt
        y += v * np.sin(theta) * dt
        theta += v / self.wheelbase * np.tan(steer) * dt
        theta = np.arctan2(np.sin(theta), np.cos(theta))

        return np.array([x, y, theta, steer])

    def clip_control(
        self, control: np.ndarray, vel_max: np.ndarray
    ) -> np.ndarray:
        return np.array([
            np.clip(control[0], -vel_max[0], vel_max[0]),
            np.clip(control[1], -vel_max[1], vel_max[1]),
        ])
