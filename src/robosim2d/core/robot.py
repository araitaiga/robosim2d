"""ロボットモデル"""

from dataclasses import dataclass

import numpy as np

from robosim2d.core.kinematics import Kinematics
from robosim2d.core.lidar import Lidar2D


@dataclass
class RobotState:
    """ロボットの状態

    運動学モデルによって状態ベクトルの長さが異なる:
    - diff: [x, y, theta]
    - acker: [x, y, theta, steer]
    """

    values: np.ndarray

    @property
    def x(self) -> float:
        return float(self.values[0])

    @property
    def y(self) -> float:
        return float(self.values[1])

    @property
    def yaw(self) -> float:
        return float(self.values[2])

    def to_array(self) -> np.ndarray:
        return self.values.copy()


class Robot:
    """ロボットモデル

    運動学モデル、形状、センサーを統合したロボット表現。

    Attributes:
        kinematics: 運動学モデル
        state: 現在の状態
        vel_max: 制御入力の最大値
        shape_name: 形状名 ('rectangle' or 'circle')
        shape_params: 形状パラメータ
        sensors: LiDARセンサーリスト
        collision: 直近のステップで衝突したかどうか
    """

    def __init__(
        self,
        kinematics: Kinematics,
        state: np.ndarray,
        vel_max: np.ndarray,
        shape_name: str = "circle",
        shape_params: dict | None = None,
        sensors: list[Lidar2D] | None = None,
    ):
        self.kinematics = kinematics
        self.state = RobotState(state.copy())
        self.vel_max = vel_max.copy()
        self.shape_name = shape_name
        self.shape_params = shape_params or {}
        self.sensors = sensors or []
        self.collision = False

        self._initial_state = state.copy()

    @property
    def x(self) -> float:
        return self.state.x

    @property
    def y(self) -> float:
        return self.state.y

    @property
    def yaw(self) -> float:
        return self.state.yaw

    @property
    def collision_radius(self) -> float:
        """衝突判定用の半径"""
        if self.shape_name == "circle":
            return float(self.shape_params.get("radius", 0.5))
        elif self.shape_name == "rectangle":
            length = self.shape_params.get("length", 1.0)
            width = self.shape_params.get("width", 1.0)
            return float(max(length, width) / 2)
        return 0.5

    def step(self, control: np.ndarray, dt: float) -> RobotState:
        """制御入力に基づいて状態を更新"""
        clipped = self.kinematics.clip_control(control, self.vel_max)
        new_values = self.kinematics.step(self.state.values, clipped, dt)
        self.state = RobotState(new_values)
        return self.state

    def compute_next_state(
        self, control: np.ndarray, dt: float
    ) -> RobotState:
        """次の状態を計算（状態は更新しない）"""
        clipped = self.kinematics.clip_control(control, self.vel_max)
        new_values = self.kinematics.compute_next_state(
            self.state.values, clipped, dt
        )
        return RobotState(new_values)

    def set_state(self, state: np.ndarray) -> None:
        """状態を設定"""
        self.state = RobotState(state.copy())

    def reset(self, state: np.ndarray | None = None) -> None:
        """状態を初期値またはstate指定値にリセット"""
        if state is not None:
            self.state = RobotState(state.copy())
        else:
            self.state = RobotState(self._initial_state.copy())
        self.collision = False

    def get_corners(self) -> np.ndarray:
        """ロボットの4隅の座標を取得（rectangle形状のみ）"""
        if self.shape_name != "rectangle":
            raise ValueError("get_corners() is only supported for rectangle shape")

        length = self.shape_params.get("length", 1.0)
        width = self.shape_params.get("width", 1.0)
        hl = length / 2
        hw = width / 2

        cos_yaw = np.cos(self.yaw)
        sin_yaw = np.sin(self.yaw)

        local_corners = np.array([
            [-hl, -hw],
            [hl, -hw],
            [hl, hw],
            [-hl, hw],
        ])
        rot = np.array([[cos_yaw, -sin_yaw], [sin_yaw, cos_yaw]])
        return local_corners @ rot.T + np.array([self.x, self.y])

    def get_lidar_scan(
        self,
        edges: list[tuple[np.ndarray, np.ndarray]],
        circles: list[tuple[float, float, float]] | None = None,
    ) -> np.ndarray:
        """最初のセンサーでLiDARスキャンを取得"""
        if not self.sensors:
            raise RuntimeError("No sensors configured")
        return self.sensors[0].scan(
            self.x, self.y, self.yaw, edges, circles
        )
