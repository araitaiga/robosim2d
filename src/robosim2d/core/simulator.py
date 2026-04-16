"""シミュレーター統合モジュール"""

from dataclasses import dataclass, field

import numpy as np

from robosim2d.core.robot import Robot, RobotState
from robosim2d.core.world import World


@dataclass
class SimulationStep:
    """シミュレーションの1ステップの記録"""

    timestamp: float
    state: np.ndarray
    control: np.ndarray
    lidar_ranges: np.ndarray
    collision: bool


@dataclass
class SimulationRecord:
    """シミュレーション記録"""

    steps: list[SimulationStep] = field(default_factory=list)

    def to_training_data(self) -> tuple[np.ndarray, np.ndarray]:
        """学習データ形式に変換

        Returns:
            (X, y): X=LiDARスキャン, y=制御入力
        """
        if not self.steps:
            return np.array([]), np.array([])

        X = np.array([s.lidar_ranges for s in self.steps])
        y = np.array([s.control for s in self.steps])
        return X, y


class Simulator:
    """2Dロボットシミュレーター

    ワールド、ロボット、LiDARを統合したシミュレーション環境。

    Attributes:
        world: ワールド
        robot: ロボット
        dt: 時間刻み [s]
        collision_mode: 衝突時の動作 ('stop': 移動を阻止)
        time: 現在のシミュレーション時刻 [s]
    """

    def __init__(
        self,
        world: World,
        robot: Robot,
        dt: float = 0.1,
        collision_mode: str = "stop",
    ):
        self.world = world
        self.robot = robot
        self.dt = dt
        self.collision_mode = collision_mode
        self.time = 0.0

        self._record = SimulationRecord()
        self._recording = False

    def reset(self, state: np.ndarray | None = None) -> np.ndarray:
        """シミュレーションをリセット

        Args:
            state: 初期状態。Noneの場合はロボットの初期状態に復帰。

        Returns:
            LiDARスキャン結果
        """
        self.time = 0.0
        self.robot.reset(state)
        self.world.reset_dynamic_obstacles()
        self._record = SimulationRecord()
        return self.get_lidar_scan()

    def step(self, control: np.ndarray) -> tuple[np.ndarray, bool, dict]:
        """シミュレーションを1ステップ進める

        Args:
            control: 制御入力ベクトル

        Returns:
            (lidar_ranges, collision, info) のタプル
        """
        control = np.asarray(control, dtype=float).flatten()

        # 動的障害物の位置を更新
        self.world.update_dynamic_obstacles(self.dt)

        # 次の状態を予測
        next_state = self.robot.compute_next_state(control, self.dt)

        # 衝突判定
        collision = self.world.is_collision(
            next_state.x, next_state.y, self.robot.collision_radius
        )

        # 衝突モードに応じて状態更新
        if collision and self.collision_mode == "stop":
            pass  # 移動しない
        else:
            self.robot.step(control, self.dt)

        self.robot.collision = collision
        self.time += self.dt

        lidar_scan = self.get_lidar_scan()

        # 記録
        if self._recording:
            self._record.steps.append(SimulationStep(
                timestamp=self.time,
                state=self.robot.state.to_array(),
                control=control.copy(),
                lidar_ranges=lidar_scan.copy(),
                collision=collision,
            ))

        info = {
            "time": self.time,
            "x": self.robot.x,
            "y": self.robot.y,
            "yaw": self.robot.yaw,
        }

        return lidar_scan, collision, info

    def get_lidar_scan(self) -> np.ndarray:
        """現在位置でのLiDARスキャンを取得"""
        edges = self.world.get_all_edges()
        circles = self.world.get_all_circles()
        return self.robot.get_lidar_scan(edges, circles or None)

    def start_recording(self) -> None:
        """シミュレーション記録を開始"""
        self._recording = True
        self._record = SimulationRecord()

    def stop_recording(self) -> SimulationRecord:
        """シミュレーション記録を停止して返す"""
        self._recording = False
        return self._record
