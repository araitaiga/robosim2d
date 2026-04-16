"""2Dワールドと障害物管理"""

from dataclasses import dataclass, field

import numpy as np

from robosim2d.core.obstacle import DynamicObstacle, ObstacleBase


@dataclass
class World:
    """2Dワールド

    矩形の空間に障害物を配置し、境界壁を持つ。

    Attributes:
        width: ワールドの幅（X方向）
        height: ワールドの高さ（Y方向）
        obstacles: 静的障害物リスト
        dynamic_obstacles: 動的障害物リスト
    """

    width: float = 100.0
    height: float = 100.0
    obstacles: list[ObstacleBase] = field(default_factory=list)
    dynamic_obstacles: list[DynamicObstacle] = field(default_factory=list)

    def add_obstacle(self, obstacle: ObstacleBase) -> ObstacleBase:
        """障害物を追加"""
        self.obstacles.append(obstacle)
        return obstacle

    def add_dynamic_obstacle(self, dyn_obs: DynamicObstacle) -> DynamicObstacle:
        """動的障害物を追加"""
        self.dynamic_obstacles.append(dyn_obs)
        return dyn_obs

    def update_dynamic_obstacles(self, dt: float) -> None:
        """全動的障害物の位置を更新"""
        for obs in self.dynamic_obstacles:
            obs.update(dt)

    def reset_dynamic_obstacles(self) -> None:
        """全動的障害物を初期位置にリセット"""
        for obs in self.dynamic_obstacles:
            obs.reset()

    def is_collision(self, x: float, y: float, radius: float = 0.0) -> bool:
        """指定位置が障害物または境界と衝突するかを判定"""
        # 境界チェック
        if x - radius < 0 or x + radius > self.width:
            return True
        if y - radius < 0 or y + radius > self.height:
            return True

        # 静的障害物チェック
        for obs in self.obstacles:
            if obs.is_collision(x, y, radius):
                return True

        # 動的障害物チェック
        for dyn in self.dynamic_obstacles:
            if dyn.is_collision(x, y, radius):
                return True

        return False

    def get_all_edges(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """全障害物と境界壁の辺を取得（LiDAR用）"""
        edges = []

        # 境界壁の4辺
        edges.extend([
            (np.array([0.0, 0.0]), np.array([self.width, 0.0])),
            (np.array([self.width, 0.0]), np.array([self.width, self.height])),
            (np.array([self.width, self.height]), np.array([0.0, self.height])),
            (np.array([0.0, self.height]), np.array([0.0, 0.0])),
        ])

        # 静的障害物の辺
        for obs in self.obstacles:
            edges.extend(obs.get_edges())

        # 動的障害物の辺
        for dyn in self.dynamic_obstacles:
            edges.extend(dyn.get_edges())

        return edges

    def get_all_circles(self) -> list[tuple[float, float, float]]:
        """全障害物の円リストを取得（LiDAR用）"""
        circles = []

        for obs in self.obstacles:
            circles.extend(obs.get_circles())

        for dyn in self.dynamic_obstacles:
            circles.extend(dyn.get_circles())

        return circles
