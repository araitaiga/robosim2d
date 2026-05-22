"""障害物モデル（rectangle / circle / linestring）"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


class ObstacleBase(ABC):
    """障害物の基底クラス

    全ての障害物は位置(x, y)と回転角(angle)を持つ。
    IR-SIM形式: state = [x, y, angle]
    """

    x: float
    y: float
    angle: float

    @abstractmethod
    def get_edges(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """LiDAR用の線分リストを取得

        Returns:
            [(start_point, end_point), ...] 形式の線分リスト
        """
        ...

    @abstractmethod
    def get_circles(self) -> list[tuple[float, float, float]]:
        """LiDAR用の円リストを取得

        Returns:
            [(cx, cy, radius), ...] 形式の円リスト
        """
        ...

    @abstractmethod
    def is_collision(self, cx: float, cy: float, radius: float) -> bool:
        """円との衝突判定

        Args:
            cx: 円の中心X
            cy: 円の中心Y
            radius: 円の半径

        Returns:
            衝突しているかどうか
        """
        ...


@dataclass
class RectangleObstacle(ObstacleBase):
    """矩形障害物

    IR-SIM形式: shape={name:'rectangle', length:L, width:W}, state=[x,y,angle]
    length = ローカルX方向の長さ、width = ローカルY方向の長さ

    Attributes:
        x: 中心X座標
        y: 中心Y座標
        angle: 回転角 [rad]
        length: ローカルX方向の長さ
        width: ローカルY方向の幅
    """

    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0
    length: float = 1.0
    width: float = 1.0

    def get_corners(self) -> np.ndarray:
        """回転を考慮した4隅の座標を取得

        Returns:
            4x2のnumpy配列 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
        """
        hl = self.length / 2
        hw = self.width / 2
        local_corners = np.array([
            [-hl, -hw],
            [hl, -hw],
            [hl, hw],
            [-hl, hw],
        ])
        cos_a = np.cos(self.angle)
        sin_a = np.sin(self.angle)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        return local_corners @ rot.T + np.array([self.x, self.y])

    def get_edges(self) -> list[tuple[np.ndarray, np.ndarray]]:
        corners = self.get_corners()
        edges = []
        for i in range(4):
            edges.append((corners[i], corners[(i + 1) % 4]))
        return edges

    def get_circles(self) -> list[tuple[float, float, float]]:
        return []

    def is_collision(self, cx: float, cy: float, radius: float) -> bool:
        # ローカル座標系に変換してから軸平行矩形チェック
        dx = cx - self.x
        dy = cy - self.y
        cos_a = np.cos(-self.angle)
        sin_a = np.sin(-self.angle)
        local_cx = dx * cos_a - dy * sin_a
        local_cy = dx * sin_a + dy * cos_a

        hl = self.length / 2
        hw = self.width / 2
        closest_x = max(-hl, min(local_cx, hl))
        closest_y = max(-hw, min(local_cy, hw))
        dist_sq = (local_cx - closest_x) ** 2 + (local_cy - closest_y) ** 2
        return dist_sq <= radius ** 2


@dataclass
class CircleObstacle(ObstacleBase):
    """円形障害物

    IR-SIM形式: shape={name:'circle', radius:R}, state=[x,y,angle]

    Attributes:
        x: 中心X座標
        y: 中心Y座標
        angle: 回転角 [rad]（円では無視される）
        radius: 半径
    """

    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0
    radius: float = 1.0

    def get_edges(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return []

    def get_circles(self) -> list[tuple[float, float, float]]:
        return [(self.x, self.y, self.radius)]

    def is_collision(self, cx: float, cy: float, radius: float) -> bool:
        dist_sq = (cx - self.x) ** 2 + (cy - self.y) ** 2
        return dist_sq <= (self.radius + radius) ** 2


@dataclass
class LinestringObstacle(ObstacleBase):
    """折れ線障害物

    IR-SIM形式: shape={name:'linestring', vertices:[[x,y],...]}, state=[ox,oy,angle]
    verticesはローカル座標系で定義し、stateのオフセット+回転で配置する。

    Attributes:
        x: オフセットX
        y: オフセットY
        angle: 回転角 [rad]
        vertices: ローカル座標系での頂点リスト [[x,y], ...]
    """

    x: float = 0.0
    y: float = 0.0
    angle: float = 0.0
    vertices: list[list[float]] = field(default_factory=list)

    def get_world_vertices(self) -> np.ndarray:
        """ワールド座標系での頂点を取得"""
        if not self.vertices:
            return np.empty((0, 2))
        local = np.array(self.vertices, dtype=float)
        cos_a = np.cos(self.angle)
        sin_a = np.sin(self.angle)
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        return local @ rot.T + np.array([self.x, self.y])

    def get_edges(self) -> list[tuple[np.ndarray, np.ndarray]]:
        world_verts = self.get_world_vertices()
        if len(world_verts) < 2:
            return []
        edges = []
        for i in range(len(world_verts) - 1):
            edges.append((world_verts[i], world_verts[i + 1]))
        return edges

    def get_circles(self) -> list[tuple[float, float, float]]:
        return []

    def is_collision(self, cx: float, cy: float, radius: float) -> bool:
        # 各線分と円の距離チェック
        world_verts = self.get_world_vertices()
        if len(world_verts) < 2:
            return False
        for i in range(len(world_verts) - 1):
            if _point_segment_dist_sq(
                cx, cy, world_verts[i], world_verts[i + 1]
            ) <= radius ** 2:
                return True
        return False


def _point_segment_dist_sq(
    px: float, py: float, a: np.ndarray, b: np.ndarray
) -> float:
    """点と線分の最短距離の二乗を計算"""
    ax, ay = a[0], a[1]
    bx, by = b[0], b[1]
    abx = bx - ax
    aby = by - ay
    apx = px - ax
    apy = py - ay

    ab_sq = abx * abx + aby * aby
    if ab_sq < 1e-12:
        return apx * apx + apy * apy

    t = (apx * abx + apy * aby) / ab_sq
    t = max(0.0, min(1.0, t))

    closest_x = ax + t * abx
    closest_y = ay + t * aby
    dx = px - closest_x
    dy = py - closest_y
    return dx * dx + dy * dy


class DynamicObstacle(ObstacleBase):
    """動的障害物デコレータ

    任意のObstacleBaseを内包し、速度と移動範囲を付加する。
    ObstacleBaseを継承しているため、静的障害物と同じインターフェースで扱える。

    Attributes:
        obstacle: 内包する障害物（形状の実体）
        vx: X方向速度 [m/s]
        vy: Y方向速度 [m/s]
        x_min: X方向移動下限
        x_max: X方向移動上限
        y_min: Y方向移動下限
        y_max: Y方向移動上限
    """

    def __init__(
        self,
        obstacle: ObstacleBase,
        vx: float = 0.0,
        vy: float = 0.0,
        x_min: float | None = None,
        x_max: float | None = None,
        y_min: float | None = None,
        y_max: float | None = None,
    ):
        self.obstacle = obstacle
        self.vx = vx
        self.vy = vy
        self.x_min = x_min
        self.x_max = x_max
        self.y_min = y_min
        self.y_max = y_max

        self._initial_x = self.obstacle.x
        self._initial_y = self.obstacle.y
        self._initial_vx = self.vx
        self._initial_vy = self.vy

    # ObstacleBase の属性を内包先に委譲
    @property
    def x(self) -> float:
        return self.obstacle.x

    @x.setter
    def x(self, value: float) -> None:
        self.obstacle.x = value

    @property
    def y(self) -> float:
        return self.obstacle.y

    @y.setter
    def y(self, value: float) -> None:
        self.obstacle.y = value

    @property
    def angle(self) -> float:
        return self.obstacle.angle

    @angle.setter
    def angle(self, value: float) -> None:
        self.obstacle.angle = value

    def update(self, dt: float) -> None:
        """位置を更新し、範囲端で反転する"""
        self.x += self.vx * dt
        self.y += self.vy * dt

        if self.x_min is not None and self.x_max is not None:
            if self.x <= self.x_min:
                self.x = self.x_min
                self.vx = abs(self.vx)
            elif self.x >= self.x_max:
                self.x = self.x_max
                self.vx = -abs(self.vx)

        if self.y_min is not None and self.y_max is not None:
            if self.y <= self.y_min:
                self.y = self.y_min
                self.vy = abs(self.vy)
            elif self.y >= self.y_max:
                self.y = self.y_max
                self.vy = -abs(self.vy)

    def reset(self) -> None:
        """初期位置・速度にリセット"""
        self.x = self._initial_x
        self.y = self._initial_y
        self.vx = self._initial_vx
        self.vy = self._initial_vy

    # ObstacleBase 抽象メソッドを内包先に委譲
    def get_edges(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return self.obstacle.get_edges()

    def get_circles(self) -> list[tuple[float, float, float]]:
        return self.obstacle.get_circles()

    def is_collision(self, cx: float, cy: float, radius: float) -> bool:
        return self.obstacle.is_collision(cx, cy, radius)


def create_obstacle(shape: dict, state: list[float]) -> ObstacleBase:
    """YAML形式のshapeとstateから障害物を生成するファクトリ関数

    Args:
        shape: {name: 'rectangle'|'circle'|'linestring', ...params}
        state: [x, y, angle]
    """
    name = shape["name"]
    x, y = state[0], state[1]
    angle = state[2] if len(state) > 2 else 0.0

    if name == "rectangle":
        return RectangleObstacle(
            x=x, y=y, angle=angle,
            length=shape["length"],
            width=shape["width"],
        )
    elif name == "circle":
        return CircleObstacle(
            x=x, y=y, angle=angle,
            radius=shape["radius"],
        )
    elif name == "linestring":
        return LinestringObstacle(
            x=x, y=y, angle=angle,
            vertices=shape["vertices"],
        )
    else:
        raise ValueError(f"Unsupported obstacle shape: {name}")
