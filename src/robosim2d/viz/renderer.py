"""リアルタイム可視化"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from robosim2d.core.simulator import Simulator

try:
    from matplotlib import patches
    import matplotlib.pyplot as plt

    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


def _check_matplotlib():
    if not HAS_MATPLOTLIB:
        raise ImportError(
            "matplotlib is required for visualization. "
            "Install with: pip install robosim2d[viz]"
        )


class RealtimeVisualizer:
    """リアルタイム可視化

    シミュレーションをリアルタイムで描画・更新する。
    rectangle/circle/linestringの3種類の障害物形状と
    rectangle/circleのロボット形状に対応。
    """

    def __init__(
        self,
        sim: Simulator,
        figsize: tuple[float, float] = (10, 10),
        show_lidar: bool = True,
        show_lidar_points: bool = True,
        lidar_alpha: float = 0.3,
        update_interval: float = 0.01,
    ):
        _check_matplotlib()

        self.sim = sim
        self.figsize = figsize
        self.show_lidar = show_lidar
        self.show_lidar_points = show_lidar_points
        self.lidar_alpha = lidar_alpha
        self.update_interval = update_interval

        self.fig = None
        self.ax = None
        self._artists: dict = {}
        self._is_running = False

    def setup(self) -> tuple:
        """描画のセットアップ"""
        plt.ion()
        self.fig, self.ax = plt.subplots(1, 1, figsize=self.figsize)
        self.ax.set_xlim(0, self.sim.world.width)
        self.ax.set_ylim(0, self.sim.world.height)
        self.ax.set_aspect("equal")
        self.ax.set_xlabel("X [m]")
        self.ax.set_ylabel("Y [m]")
        self.ax.set_title("robosim2d")
        self.ax.grid(True, alpha=0.3)
        self.ax.set_facecolor("#f0f0f0")

        self._draw_static_obstacles()
        plt.show(block=False)
        return self.fig, self.ax

    def _draw_static_obstacles(self):
        """静的障害物を描画"""
        from robosim2d.core.obstacle import (
            CircleObstacle,
            LinestringObstacle,
            RectangleObstacle,
        )

        for obs in self.sim.world.obstacles:
            if isinstance(obs, RectangleObstacle):
                corners = obs.get_corners()
                poly = patches.Polygon(
                    corners, closed=True,
                    linewidth=1, edgecolor="#333333", facecolor="#666666",
                )
                self.ax.add_patch(poly)
            elif isinstance(obs, CircleObstacle):
                circle = patches.Circle(
                    (obs.x, obs.y), obs.radius,
                    linewidth=1, edgecolor="#333333", facecolor="#666666",
                )
                self.ax.add_patch(circle)
            elif isinstance(obs, LinestringObstacle):
                world_verts = obs.get_world_vertices()
                if len(world_verts) >= 2:
                    self.ax.plot(
                        world_verts[:, 0], world_verts[:, 1],
                        color="#333333", linewidth=2,
                    )

    def _draw_dynamic_obstacles(self) -> list:
        """動的障害物を描画（毎フレーム再描画）"""
        from robosim2d.core.obstacle import (
            CircleObstacle,
            LinestringObstacle,
            RectangleObstacle,
        )

        artists = []
        for dyn in self.sim.world.dynamic_obstacles:
            obs = dyn.obstacle
            if isinstance(obs, RectangleObstacle):
                corners = obs.get_corners()
                poly = patches.Polygon(
                    corners, closed=True,
                    linewidth=1, edgecolor="#993300",
                    facecolor="#cc4444", alpha=0.8,
                )
                self.ax.add_patch(poly)
                artists.append(poly)
            elif isinstance(obs, CircleObstacle):
                circle = patches.Circle(
                    (obs.x, obs.y), obs.radius,
                    linewidth=1, edgecolor="#993300",
                    facecolor="#cc4444", alpha=0.8,
                )
                self.ax.add_patch(circle)
                artists.append(circle)
            elif isinstance(obs, LinestringObstacle):
                world_verts = obs.get_world_vertices()
                if len(world_verts) >= 2:
                    (line,) = self.ax.plot(
                        world_verts[:, 0], world_verts[:, 1],
                        color="#cc4444", linewidth=2, alpha=0.8,
                    )
                    artists.append(line)
        return artists

    def _draw_robot(self):
        """ロボットを描画"""
        robot = self.sim.robot
        if robot.shape_name == "rectangle":
            corners = robot.get_corners()
            poly = patches.Polygon(
                corners, closed=True,
                linewidth=2, edgecolor="#0066cc",
                facecolor="#3399ff", alpha=0.8,
            )
            self.ax.add_patch(poly)
            return poly
        else:
            # circle形状
            radius = robot.collision_radius
            circle = patches.Circle(
                (robot.x, robot.y), radius,
                linewidth=2, edgecolor="#0066cc",
                facecolor="#3399ff", alpha=0.8,
            )
            self.ax.add_patch(circle)
            return circle

    def _draw_robot_direction(self):
        """ロボットの向きを示す矢印を描画"""
        robot = self.sim.robot
        length = robot.collision_radius * 2
        dx = length * np.cos(robot.yaw)
        dy = length * np.sin(robot.yaw)

        (line,) = self.ax.plot(
            [robot.x, robot.x + dx],
            [robot.y, robot.y + dy],
            color="#cc0000", linewidth=2,
            marker=">", markersize=8, markevery=[-1],
        )
        return line

    def _draw_lidar_rays(self, ranges: np.ndarray) -> list:
        """LiDARレイを描画"""
        lines = []
        robot = self.sim.robot
        x, y, yaw = robot.x, robot.y, robot.yaw
        lidar = robot.sensors[0] if robot.sensors else None
        if lidar is None:
            return lines

        step = max(1, len(ranges) // 72)
        for i in range(0, len(ranges), step):
            angle = yaw + lidar.angles[i]
            r = ranges[i]
            end_x = x + r * np.cos(angle)
            end_y = y + r * np.sin(angle)
            (line,) = self.ax.plot(
                [x, end_x], [y, end_y],
                color="#00aa00", linewidth=0.5, alpha=self.lidar_alpha,
            )
            lines.append(line)
        return lines

    def _draw_lidar_points(self, ranges: np.ndarray):
        """LiDAR検出点を描画"""
        robot = self.sim.robot
        lidar = robot.sensors[0] if robot.sensors else None
        if lidar is None:
            return None

        points = lidar.scan_to_points(robot.x, robot.y, robot.yaw, ranges)
        if len(points) > 0:
            return self.ax.scatter(
                points[:, 0], points[:, 1],
                c="#ff6600", s=3, alpha=0.7, zorder=10,
            )
        return None

    def render(self, title: str | None = None) -> None:
        """現在の状態を描画"""
        if self.fig is None:
            self.setup()

        # 前回の動的要素をクリア
        for key in list(self._artists.keys()):
            artist = self._artists.pop(key)
            if isinstance(artist, list):
                for a in artist:
                    a.remove()
            elif artist is not None:
                artist.remove()

        # 動的障害物
        self._artists["dynamic_obstacles"] = self._draw_dynamic_obstacles()

        # ロボット
        self._artists["robot"] = self._draw_robot()

        # 方向
        self._artists["direction"] = self._draw_robot_direction()

        # LiDARスキャン
        ranges = self.sim.get_lidar_scan()

        if self.show_lidar:
            self._artists["lidar_rays"] = self._draw_lidar_rays(ranges)

        if self.show_lidar_points:
            self._artists["lidar_points"] = self._draw_lidar_points(ranges)

        if title:
            self.ax.set_title(title)
        else:
            self.ax.set_title(
                f"robosim2d | "
                f"Time: {self.sim.time:.2f}s | "
                f"Pos: ({self.sim.robot.x:.1f}, {self.sim.robot.y:.1f})"
            )

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def step_and_render(self, control: np.ndarray) -> tuple:
        """シミュレーションを1ステップ進めて描画"""
        result = self.sim.step(control)
        self.render()
        plt.pause(self.update_interval)
        return result

    def close(self) -> None:
        """描画をクローズ"""
        plt.ioff()
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
