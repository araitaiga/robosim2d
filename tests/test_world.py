"""ワールドと障害物のテスト"""

import numpy as np
import pytest

from robosim2d.core.obstacle import (
    CircleObstacle,
    DynamicObstacle,
    LinestringObstacle,
    RectangleObstacle,
    create_obstacle,
)
from robosim2d.core.world import World


class TestRectangleObstacle:
    def test_collision_basic(self):
        obs = RectangleObstacle(x=5.0, y=5.0, length=4.0, width=2.0)
        # 中心にいるロボット
        assert obs.is_collision(5.0, 5.0, 0.5)
        # 十分に離れた位置
        assert not obs.is_collision(20.0, 20.0, 0.5)

    def test_collision_rotated(self):
        obs = RectangleObstacle(
            x=5.0, y=5.0, angle=np.pi / 4,
            length=4.0, width=2.0,
        )
        # 中心は衝突
        assert obs.is_collision(5.0, 5.0, 0.1)
        # 遠くは衝突しない
        assert not obs.is_collision(20.0, 20.0, 0.1)

    def test_get_edges(self):
        obs = RectangleObstacle(x=0.0, y=0.0, length=2.0, width=2.0)
        edges = obs.get_edges()
        assert len(edges) == 4

    def test_get_circles_empty(self):
        obs = RectangleObstacle(x=0.0, y=0.0, length=2.0, width=2.0)
        assert obs.get_circles() == []


class TestCircleObstacle:
    def test_collision(self):
        obs = CircleObstacle(x=5.0, y=5.0, radius=2.0)
        # 中心付近
        assert obs.is_collision(5.0, 5.0, 0.5)
        # 境界付近
        assert obs.is_collision(7.0, 5.0, 0.5)
        # 十分に離れた位置
        assert not obs.is_collision(20.0, 20.0, 0.5)

    def test_get_edges_empty(self):
        obs = CircleObstacle(x=0.0, y=0.0, radius=1.0)
        assert obs.get_edges() == []

    def test_get_circles(self):
        obs = CircleObstacle(x=3.0, y=4.0, radius=1.5)
        circles = obs.get_circles()
        assert len(circles) == 1
        assert circles[0] == (3.0, 4.0, 1.5)


class TestLinestringObstacle:
    def test_collision(self):
        obs = LinestringObstacle(
            x=0.0, y=0.0, angle=0.0,
            vertices=[[0.0, 0.0], [10.0, 0.0]],
        )
        # 線分に近い
        assert obs.is_collision(5.0, 0.0, 0.5)
        # 離れている
        assert not obs.is_collision(5.0, 10.0, 0.5)

    def test_get_edges(self):
        obs = LinestringObstacle(
            x=0.0, y=0.0, angle=0.0,
            vertices=[[0.0, 0.0], [5.0, 0.0], [5.0, 5.0]],
        )
        edges = obs.get_edges()
        assert len(edges) == 2

    def test_rotation(self):
        obs = LinestringObstacle(
            x=0.0, y=0.0, angle=np.pi / 2,
            vertices=[[1.0, 0.0]],
        )
        world_verts = obs.get_world_vertices()
        # (1,0) を90度回転 → (0,1)
        assert np.isclose(world_verts[0, 0], 0.0, atol=1e-10)
        assert np.isclose(world_verts[0, 1], 1.0, atol=1e-10)


class TestCreateObstacle:
    def test_rectangle(self):
        obs = create_obstacle(
            {"name": "rectangle", "length": 4.0, "width": 2.0},
            [5.0, 5.0, 0.0],
        )
        assert isinstance(obs, RectangleObstacle)

    def test_circle(self):
        obs = create_obstacle(
            {"name": "circle", "radius": 1.5},
            [3.0, 4.0, 0.0],
        )
        assert isinstance(obs, CircleObstacle)

    def test_linestring(self):
        obs = create_obstacle(
            {"name": "linestring", "vertices": [[0, 0], [1, 1]]},
            [0.0, 0.0, 0.0],
        )
        assert isinstance(obs, LinestringObstacle)

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            create_obstacle({"name": "unknown"}, [0, 0, 0])


class TestWorld:
    def test_boundary_collision(self):
        world = World(width=10.0, height=10.0)
        assert world.is_collision(-1.0, 5.0, 0.5)
        assert world.is_collision(11.0, 5.0, 0.5)
        assert not world.is_collision(5.0, 5.0, 0.5)

    def test_obstacle_collision(self):
        world = World(width=100.0, height=100.0)
        world.add_obstacle(
            RectangleObstacle(x=50.0, y=50.0, length=10.0, width=10.0)
        )
        assert world.is_collision(50.0, 50.0, 1.0)
        assert not world.is_collision(10.0, 10.0, 1.0)

    def test_get_all_edges(self):
        world = World(width=10.0, height=10.0)
        world.add_obstacle(
            RectangleObstacle(x=5.0, y=5.0, length=2.0, width=2.0)
        )
        edges = world.get_all_edges()
        assert len(edges) == 4 + 4  # 境界4 + 障害物4

    def test_get_all_circles(self):
        world = World(width=10.0, height=10.0)
        world.add_obstacle(CircleObstacle(x=5.0, y=5.0, radius=1.0))
        circles = world.get_all_circles()
        assert len(circles) == 1

    def test_dynamic_obstacle(self):
        world = World(width=100.0, height=100.0)
        obs = RectangleObstacle(x=10.0, y=50.0, length=2.0, width=2.0)
        dyn = DynamicObstacle(
            obstacle=obs, vx=5.0, vy=0.0,
            x_min=5.0, x_max=95.0,
        )
        world.add_dynamic_obstacle(dyn)
        world.update_dynamic_obstacles(1.0)
        assert np.isclose(obs.x, 15.0)
        world.reset_dynamic_obstacles()
        assert np.isclose(obs.x, 10.0)
